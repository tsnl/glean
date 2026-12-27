import Glean.Basic
import Glean.Util.Graph
import Glean.Lower.Fuse

namespace Glean.Lower

--
-- What is lowered so far
--

private structure Lowered where
  values : Array (Ty × Maker) := #[]
  /-- The value of each `Fn` of the graph that has one yet, by its number. -/
  made : Array (Option ValueId)

private abbrev LowerM := ReaderT Graph (StateT Lowered (Except String))

private def addValue (type : Ty) (maker : Maker) : LowerM ValueId :=
  modifyGet fun lowered =>
    (lowered.values.size, { lowered with values := lowered.values.push (type, maker) })

/-- A new value: the last local of `expr` at each place of `shape`, which `fold` comes before. -/
private def compute
    (d : DType)
    {shape : Shape}
    (expr : Expr shape)
    (fold : Option (FoldLoop shape) := none)
  : LowerM ValueId :=
  addValue (.tensor d shape) (.generic { fold, expr, value := expr.size - 1 })

private def setValue {d : DType} {shape : Shape} (fn : Fn d shape) (value : Option ValueId)
  : LowerM Unit := do
  let number := (← read).number fn
  modify fun lowered => { lowered with made := lowered.made.set! number value }

--
-- Reads
--

/-- The instruction that reads `t`, if a map of no operands makes it, as any thread can itself. -/
private def loadInline? {d : DType} {shape : Shape} : Tensor d shape → Option (Inst shape)
  | .mk (.map (.const value) .nil) _ _ => some (.apply (.const value) [])
  | .mk (.map .index .nil) view _ => some (.place view)
  | _ => none

/-- The value of `fn`. A map of no operands has none until something has to read it from memory. -/
private def valueOf {d : DType} {shape : Shape} (fn : Fn d shape) : LowerM ValueId := do
  if let some value := (← get).made[(← read).number fn]! then return value
  let some inst := loadInline? fn.whole | throw "lower: a function is read before it is made"
  let value ← compute d #[inst]
  setValue fn (some value)
  pure value

/-- The instruction that reads `t`. -/
private def load {d : DType} {shape : Shape} (t : Tensor d shape) : LowerM (Inst shape) := do
  if let some inst := loadInline? t then return inst
  return .load d { raw := t.raw, value := ← valueOf t.fn, view := t.view, inRange := t.inRange }

private def loadAll {args : List DType} {shape : Shape}
  : Operands args shape → LowerM (List (Inst shape))
  | .nil => pure []
  | .cons x rest => return (← load x) :: (← loadAll rest)

/-- Its last local is the element of `x` at each of `places`, or the identity of `f` for none. -/
private def loadAt
    {d : DType}
    {held space : Shape}
    (f : Fold)
    (x : Fn d held)
    (places : Tensor .i32 space)
  : LowerM (Expr space) := do
  match places.asView held with
  | some ⟨view, inRange⟩ => return #[← load ⟨x, view, inRange⟩]
  | none => return #[← load places, .gather (← valueOf x) held.numel 0 (f.identity d)]

--
-- Remaps
--

/--
`axes`, from the one that `into` steps furthest along, if it steps further along each than all after
it reach. No two places that differ along them then go to one.
-/
private def nest? {space : Shape} (into : View space) (axes : List (Fin space.size))
  : Option (List (Fin space.size)) :=
  let step (axis : Fin space.size) : Nat := into.strides[axis].natAbs
  let nest := axes.mergeSort fun a b => step b ≤ step a
  let (_, nested) := nest.foldr (init := (0, true)) fun axis (reach, nested) =>
    (reach + (space[axis] - 1) * step axis, nested && reach < step axis)
  if nested then some nest else none

/--
A value of `shape` where `f` folds, at each place, what goes there: the last local of `expr`, to
the place that `place` is. A kernel folds 32-bit words alone, which are all that WGSL has atomics
for, so it folds 16-bit floats as `f32`.
-/
private def lowerScatter
    (d : DType)
    {space : Shape}
    (f : Fold)
    (expr : Expr space)
    (place : Inst space)
    (shape : Shape)
  : LowerM ValueId := do
  let scatter (wide : DType) (expr : Expr space) : LowerM ValueId :=
    addValue (.tensor wide shape) (.generic {
      expr := expr.push place
      value := expr.size - 1
      target := .there expr.size shape.numel f })
  if d != .f16 then scatter d expr else
  let wide ← scatter .f32 (expr.push (.apply (.convert (source := d) .value .f32) [expr.size - 1]))
  let narrow : Inst shape := .apply (.convert (source := .f32) .value d) [0]
  compute d #[.load .f32 (.whole wide shape), narrow]

/--
A value of `shape` with the last local of `expr` where `into` sends it, which steps along every
axis with more than one element, and the identity of `f` elsewhere.
-/
private def lowerSpread
    (d : DType)
    {space : Shape}
    (f : Fold)
    (expr : Expr space)
    (into : View space)
    (shape : Shape)
  : LowerM ValueId := do
  match nest? into ((List.finRange space.size).filter (space[·] != 1)) with
  | some nest =>
    let source ← match expr with
      | #[.load _ view] => pure view
      | _ => pure (.whole (← compute d expr) space)
    compute d (shape := shape) #[.spread source into nest (f.identity d)]
  -- Nothing in Glean makes a view with axes that overlap, as those of a window that slides do.
  | none => lowerScatter d f expr (.place into) shape

/--
A value of `shape` that `fold` makes, by a step for each axis that it goes over, the first of them
first. A thread for each place along the other axes folds that one, where a thread for each place
of `shape` would go over all of them alone.
-/
private partial def foldInTurn (d : DType) {shape : Shape} (fold : FoldLoop shape)
  : LowerM ValueId := do
  if let axis :: _ :: _ := fold.over then
    if apart : ∀ i, fold.axes i ≠ axis then
      let inner := fold.space.eraseAxis axis
      let along : FoldLoop inner :=
        { fold with axes := fold.space.skip axis, same := fold.space.getElem_skip axis }
      let value ← compute d #[.folded d] (some along)
      return ← foldInTurn d {
        axes := fun i => fold.space.unskip (apart i)
        same := fun i => (fold.space.getElem_unskip (apart i)).trans (fold.same i)
        body := #[.load d (.whole value inner)]
        value := 0
        f := fold.f }
  compute d #[.folded d] (some fold)

/--
A value of `shape` where `f` folds, at each place, the last locals of `expr` that `into` sends
there. What is along an axis that `into` does not step along goes to one place, which one thread
goes over, so this takes no atomics.
-/
private def lowerFold
    (d : DType)
    {space : Shape}
    (f : Fold)
    (expr : Expr space)
    (into : View space)
    (shape : Shape)
  : LowerM ValueId := do
  let value := expr.size - 1
  match (View.id shape).renaming? into with
  | some ⟨axes, same⟩ =>
    if place : space = shape ∧ into.dense then compute d (place.1 ▸ expr)
    else foldInTurn d { axes, same, body := expr, value, f }
  | none =>
    let kept := (List.finRange space.size).filter fun axis =>
      space[axis] != 1 && into.strides[axis] != 0
    if (List.finRange space.size).all fun axis => space[axis] == 1 || kept.contains axis then
      lowerSpread d f expr into shape
    else
      -- The fold of what goes to one place, close together, and then each where it goes.
      let inner : Shape := (kept.map (space[·])).toArray
      let folded ← foldInTurn d (shape := inner) {
        axes := fun i => kept[i.val]'(by simpa [inner] using i.isLt)
        same := by simp [inner]
        body := expr
        value
        f }
      let strides := ⟨(kept.map (into.strides[·])).toArray, by simp [inner]⟩
      let into : View inner := { offset := into.offset, strides }
      lowerSpread d f #[.load d (.whole folded inner)] into shape

private def lowerRemap
    {d : DType}
    {held space : Shape}
    (f : Fold)
    (x : Fn d held)
    (source target : Tensor .i32 space)
    (shape : Shape)
  : LowerM ValueId := do
  let expr ← loadAt f x source
  match target.asView shape with
  | some ⟨into, _⟩ => lowerFold d f expr into shape
  | none => lowerScatter d f expr (← load target) shape

--
-- Programs
--

/-- The value of `fn`, whose parameters are of `types`, unless it is computed where it is read. -/
private def lowerFn (types : List Ty) {d : DType} {shape : Shape}
  : Fn d shape → LowerM (Option ValueId)
  | .param number =>
    if types[number]? == some (.tensor d shape) then
      some <$> addValue (.tensor d shape) (.param number)
    else throw s!"lower: no parameter {number} is a {repr d} of shape {shape}"
  | .map _ .nil => pure none
  | .map f xs => do
    let loads ← loadAll xs
    compute d (loads.toArray.push (.apply f (List.range loads.length)))
  | .remap f x source target => lowerRemap f x source target shape

/-- A step or a few for each `Fn` of the graph of `outputs`, whose parameters are of `types`. -/
private def Steps.of (types : List Ty) (outputs : List AnyFn) : Except String Steps := do
  let (graph, outputs, _) := Graph.of outputs
  let build : LowerM (List ValueId) := do
    for ⟨fn⟩ in graph.fns do
      setValue fn (← lowerFn types fn)
    outputs.mapM (valueOf ·.fn)
  let start := { made := Array.replicate graph.fns.size none }
  let (outputs, { values, .. }) ← (build.run graph).run start
  pure { values, outputs := outputs.toArray }

/-- The program that computes `f` of its parameters. -/
def Program.stage
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (f : I Tensor → O Tensor)
  : Except String Program := do
  let outputs := PyTree.toList (fun _ _ (t : Tensor _ _) => ⟨t.dense.2.1⟩) (f params)
  let steps ← Steps.of (PyTree.tys I) outputs
  pure steps.fuse

end Glean.Lower

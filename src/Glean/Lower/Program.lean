import Glean.Basic
import Glean.Util.Graph
import Glean.Lower.IR

namespace Glean.Lower

--
-- What is lowered so far
--

private structure Lowered extends Program where
  /-- The value of each `Fn` of the graph that has one yet, by its number. -/
  made : Array (Option ValueId)

private abbrev LowerM := ReaderT Graph (StateT Lowered (Except String))

private def addValue (type : Ty) : LowerM ValueId :=
  modifyGet fun lowered =>
    (lowered.types.size, { lowered with types := lowered.types.push type })

/-- A new value: the local `source` of `expr`, which `fold` comes before, put at `target`. -/
private def addKernel
    (type : Ty)
    {shape : Shape}
    (expr : Expr shape)
    (source : LocalId)
    (fold : Option (FoldLoop shape) := none)
    (target : Target := .here)
  : LowerM ValueId := do
  let value ← addValue type
  let kernel := { fold, expr, writes := #[{ value, source, target }] }
  modify fun lowered => { lowered with kernels := lowered.kernels.push kernel }
  pure value

/-- A new value: the last local of `expr` at each place of `shape`, which `fold` comes before. -/
private def compute
    (d : DType)
    {shape : Shape}
    (expr : Expr shape)
    (fold : Option (FoldLoop shape) := none)
  : LowerM ValueId :=
  addKernel (.tensor d shape) expr (expr.size - 1) fold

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

/-- `expr` and then the instructions that read `xs`, none twice, with the local of each of `xs`. -/
private def loadAll {args : List DType} {shape : Shape} (expr : Expr shape)
  : TensorsOfShape args shape → LowerM (Expr shape × List LocalId)
  | .nil => pure (expr, [])
  | .cons x rest => do
    let (expr, operand) := expr.add (← load x)
    let (expr, operands) ← loadAll expr rest
    pure (expr, operand :: operands)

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
What values of `d` are folded as. WGSL has atomics for 32-bit words alone, and a sum of 16-bit
floats would stop growing at 2048 ones.
-/
private def foldedAs (d : DType) : DType :=
  if d == .f16 then .f32 else d

/-- `expr`, whose last local is a `held`, and then that as a `wanted`. -/
private def Expr.cast {space : Shape} (expr : Expr space) (held wanted : DType) : Expr space :=
  if held == wanted then expr
  else expr.push (.apply (.convert (source := held) .value wanted) [expr.size - 1])

/--
A value of `shape` where `f` folds, at each place, what goes there: the last local of `expr`, to
the place that `place` is.
-/
private def lowerScatter
    (d : DType)
    {space : Shape}
    (f : Fold)
    (expr : Expr space)
    (place : Inst space)
    (shape : Shape)
  : LowerM ValueId := do
  let wide := foldedAs d
  let expr := expr.cast d wide
  let (placed, place) := expr.add place
  let folded ← addKernel (.tensor wide shape) placed (expr.size - 1)
    (target := .there place shape.numel f)
  if wide == d then pure folded
  else compute d (shape := shape) (Expr.cast #[.load wide (.whole folded shape)] wide d)

/--
A value of `shape` with the last local of `expr` where `into` sends it, and the identity of `f`
elsewhere. `nest` is the axes with more than one element, all of which `into` steps along, as
`nest?` has them.
-/
private def lowerSpread
    (d : DType)
    {space : Shape}
    (f : Fold)
    (expr : Expr space)
    (into : View space)
    (nest : List (Fin space.size))
    (shape : Shape)
  : LowerM ValueId := do
  let source ← match expr with
    | #[.load _ view] => pure view
    | _ => pure (.whole (← compute d expr) space)
  compute d (shape := shape) #[.spread source into nest (f.identity d)]

/--
A value of `shape` that `fold` makes of values that are a `foldedAs d`, by a kernel for each axis
that it goes over, the first of them first. A thread for each place along the other axes folds that
one, where a thread for each place of `shape` would go over all of them alone. Only the last kernel
rounds to `d`.
-/
private partial def foldInTurn (d : DType) {shape : Shape} (fold : FoldLoop shape)
  : LowerM ValueId := do
  let wide := foldedAs d
  if let axis :: _ :: _ := fold.over then
    if apart : ∀ i, fold.axes i ≠ axis then
      let inner := fold.space.eraseAxis axis
      let along : FoldLoop inner :=
        { fold with axes := fold.space.skip axis, same := fold.space.getElem_skip axis }
      let value ← compute wide #[.folded wide 0] (some along)
      return ← foldInTurn d {
        axes := fun i => fold.space.unskip (apart i)
        same := fun i => (fold.space.getElem_unskip (apart i)).trans (fold.same i)
        body := #[.load wide (.whole value inner)]
        values := fold.values.map fun (_, f) => (0, f) }
  compute d (Expr.cast #[.folded wide 0] wide d) (some fold)

/--
A value of `shape` where `f` folds the last local of `body`, a `d`, over the axes of its space that
are none of `axes`.
-/
private def foldOver
    (d : DType)
    {shape space : Shape}
    (axes : Fin shape.size → Fin space.size)
    (same : ∀ i, space[axes i] = shape[i])
    (body : Expr space)
    (f : Fold)
  : LowerM ValueId :=
  let body := body.cast d (foldedAs d)
  foldInTurn d { axes, same, body, values := #[(body.size - 1, f)] }

/--
A value of `shape` where `f` folds, at each place, the last locals of `expr` that `into` sends
there. What is along an axis that `into` does not step along goes to one place, which one thread
goes over, so this takes no atomics unless the axes that it does step along overlap.
-/
private def lowerFold
    (d : DType)
    {space : Shape}
    (f : Fold)
    (expr : Expr space)
    (into : View space)
    (shape : Shape)
  : LowerM ValueId := do
  match (View.id shape).renaming? into with
  | some ⟨axes, same⟩ =>
    if place : space = shape ∧ into.dense then compute d (place.1 ▸ expr)
    else foldOver d axes same expr f
  | none =>
    let kept := (List.finRange space.size).filter fun axis =>
      space[axis] != 1 && into.strides[axis] != 0
    -- Nothing in Glean makes a view with axes that overlap, as those of a window that slides do.
    let some nest := nest? into kept | lowerScatter d f expr (.place into) shape
    if (List.finRange space.size).all fun axis => space[axis] == 1 || kept.contains axis then
      lowerSpread d f expr into nest shape
    else
      -- The fold of what goes to one place, close together, and then each where it goes.
      let inner : Shape := (kept.map (space[·])).toArray
      let axes (i : Fin inner.size) := kept[i.val]'(by simpa [inner] using i.isLt)
      let folded ← foldOver d axes (by simp [axes, inner]) expr f
      let strides := ⟨(kept.map (into.strides[·])).toArray, by simp [inner]⟩
      let nest := nest.filterMap fun axis => (List.finRange inner.size).find? (axes · == axis)
      lowerSpread d f #[.load d (.whole folded inner)] { offset := into.offset, strides } nest shape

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
  | .param number => do
    unless types[number]? == some (.tensor d shape) do
      throw s!"lower: no parameter {number} is a {repr d} of shape {shape}"
    let value ← addValue (.tensor d shape)
    modify fun lowered => { lowered with inputs := lowered.inputs.push (number, value) }
    pure (some value)
  | .map _ .nil => pure none
  | .map f xs => do
    let (expr, operands) ← loadAll #[] xs
    compute d (expr.push (.apply f operands))
  | .remap f x source target => lowerRemap f x source target shape

/-- A kernel or a few for each `Fn` of the graph of `outputs`, whose parameters are of `types`. -/
private def Program.of (types : List Ty) (outputs : List AnyFn) : Except String Program := do
  let graph := Graph.of outputs
  let build : LowerM (List ValueId) := do
    for ⟨fn⟩ in graph.fns do
      setValue fn (← lowerFn types fn)
    outputs.mapM (valueOf ·.fn)
  let start : Lowered := { made := Array.replicate graph.fns.size none }
  let (outputs, lowered) ← (build.run graph).run start
  pure { lowered.toProgram with outputs := outputs.toArray }

/-- The program that computes `f` of its parameters, a kernel or a few for each `Fn`. -/
def Program.lower
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (f : I Tensor → O Tensor)
  : Except String Program :=
  let outputs := PyTree.toList (fun _ _ (t : Tensor _ _) => ⟨t.dense.2.1⟩) (f params)
  Program.of (PyTree.tys I) outputs

end Glean.Lower

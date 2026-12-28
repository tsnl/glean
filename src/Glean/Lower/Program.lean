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

private def addKernel (kernel : Kernel) : LowerM Unit :=
  modify fun lowered => { lowered with kernels := lowered.kernels.push kernel }

/-- A new value: the last local of `expr` at each place of `shape`, which `loop` comes before. -/
private def compute
    (d : DType)
    {shape : Shape}
    (expr : Expr shape)
    (loop : Option (Loop shape) := none)
  : LowerM ValueId := do
  let value ← addValue (.tensor d shape)
  addKernel { loop, expr, writes := #[{ value, source := expr.size - 1 }] }
  pure value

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
What values of `d` are folded as, and carried along a scan. WGSL has atomics for 32-bit words alone,
and a sum of 16-bit floats would stop growing at 2048 ones.
-/
private def foldedAs (d : DType) : DType :=
  if d == .f16 then .f32 else d

/-- `expr`, and its local `x`, a `held`, as a `wanted`. -/
private def Expr.as {space : Shape} (expr : Expr space) (x : LocalId) (held wanted : DType)
  : Expr space × LocalId :=
  if held == wanted then (expr, x)
  else expr.add (.apply (.convert (source := held) .value wanted) [x])

/-- `expr`, whose last local is a `held`, and then that as a `wanted`. -/
private def Expr.cast {space : Shape} (expr : Expr space) (held wanted : DType) : Expr space :=
  (expr.as (expr.size - 1) held wanted).1

/--
`body`, and then its last local, a `d`, folded by `f` into the one thing that a loop carries, which
starts as the identity of `f`.
-/
private def Expr.fold {space : Shape} (body : Expr space) (d : DType) (f : Fold)
  : Expr space × Carry :=
  let x := body.size - 1
  let (body, carried) := body.add (.carried d 0)
  let pick (ifLess otherwise : LocalId) :=
    let (body, less) := body.add (.apply (.lt (d := d)) [carried, x])
    body.add (.apply (.select (d := d)) [less, ifLess, otherwise])
  let (body, next) := match f with
    | .add => body.add (.apply (.add (d := d)) [carried, x])
    | .mul => body.add (.apply (.mul (d := d)) [carried, x])
    | .max => pick x carried
    | .min => pick carried x
  (body, { start := .const (f.identity d), next })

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
  let folded ← addValue (.tensor wide shape)
  let target := .there place shape.numel f
  addKernel { expr := placed, writes := #[{ value := folded, source := expr.size - 1, target }] }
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
A value of `shape` where `f` folds the last local of `body`, a `foldedAs d`, over the axes of its
space that are none of `axes`: by a kernel for each of them, the first first. A thread for each
place along the other axes folds that one, where a thread for each place of `shape` would go over
all of them alone. Only the last kernel rounds to `d`.
-/
private partial def foldInTurn
    (d : DType)
    {shape space : Shape}
    (axes : Fin shape.size → Fin space.size)
    (same : ∀ i, space[axes i] = shape[i])
    (body : Expr space)
    (f : Fold)
  : LowerM ValueId := do
  let wide := foldedAs d
  let (body, carry) := body.fold wide f
  let loop : Loop shape := { axes, same := fun i => by simp [same i], body, carries := #[carry] }
  if let (axis, _) :: _ :: _ := loop.over then
    if apart : ∀ i, axes i ≠ axis then
      let inner := space.eraseAxis axis
      let along : Loop inner :=
        { loop with
          axes := space.skip axis, part := fun _ => 1
          same := fun i => by simpa using (space.getElem_skip axis i).symm }
      let value ← compute wide #[.carried wide 0] (some along)
      return ← foldInTurn d (fun i => space.unskip (apart i))
        (fun i => (space.getElem_unskip (apart i)).trans (same i))
        #[.load wide (.whole value inner)] f
  compute d (Expr.cast #[.carried wide 0] wide d) (some loop)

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
  foldInTurn d axes same (body.cast d (foldedAs d)) f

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
-- Scans
--

/-- How many places of a scan one thread walks at most. A longer scan is cut into parts. -/
private def longestWalk : Nat := 512

/-- How many places each part has: so few that its walk is short, and so many that they are few. -/
private def partLength : Nat := 256

/-- `shape`, but for as many elements along `axis` as there are parts of `length` along it. -/
private def _root_.Glean.Shape.parts (shape : Shape) (axis : Fin shape.size) (length : Nat)
  : Shape :=
  shape.set axis ((shape[axis] + length - 1) / length)

/-- A walk of each part of `length` along `axis` of `shape`. -/
private def partsLoop
    {shape : Shape}
    (axis : Fin shape.size)
    (length : Nat)
    (backward : Bool)
    (body : Expr shape)
    (carries : Array Carry)
    (writes : Array Write := #[])
  : Loop (shape.parts axis length) where
  axes i := ⟨i.val, by simpa [Shape.parts] using i.isLt⟩
  part i := if i.val = axis.val then length else 1
  same i := by
    obtain ⟨i, _⟩ := i
    by_cases along : axis.val = i
    · simp [Shape.parts, along]
    · have apart : ¬i = axis.val := fun same => along same.symm
      simp [Shape.parts, Array.getElem_set, along, apart]
  backward
  body
  carries
  writes

/--
`body`, and then a step of a scan from what a thread carries as `number`: that times the local `a`,
plus the local `b` if there is one. With it come the local that is carried and the next of it.
-/
private def Expr.step
    {space : Shape}
    (body : Expr space)
    (d : DType)
    (number : Nat)
    (a : LocalId)
    (b : Option LocalId)
  : Expr space × LocalId × LocalId :=
  let (body, carried) := body.add (.carried d number)
  let (body, scaled) := body.add (.apply (.mul (d := d)) [a, carried])
  let (body, next) := match b with
    | some b => body.add (.apply (.add (d := d)) [scaled, b])
    | none => (body, scaled)
  (body, carried, next)

/--
What each part of `length` of a scan makes of whatever is carried into it: that times the first of
these values, plus the second. Two steps of a scan are one, of the product of what they multiply by,
so a thread that walks a part carries both from its start. `body` reads what the scan multiplies by
and adds, as its locals `a` and `b`.
-/
private def lowerParts
    (d : DType)
    {shape : Shape}
    (body : Expr shape)
    (a b : LocalId)
    (axis : Fin shape.size)
    (length : Nat)
    (backward : Bool)
  : LowerM (ValueId × ValueId) := do
  let (body, _, scale) := body.step d 0 a none
  let (body, _, shift) := body.step d 1 a (some b)
  let carries : Array Carry := #[
    { start := .const (DType.ofFloat 1 : d.Host), next := scale },
    { start := .const (DType.ofFloat 0 : d.Host), next := shift }]
  let type := .tensor d (shape.parts axis length)
  let (scales, shifts) := (← addValue type, ← addValue type)
  addKernel {
    loop := some (partsLoop axis length backward body carries)
    expr := #[.carried d 0, .carried d 1]
    writes := #[{ value := scales, source := 0 }, { value := shifts, source := 1 }] }
  pure (scales, shifts)

/--
A value of `shape` that is the scan of what `a` and `b` read, each a `d`. A thread walks along
`axis`, leaves what it carries at each place, and then makes the next of that.

A long walk is cut into parts, which threads walk at once: a scan over the parts, of what each makes
of whatever is carried into it, gives what is carried into each, and from that the parts walk.
-/
private partial def lowerScan
    (d : DType)
    {shape : Shape}
    (a b : Inst shape)
    (axis : Fin shape.size)
    (backward : Bool)
    (start : d.Host)
  : LowerM ValueId := do
  let wide := foldedAs d
  let start : wide.Host := DType.ofFloat (DType.toFloat start)
  let (body, a) := Expr.add #[] a
  let (body, b) := body.add b
  let (body, a) := body.as a d wide
  let (body, b) := body.as b d wide
  let value ← addValue (.tensor d shape)
  let (walk, carried, next) := body.step wide 0 a (some b)
  let (walk, left) := walk.as carried wide d
  let writes := #[{ value, source := left }]
  if shape[axis] ≤ longestWalk then
    let carries : Array Carry := #[{ start := .const start, next }]
    let same (i : Fin (shape.eraseAxis axis).size) := (shape.getElem_skip axis i).symm
    let loop : Loop (shape.eraseAxis axis) :=
      { axes := shape.skip axis, same := fun i => by simpa using same i
        backward, body := walk, carries, writes }
    addKernel { loop := some loop, expr := #[], writes := #[] }
  else
    let parts := shape.parts axis partLength
    let (scales, shifts) ← lowerParts wide body a b axis partLength backward
    let read (value : ValueId) : Inst parts := .load wide (.whole value parts)
    let along : Fin parts.size := ⟨axis.val, by simp [parts, Shape.parts]⟩
    let entering ← lowerScan wide (read scales) (read shifts) along backward start
    let carries : Array Carry := #[{ start := (.own entering : Start wide), next }]
    let loop := partsLoop axis partLength backward walk carries writes
    addKernel { loop := some loop, expr := #[], writes := #[] }
  pure value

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
  | .scan a b axis backward start => do
    lowerScan d (← load a) (← load b) axis backward start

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

import Glean.Lower.IR

namespace Glean.Lower

/-!
Lowering fuses greedily. It keeps open the kernels that later steps may still join, and a kernel
closes, joining the program's steps, once a step reads it through a view that does not read each
element where it is, or its block ends. A step that reads open kernels only at the element it is
at joins them, as one kernel, in which what it reads are locals. So a kernel computes no element
twice, and what it reads through other views runs before it.
-/

private instance {In : DType → Shape → Type} : Inhabited (Step In) :=
  ⟨.elementwise (shape := #[]) #[] #[]⟩

/-- The value of `buffer`, if a literal with one element holds it, which a kernel inlines. -/
private def scalarOf
    {In : DType → Shape → Type}
    (steps : Array (Step In))
    (buffer : BufferId)
  : Option ((d : DType) × d.Host) :=
  steps.findSome? fun
    | .literal (d := d) (shape := shape) value made =>
      if h : shape = #[] then
        if made == buffer then let scalar : Data d #[] := h ▸ value; some ⟨d, scalar[0]⟩ else none
      else none
    | _ => none

/--
`expr` appended to `into`, whose buffers `writes` gives the locals of, and the local each local of
`expr` became: a load of one of those buffers at the element is its local, a load of a literal
with one element is its value, and a load of a view loaded before is that load.
-/
private def appendExpr
    {In : DType → Shape → Type}
    {shape : Shape}
    (steps : Array (Step In))
    (into : Expr shape)
    (writes : Array Write)
    (expr : Expr shape)
  : Expr shape × Array LocalId :=
  expr.foldl (init := (into, #[])) fun (into, map) inst =>
    let push (inst : ScalarOp shape) := (into.push inst, map.push into.size)
    match inst with
    | .load _ view =>
      let made := if view.contiguous then writes.find? (·.buffer == view.buffer) else none
      let same : ScalarOp shape → Bool
        | .load _ loaded => loaded.buffer == view.buffer && AxisMap.beq loaded.axes view.axes
        | _ => false
      match made, scalarOf steps view.buffer, into.findIdx? same with
      | some made, _, _ => (into, map.push made.value)
      | none, some ⟨_, value⟩, _ => push (.const value)
      | none, none, some loaded => (into, map.push loaded)
      | none, none, none => push inst
    | inst => push (inst.remapLocals (map.getD · 0))

/-- `kernel`, computing `expr` in the space it writes in too, and writing `writes` of its locals. -/
private def Step.append
    {In : DType → Shape → Type}
    {shape : Shape}
    (steps : Array (Step In))
    (expr : Expr shape)
    (writes : Array Write)
  : Step In → Step In
  | .elementwise (shape := over) into made =>
    if h : shape = over then
      let (into, map) := appendExpr steps into made (h ▸ expr)
      .elementwise into (made ++ remapWrites map writes)
    else .elementwise into made
  | .reduce (inputShape := inputShape) body folded operator axis epilogue made =>
    if h : shape = inputShape.eraseAxis axis then
      let (epilogue, map) := appendExpr steps epilogue made (h ▸ expr)
      .reduce body folded operator axis epilogue (made ++ remapWrites map writes)
    else .reduce body folded operator axis epilogue made
  | step => step

/-- `kernel` computing an element-wise kernel too. -/
private def Step.merge {In : DType → Shape → Type} (steps : Array (Step In)) (kernel : Step In)
  : Step In → Step In
  | .elementwise expr writes => kernel.append steps expr writes
  | _ => kernel

/-- The open kernels without those at `removed`, and those at `closed` in order. -/
private def partitionKernels
    {In : DType → Shape → Type}
    (kernels : Array (Step In))
    (removed closed : List Nat)
  : Array (Step In) × Array (Step In) :=
  let kept := kernels.zipIdx.filterMap fun (kernel, index) =>
    if removed.contains index then none else some kernel
  (kept, (closed.map (kernels[·]!)).toArray)

/--
The open kernels once a step computing `expr` over `shape` into `buffer` joins them, and the
kernels it closes, in order. It joins, as one kernel, the open kernels it reads only at the
element it is at, with one reduction at most, and closes the others it reads.
-/
def joinElementwise
    {In : DType → Shape → Type}
    {shape : Shape}
    (steps : Array (Step In))
    (kernels : Array (Step In))
    (expr : Expr shape)
    (buffer : BufferId)
  : Array (Step In) × Array (Step In) :=
  let read := (List.range kernels.size).filter fun index =>
    kernels[index]!.made.any expr.loadBuffers.contains
  let whole := read.filter fun index => kernels[index]!.made.all expr.loadsInPlace
  let reductions := whole.filter (kernels[·]! matches .reduce ..)
  let joined := reductions.take 1 ++ whole.filter (!kernels[·]! matches .reduce ..)
  let start : Step In := match joined with
    | first :: _ => kernels[first]!
    | [] => .elementwise (shape := shape) #[] #[]
  let fused := (joined.drop 1).foldl (fun fused index => fused.merge steps kernels[index]!) start
  let fused := fused.append steps expr #[⟨buffer, expr.size - 1⟩]
  let (kept, closed) := partitionKernels kernels read (read.filter (!joined.contains ·))
  (kept.push fused, closed)

/--
The open kernels once a reduction of `view` by `operator` along `axis` into `buffer` joins them,
and the kernels it closes. Its body starts as a copy of the open element-wise kernel that writes
`view`'s buffer, if it reads that at the element it is at. That kernel stays open for any other
reader, and then computes those elements a second time; with none, it goes. Any other kernel that
writes the buffer closes.
-/
def joinReduce
    {In : DType → Shape → Type}
    {inputShape : Shape}
    (steps : Array (Step In))
    (kernels : Array (Step In))
    (d : DType)
    (view : View inputShape)
    (operator : ReduceOp)
    (axis : Fin inputShape.size)
    (buffer : BufferId)
  : Array (Step In) × Array (Step In) :=
  let writer := kernels.findIdx? (·.made.contains view.buffer)
  let start : Option (Expr inputShape × Array Write) := do
    let .elementwise (shape := over) expr writes := kernels[← writer]! | none
    if h : over = inputShape then
      if view.contiguous then some (h ▸ expr, writes) else none
    else none
  let (into, writes) := start.getD (#[], #[])
  let (body, map) := appendExpr steps into writes #[.load d view]
  let reduction := .reduce body (map.getD 0 0) operator axis #[.reduced d] #[⟨buffer, 0⟩]
  let closed := match start, writer with
    | none, some writer => [writer]
    | _, _ => []
  let (kept, closed) := partitionKernels kernels closed closed
  (kept.push reduction, closed)

end Glean.Lower

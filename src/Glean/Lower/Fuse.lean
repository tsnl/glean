import Glean.Lower.IR

namespace Glean.Lower

/-!
Lowering fuses greedily. It keeps open the kernels that later steps may still join, and a kernel
closes, joining the program's steps, once a step reads it through a view that does not read each
element where it is, or its block ends. A step that reads open kernels only at the element it is
at joins them, as one kernel, in which what it reads are locals: no kernel computes an element of
a value once for each element that reads it, and what it reads through other views runs before it.
-/

/--
The instructions of `expr` added to `into`, a kernel's, and the local of `into` that each local of
`expr` became. `made` gives the local of each buffer the kernel computes, so a load of one of them
at the element it is at becomes that local, which is what fuses a step into the kernel. A load of
a view that `into` loads already becomes that load. Any other instruction is added, with its
operands renumbered.
-/
private def appendExpr
    {shape : Shape}
    (into : Expr shape)
    (made : Array Write)
    (expr : Expr shape)
  : Expr shape × Array LocalId :=
  expr.foldl (init := (into, #[])) fun (into, map) inst =>
    match inst with
    | .load _ view =>
      let computed := if view.contiguous then made.find? (·.buffer == view.buffer) else none
      let same : ScalarOp shape → Bool
        | .load _ loaded => loaded.buffer == view.buffer && AxisMap.beq loaded.axes view.axes
        | _ => false
      match computed, into.findIdx? same with
      | some computed, _ => (into, map.push computed.value)
      | none, some loaded => (into, map.push loaded)
      | none, none => (into.push inst, map.push into.size)
    | inst => (into.push (inst.remapLocals (map.getD · 0)), map.push into.size)

/-- What a kernel computes in `shape`, the space it writes in, and the kernel it is part of. -/
private structure Final (In : DType → Shape → Type) (shape : Shape) where
  expr : Expr shape
  writes : Array Write
  rebuild : Expr shape → Array Write → Step In

private def Final.fresh {In : DType → Shape → Type} {shape : Shape} : Final In shape :=
  ⟨#[], #[], fun expr writes => .elementwise expr writes⟩

/-- `final` computing `expr` too, and writing `writes` of its locals. -/
private def Final.append
    {In : DType → Shape → Type}
    {shape : Shape}
    (final : Final In shape)
    (expr : Expr shape)
    (writes : Array Write)
  : Final In shape :=
  let (into, map) := appendExpr final.expr final.writes expr
  { final with expr := into, writes := final.writes ++ writes.map (·.remap map) }

/-- What `kernel` computes where it writes, if that is `shape`: its own, or its epilogue's. -/
private def Step.final {In : DType → Shape → Type} (shape : Shape)
  : Step In → Option (Final In shape)
  | .elementwise (shape := over) expr writes =>
    if h : over = shape then some ⟨h ▸ expr, writes, fun expr writes => .elementwise expr writes⟩
    else none
  | .reduce (inputShape := inputShape) body folded operator axis epilogue writes =>
    if h : inputShape.eraseAxis axis = shape then
      some ⟨h ▸ epilogue, writes, fun epilogue => .reduce body folded operator axis (h ▸ epilogue)⟩
    else none
  | _ => none

/--
The open kernels once a step computing `expr` over `shape` into `buffer` joins them, and the
kernels it closes. It joins, as one kernel, the open kernels it reads only at the element it is
at, with one reduction at most, and closes the others it reads.
-/
def joinElementwise
    {In : DType → Shape → Type}
    {shape : Shape}
    (kernels : Array (Step In))
    (expr : Expr shape)
    (buffer : BufferId)
  : Array (Step In) × Array (Step In) :=
  let reads (kernel : Step In) := kernel.made.any expr.loadBuffers.contains
  let candidates := kernels.zipIdx.toList.filterMap fun (kernel, index) =>
    if reads kernel && kernel.made.all expr.loadsInPlace then
      (kernel.final shape).map ((index, kernel matches .reduce ..), ·)
    else none
  let joined := (candidates.filter (·.1.2)).take 1 ++ candidates.filter (!·.1.2)
  let start := (joined.head?.map (·.2)).getD .fresh
  let fused := (joined.drop 1).foldl (fun fused (_, final) => fused.append final.expr final.writes)
    start
  let fused := fused.append expr #[⟨buffer, expr.size - 1⟩]
  let isJoined (index : Nat) := joined.any (·.1.1 == index)
  let stays := kernels.zipIdx.filterMap fun (kernel, index) =>
    if reads kernel || isJoined index then none else some kernel
  let closed := kernels.zipIdx.filterMap fun (kernel, index) =>
    if reads kernel && !isJoined index then some kernel else none
  (stays.push (fused.rebuild fused.expr fused.writes), closed)

/--
The open kernels once a reduction of `operand` by `operator` along `axis` into `buffer` joins them,
and the kernels it closes. The open element-wise kernel that makes the buffer `operand` reads
moves into the reduction's body if `operand` reads it at the element it is at and nothing else
has yet to read any of the kernel's buffers: `pending` counts the reads to come, this one
included. Otherwise the kernel closes.
-/
def joinReduce
    {In : DType → Shape → Type}
    {inputShape : Shape}
    (kernels : Array (Step In))
    (d : DType)
    (operand : ScalarOp inputShape)
    (operator : ReduceOp)
    (axis : Fin inputShape.size)
    (pending : BufferId → Nat)
    (buffer : BufferId)
  : Array (Step In) × Array (Step In) :=
  let loaded : Option (View inputShape) := match operand with
    | .load _ view => some view
    | _ => none
  let read (kernel : Step In) := loaded.any (kernel.made.contains ·.buffer)
  let moved := do
    let view ← loaded
    let kernel ← kernels.find? read
    let last := kernel.made.all fun made => pending made == if made == view.buffer then 1 else 0
    if view.contiguous && kernel matches .elementwise .. && last then kernel.final inputShape
    else none
  let start := moved.getD .fresh
  let (body, map) := appendExpr start.expr start.writes #[operand]
  let reduction := .reduce body (map.getD 0 0) operator axis #[.reduced d] #[⟨buffer, 0⟩]
  ((kernels.filter (!read ·)).push reduction, kernels.filter (read · && moved.isNone))

end Glean.Lower

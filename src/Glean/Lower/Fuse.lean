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
`expr` appended to `into`, whose buffers `writes` gives the locals of, and the local each local of
`expr` became: a load of one of those buffers at the element is its local, and a load of a view
loaded before is that load.
-/
private def appendExpr
    {shape : Shape}
    (into : Expr shape)
    (writes : Array Write)
    (expr : Expr shape)
  : Expr shape × Array LocalId :=
  expr.foldl (init := (into, #[])) fun (into, map) inst =>
    match inst with
    | .load _ view =>
      let made := if view.contiguous then writes.find? (·.buffer == view.buffer) else none
      let same : ScalarOp shape → Bool
        | .load _ loaded => loaded.buffer == view.buffer && AxisMap.beq loaded.axes view.axes
        | _ => false
      match made, into.findIdx? same with
      | some made, _ => (into, map.push made.value)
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

/-- `kernel` as it closes, writing only the buffers that `read` says something has yet to read. -/
def Step.close {In : DType → Shape → Type} (read : BufferId → Bool) : Step In → Step In
  | .elementwise expr writes => .elementwise expr (writes.filter (read ·.buffer))
  | .reduce body folded operator axis epilogue writes =>
    .reduce body folded operator axis epilogue (writes.filter (read ·.buffer))
  | step => step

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
and the kernels it closes. If `operand` reads the buffer of an open element-wise kernel at the
element it is at, and is the one read `pending` of that kernel's buffers, the kernel moves into
the reduction's body. Otherwise the kernel that writes the buffer closes.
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
  let moves (kernel : Step In) := loaded.any fun view =>
    view.contiguous && kernel matches .elementwise .. &&
      kernel.made.all fun made => pending made == if made == view.buffer then 1 else 0
  let moved := kernels.findSome? fun kernel =>
    if read kernel && moves kernel then kernel.final inputShape else none
  let start := moved.getD .fresh
  let (body, map) := appendExpr start.expr start.writes #[operand]
  let reduction := .reduce body (map.getD 0 0) operator axis #[.reduced d] #[⟨buffer, 0⟩]
  ((kernels.filter (!read ·)).push reduction, kernels.filter (read · && moved.isNone))

end Glean.Lower

import Glean.Lower.IR
import Glean.Basic

namespace Glean.Lower

--
-- Structural lowering from first-order `Term` to `Program`
--

/-- The view that holds each variable in scope. -/
private abbrev LowerEnv : List Ty → Type :=
  HList fun ty => BufferView ty.shape

/--
The buffers, steps and blocks lowered so far: a step emitted now joins the block not yet ended,
whose parameters are `params`. `kernels` holds that block's kernels, in the order the term
completed them: each writes every buffer it computes until the block ends. `uses` counts the reads
of each buffer that the term has yet to lower. What ends a block leaves its reads counted, so as
the block ends a count says whether anything after it reads the buffer.
-/
private structure Lowered (I : (DType → Shape → Type) → Type) [PyTree I] where
  buffers : Array Ty := #[]
  steps : Array (Step (PyTree.Pos I)) := #[]
  blocks : Array Block := #[]
  params : Array BufferId := #[]
  kernels : Array (Step (PyTree.Pos I)) := #[]
  uses : Array Nat := #[]

private abbrev LowerM (I : (DType → Shape → Type) → Type) [PyTree I] :=
  StateT (Lowered I) (Except String)

/-- A new buffer of `ty`, made by the step `make` builds from its id, or else a parameter. -/
private def emitBuffer
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (ty : Ty)
    (make : Option (BufferId → Step (PyTree.Pos I)))
  : LowerM I (BufferView ty.shape) :=
  modifyGet fun lowered =>
    let buffer := lowered.buffers.size
    let steps := match make with
      | some make => lowered.steps.push (make buffer)
      | none => lowered.steps
    let lowered :=
      { lowered with buffers := lowered.buffers.push ty, steps, uses := lowered.uses.push 0 }
    (BufferView.whole buffer ty.shape, lowered)

/-- Count `count` more reads of `buffer` to come. -/
private def addUses
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (buffer : BufferId)
    (count : Nat)
  : LowerM I Unit :=
  modify fun lowered => { lowered with uses := lowered.uses.modify buffer (· + count) }

/-- Count a read of each of `views` as done. -/
private def readAll
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    {tys : List Ty}
    (views : LowerEnv tys)
  : LowerM I Unit :=
  modify fun lowered =>
    { lowered with
      uses := (views.toList (·.buffer)).foldl (fun uses buffer => uses.modify buffer (· - 1))
        lowered.uses }

--
-- Kernels
--

/-!
Lowering partitions a block's steps into kernels as it emits them, then sequences the kernels as
the block ends. A kernel computes its steps over one space, each reading another only at the
element it is at, as a local, so it computes no element twice. What a step reads through any other
view is a buffer, which the kernel that makes it must write first. So a step may join a kernel
only if no path from that kernel to the step leaves the kernel: a kernel never runs both before and
after another.
-/

/-- How many buffers a kernel may bind: WebGPU's default limit for one shader stage. -/
private def maxBindings : Nat := 8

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
        | .load _ loaded => loaded.same view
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
Whether something reads `buffer` besides the kernels left out of `others`: one of those kernels
loads it, or a read of it is still to come.
-/
private def readBeyond
    {In : DType → Shape → Type}
    (uses : Array Nat)
    (others : List (Step In))
    (buffer : BufferId)
  : Bool :=
  uses.getD buffer 0 > 0 || others.any (·.loadBuffers.contains buffer)

/-- Whether `step` binds few enough buffers: those it loads, and those of its own that `read`. -/
private def fits {In : DType → Shape → Type} (read : BufferId → Bool) (step : Step In) : Bool :=
  step.loadBuffers.size + (step.made.filter read).size ≤ maxBindings

/--
The kernels that each of `kernels` must run after, by index: those whose buffers it loads, and
theirs. Each round doubles the length of the chains it follows.
-/
private def waits {In : DType → Shape → Type} (kernels : Array (Step In)) : Array (List Nat) :=
  let direct := kernels.map fun kernel =>
    (List.range kernels.size).filter fun other =>
      (kernels[other]?.map (·.made.any kernel.loadBuffers.contains)).getD false
  (List.range (kernels.size.log2 + 1)).foldl (init := direct) fun waits _ =>
    waits.map fun ids => (ids ++ ids.flatMap (waits.getD · [])).eraseDups

/-- The kernel that computes the kernels `joined`, then `expr` into `buffer`. -/
private def fuse
    {In : DType → Shape → Type}
    {shape : Shape}
    (joined : List (Final In shape))
    (expr : Expr shape)
    (buffer : BufferId)
  : Step In :=
  let start : Final In shape := joined.head?.getD ⟨#[], #[], fun expr writes =>
    .elementwise expr writes⟩
  let fused := (joined.drop 1).foldl (fun fused final => fused.append final.expr final.writes) start
  let fused := fused.append expr #[⟨buffer, expr.size - 1⟩]
  fused.rebuild fused.expr fused.writes

/--
The kernels of the block that a step computing `expr` over `shape` into `buffer` joins, by index.
In order of preference: those it reads only at the element it is at, as many as fit, with one
reduction at most; a kernel over its space that it does not read; or none. It cannot join a kernel
that another kernel it reads must run after, since a path from that kernel to the step would
leave the kernel. A kernel it does not read is worth joining if both read one buffer, and costs
nothing if both wait on the same kernels: otherwise each would wait on what only the other needs.
-/
private def joinedBy
    {In : DType → Shape → Type}
    {shape : Shape}
    (uses : Array Nat)
    (kernels : Array (Step In))
    (expr : Expr shape)
    (buffer : BufferId)
  : List (Nat × Final In shape) :=
  let waitsOf := waits kernels
  let waits (id : Nat) := waitsOf.getD id []
  let named := kernels.zipIdx.toList.map fun (kernel, id) => (id, kernel)
  let reads (kernel : Step In) := kernel.made.any expr.loadBuffers.contains
  let read := named.filter (reads ·.2)
  let free (id : Nat) := read.all fun (other, _) => other == id || !(waits other).contains id
  let small (joined : List (Nat × Final In shape)) :=
    let others := (named.filter fun (id, _) => !joined.any (·.1 == id)).map (·.2)
    fits (fun made => made == buffer || readBeyond uses others made)
      (fuse (joined.map (·.2)) expr buffer)
  let final (id : Nat) (kernel : Step In) := (kernel.final shape).map (id, ·)
  let inPlace := read.filter fun (id, kernel) => free id && kernel.made.all expr.loadsInPlace
  let (reductions, rest) := inPlace.partition (·.2 matches .reduce ..)
  let joined := ((reductions.take 1 ++ rest).filterMap fun (id, kernel) => final id kernel).foldl
    (init := []) fun joined kernel =>
      if small (joined ++ [kernel]) then joined ++ [kernel] else joined
  let waiting := (read.flatMap fun (id, _) => id :: waits id).eraseDups
  let sibling := named.findSome? fun (id, kernel) =>
    let together := waiting.all (waits id).contains && (waits id).all waiting.contains
    let shares := kernel.loadBuffers.any expr.loadBuffers.contains
    if !reads kernel && free id && shares && together then
      (final id kernel).filter (small [·])
    else none
  if joined.isEmpty then sibling.toList else joined

/-- `lowered` once a step computing `expr` over `shape` into `buffer` joins the block's kernels. -/
private def Lowered.joinElementwise
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    {shape : Shape}
    (lowered : Lowered I)
    (expr : Expr shape)
    (buffer : BufferId)
  : Lowered I :=
  let joined := joinedBy lowered.uses lowered.kernels expr buffer
  let rest := lowered.kernels.zipIdx.filterMap fun (kernel, id) =>
    if joined.any (·.1 == id) then none else some kernel
  { lowered with kernels := rest.push (fuse (joined.map (·.2)) expr buffer) }

/--
`lowered` with a kernel that folds `operand` by `operator` along `axis` into `buffer`. What it
folds moves into its body as the block ends, if nothing else reads it.
-/
private def Lowered.startReduce
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    {inputShape : Shape}
    (lowered : Lowered I)
    (d : DType)
    (operand : ScalarOp inputShape)
    (operator : ReduceOp)
    (axis : Fin inputShape.size)
    (buffer : BufferId)
  : Lowered I :=
  let step := .reduce #[operand] 0 operator axis #[.reduced d] #[⟨buffer, 0⟩]
  { lowered with kernels := lowered.kernels.push step }

/--
Which values of `expr` a reduction that folds `root` takes into its body, and which it needs: from
`root` back to the loads, a value moves if all that read it in `expr` have moved and `elsewhere`
says nothing else reads its buffer, which `made` names.
-/
private def exclusiveCone
    {shape : Shape}
    (expr : Expr shape)
    (made : Array Write)
    (root : LocalId)
    (elsewhere : BufferId → Bool)
  : Array Bool × Array Bool :=
  let users (value : LocalId) := (List.range expr.size).filter fun user =>
    (expr[user]?.map (·.operands.contains value)).getD false
  let start := (Array.replicate expr.size false, (Array.replicate expr.size false).set! root true)
  (List.range (root + 1)).reverse.foldl (init := start) fun (moved, needed) value =>
    match needed[value]!, made.find? (·.value == value), expr[value]? with
    | true, some write, some inst =>
      if (users value).all (moved[·]!) && !elsewhere write.buffer then
        (moved.set! value true, inst.operands.foldl (·.set! · true) needed)
      else (moved, needed)
    | _, _, _ => (moved, needed)

/--
The body of a reduction that takes the values `moved` of `expr`, and where each local of `expr`
went. It copies the loads and constants it needs, and loads the buffer of a value it needs that
stays.
-/
private def takeCone
    {shape : Shape}
    (expr : Expr shape)
    (made : Array Write)
    (moved needed : Array Bool)
  : Expr shape × Array LocalId :=
  let dtypes := expr.dtypes
  expr.zipIdx.foldl (init := (#[], Array.replicate expr.size 0)) fun (taken, map) (inst, value) =>
    if !needed[value]! then (taken, map) else
    let inst := match made.find? (·.value == value) with
      | some write =>
        if moved[value]! then inst.remapLocals (map.getD · 0)
        else .load (dtypes.getD value .f32) (BufferView.whole write.buffer shape)
      | none => inst
    (taken.push inst, map.set! value taken.size)

/-- What is left of a kernel that computes `expr` once a reduction takes the values `moved`. -/
private def withoutCone
    {In : DType → Shape → Type}
    {shape : Shape}
    (expr : Expr shape)
    (made : Array Write)
    (moved : Array Bool)
  : Option (Step In) :=
  let left := made.filter (!moved[·.value]!)
  let (kept, map) := expr.prune (left.map (·.value))
  if left.isEmpty then none else some (.elementwise kept (left.map (·.remap map)))

/--
`kernels` once reduction `id` has taken into its body what it can of the element-wise kernel that
makes what it folds: each value that only the body reads, with the loads and constants those
need. A value the body needs that something else reads too stays where it is, and the body loads
its buffer. Nothing moves if either kernel would then bind too many buffers.
-/
private def absorb
    {In : DType → Shape → Type}
    (uses : Array Nat)
    (kernels : Array (Option (Step In)))
    (id : Nat)
  : Array (Option (Step In)) := Id.run do
  let some (.reduce (inputShape := inputShape) body _ operator axis epilogue writes) :=
    kernels[id]?.join | return kernels
  let some (ScalarOp.load _ view) := body[0]? | return kernels
  unless body.size == 1 && view.contiguous do return kernels
  let some source := kernels.findIdx? (·.any (·.made.contains view.buffer)) | return kernels
  let some (.elementwise (shape := over) expr made) := kernels[source]?.join | return kernels
  if h : over = inputShape then
    let some root := (made.find? (·.buffer == view.buffer)).map (·.value) | return kernels
    -- Of the reduction itself, only its epilogue reads what it folds from outside its body.
    let others := kernels.zipIdx.toList.filterMap fun (kernel, other) =>
      if other == source then none
      else if other == id then some (.elementwise epilogue #[])
      else kernel
    let (moved, needed) := exclusiveCone expr made root (readBeyond uses others)
    unless moved[root]! do return kernels
    let (taken, map) := takeCone expr made moved needed
    let reduction : Step In := .reduce (h ▸ taken) (map.getD root 0) operator axis epilogue writes
    let rest : Option (Step In) := withoutCone expr made moved
    let around (index : Nat) := (kernels.zipIdx.toList.filterMap fun (kernel, other) =>
      if other == index then none else if other == id then some reduction
      else if other == source then rest else kernel)
    let small := fits (readBeyond uses (around id)) reduction &&
      rest.all (fits (readBeyond uses (around source)))
    unless small do return kernels
    return (kernels.set! source rest).set! id (some reduction)
  else return kernels

/-- `steps` in an order where each comes after those that make what it loads. -/
private def sequence {In : DType → Shape → Type} (steps : List (Step In)) : Array (Step In) :=
  let ready (waiting : List (Step In)) (step : Step In) :=
    waiting.all fun other => !other.made.any step.loadBuffers.contains
  let (waiting, placed) := (List.range steps.length).foldl (init := (steps, #[]))
    fun (waiting, placed) _ =>
      match waiting.find? (ready waiting) with
      | some step => (waiting.filter (!·.made == step.made), placed.push step)
      | none => (waiting, placed)
  placed ++ waiting

/--
The block's kernels as steps, in the order they run: after what they load, the one that the
longest chain of kernels waits on first, and then as the term completed them. Each reduction
first takes into its body what only it reads, and each kernel writes the buffers that another
kernel loads or that something after the block reads.
-/
private def Lowered.sequenced
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (lowered : Lowered I)
  : Array (Step (PyTree.Pos I)) :=
  let absorbed := (List.range lowered.kernels.size).foldl (absorb lowered.uses)
    (lowered.kernels.map some)
  let kernels := absorbed.toList.filterMap id
  let steps := kernels.filterMap fun kernel =>
    let read (write : Write) := readBeyond lowered.uses kernels write.buffer
    let kept := kernel.mapWrites (·.filter read)
    if kept.made.isEmpty then none else some kept
  -- How long a chain of kernels waits on each one: the longest waits least.
  let waiting := (List.range steps.length).foldl (init := steps.map fun _ => 0) fun waiting _ =>
    steps.map fun step =>
      ((steps.zip waiting).filterMap fun (other, chain) =>
        if step.made.any other.loadBuffers.contains then some (chain + 1) else none).foldl max 0
  sequence (((steps.zip waiting).mergeSort (·.2 ≥ ·.2)).map (·.1))

/-- A new buffer of `ty`, which the kernels `join` gives compute. -/
private def emitKernel
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (ty : Ty)
    (join : Lowered I → BufferId → Lowered I)
  : LowerM I (BufferView ty.shape) :=
  modifyGet fun lowered =>
    let buffer := lowered.buffers.size
    let lowered :=
      { lowered with buffers := lowered.buffers.push ty, uses := lowered.uses.push 0 }
    (BufferView.whole buffer ty.shape, join lowered buffer)

/-- A buffer holding the last local of `expr` at each element of `shape`. -/
private def emitElementwise
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (d : DType)
    {shape : Shape}
    (expr : Expr shape)
  : LowerM I (BufferView shape) :=
  emitKernel (.tensor d shape) (·.joinElementwise expr)

/-- A load of `view`, or the value of the one-element literal it reads, which a kernel inlines. -/
private def emitLoad
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (d : DType)
    {shape : Shape}
    (view : BufferView shape)
  : LowerM I (ScalarOp shape) := do
  let scalar := (← get).steps.findSome? fun
    | .literal (d := d) (shape := over) value buffer =>
      if h : over = #[] then
        if buffer == view.buffer then
          let scalar : Data d #[] := h ▸ value
          some (ScalarOp.const (shape := shape) scalar[0])
        else none
      else none
    | _ => none
  pure (scalar.getD (.load d view))

private def uniformViews
    {ty : Ty}
  : (k : Nat) → LowerEnv (List.replicate k ty) → List (BufferView ty.shape)
  | 0, .nil => []
  | k + 1, .cons view rest => view :: uniformViews k rest

/-- The fold of `view` by `operator` along `axis`. -/
private def lowerReduce
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (d : DType)
    {inputShape : Shape}
    (view : BufferView inputShape)
    (operator : ReduceOp)
    (axis : Fin inputShape.size)
  : LowerM I (BufferView (inputShape.eraseAxis axis)) := do
  let outShape := inputShape.eraseAxis axis
  if inputShape[axis] == 0 then
    -- A reduction over an empty axis is its operator's identity.
    let identity : d.Host ← match operator with
      | .add => pure Datatype.zero
      | .mul => pure Datatype.one
      | .max | .min => throw "cannot reduce max or min over a size-0 axis"
    emitElementwise d #[(.const identity : ScalarOp outShape)]
  else
    let operand ← emitLoad d view
    emitKernel (.tensor d outShape) (·.startReduce d operand operator axis)

/-- A scatter's operand, summed so far: `origin` names the operand's axis that each axis was. -/
private structure Summed where
  shape : Shape
  view : BufferView shape
  origin : Vector Nat shape.size

/--
Sum `cur` over each of its first `count` axes that a view through `axes` steps no axis of its
buffer along, so reads the same element at every coordinate of: a scatter adds those up.
-/
private def sumUnread
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (d : DType)
    {raw shape : Shape}
    (axes : View raw shape)
  : (count : Nat) → Summed → LowerM I Summed
  | 0, cur => pure cur
  | i + 1, cur =>
    if h : i < cur.shape.size then
      let stepped := axes.axes.any (·.along.map (·.val) == some cur.origin[i])
      if stepped then sumUnread d axes i cur
      else do
        let axis : Fin cur.shape.size := ⟨i, h⟩
        let summed ← lowerReduce d cur.view .add axis
        let origin := (cur.origin.eraseIdx i h).cast (by simp [Shape.eraseAxis])
        sumUnread d axes i ⟨cur.shape.eraseAxis axis, summed, origin⟩
    else sumUnread d axes i cur

/--
The view that undoes a view that reads through `reads`, if that one reads every element of its
buffer once: its axes in another order. A scatter through it is then that view, which costs
nothing.
-/
private def unpermute
    {raw inner : Shape}
    (reads : Vector (AxisRead inner) raw.size)
  : Option (View inner raw) :=
  let readers (axis : Fin inner.size) :=
    (List.finRange raw.size).filter fun j => (reads[j]).source == some axis
  let whole := (List.finRange raw.size).all fun j =>
    let read := reads[j]
    read.offset == 0 && read.step == 1 && read.source.isSome
  let axes : Vector (AxisRead raw) inner.size :=
    Vector.ofFn fun axis => { source := (readers axis).head? }
  if whole && (List.finRange inner.size).all fun axis => (readers axis).length == 1 then
    if inRange : ∀ axis : Fin inner.size, (axes[axis]).InRange inner[axis] then
      some { axes, inRange }
    else none
  else none

/--
For each axis of a scatter's source, the first axis of its space whose read steps along it.
-/
private def scatterSuppliers
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    {shape inner : Shape}
    (reads : Vector (AxisRead inner) shape.size)
  : LowerM I (Vector (Fin shape.size) inner.size) :=
  let supplier (axis : Fin inner.size) :=
    (List.finRange shape.size).find? fun j => (reads[j]).along == some axis
  (Vector.ofFn supplier).mapM fun
    | some j => pure j
    | none => throw "scatter: no axis of the space steps along an axis of the source"

private def lowerPrim
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
  : {args : List Ty} → {res : Ty} → Prim args res → LowerEnv args → LowerM I (BufferView res.shape)
  | _, _, .literal (d := d) (shape := shape) value, .nil =>
    emitBuffer (.tensor d shape) (some (.literal value))
  | _, _, .view axes, .cons view .nil => pure (BufferView.compose axes view)
  | _, _, .op (d := d) (shape := shape) (k := k) operator, operands => do
    let loads ← (uniformViews k operands).toArray.mapM (emitLoad (shape := shape) d)
    emitElementwise d (loads.push (.op operator (Vector.ofFn (·.val))))
  | _, _, .lt (d := d), .cons a (.cons b .nil) => do
    emitElementwise .i32 #[← emitLoad d a, ← emitLoad d b, .lt 0 1]
  | _, _, .select (d := d), .cons mask (.cons a (.cons b .nil)) => do
    emitElementwise d #[← emitLoad .i32 mask, ← emitLoad d a, ← emitLoad d b, .select 0 1 2]
  | _, _, .reduce (d := d) operator axis, .cons view .nil => lowerReduce d view operator axis
  | _, _, .scatterAdd (d := d) (raw := raw) (shape := shape) axes, .cons view .nil => do
    let summed ← sumUnread d axes shape.size ⟨shape, view, Vector.ofFn (·.val)⟩
    -- What is left of the operand has an axis for each one the view steps along.
    let onto : Vector (AxisRead summed.shape) raw.size :=
      axes.axes.map fun read =>
        let source := read.along.bind fun axis =>
          (List.finRange summed.shape.size).find? (summed.origin[·] == axis.val)
        { source, offset := read.offset, step := read.step }
    match unpermute onto with
    | some back => pure (BufferView.compose back summed.view)
    | none =>
      -- A source with no elements lands none, and may view a buffer too empty to bind.
      let landed : ScalarOp raw ←
        if summed.shape.numel == 0 then pure (.const (Datatype.zero : d.Host))
        else .scatter d summed.view onto <$> scatterSuppliers onto
      emitElementwise d #[landed]

--
-- Control flow as blocks
--

/-- End the block being lowered with `exit`, after its kernels, and return its index. -/
private def endBlock
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (exit : Exit)
  : LowerM I Nat :=
  modifyGet fun lowered =>
    let steps := lowered.steps ++ lowered.sequenced
    let block := { params := lowered.params, stop := steps.size, exit }
    let blocks := lowered.blocks.push block
    (lowered.blocks.size, { lowered with steps, blocks, params := #[], kernels := #[] })

/-- A parameter for each entry of `tys`, in order, at the start of the block being lowered. -/
private def emitParams
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
  : (tys : List Ty) → LowerM I (LowerEnv tys)
  | [] => pure .nil
  | ty :: rest => do
    let param ← emitBuffer ty none
    modify fun lowered => { lowered with params := lowered.params.push param.buffer }
    pure (.cons param (← emitParams rest))

/--
A whole buffer for each view, to assign to a block's parameters: what a view broadcasts or reads
out of order is copied into a buffer first.
-/
private def jumpArgs
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    {tys : List Ty}
    (views : LowerEnv tys)
  : LowerM I (Array BufferId) := do
  let whole ← views.mapM (G := fun _ => BufferId) fun {ty} view =>
    if view.contiguous then pure view.buffer
    else do
      let whole ← emitElementwise ty.dtype #[← emitLoad ty.dtype view]
      -- The jump reads the copy.
      addUses whole.buffer 1
      pure whole.buffer
  pure (whole.toList fun buffer => buffer).toArray

/-- End the block being lowered with a jump to `target` that passes `views` on. -/
private def jumpTo
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    {tys : List Ty}
    (target : Nat)
    (views : LowerEnv tys)
  : LowerM I Nat := do
  endBlock (.jump target (← jumpArgs views))

/-- Point the exit of `block` at `target`, which was not known when it ended. -/
private def retarget
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (block target : Nat)
  : LowerM I Unit :=
  modify fun lowered =>
    { lowered with
      blocks := lowered.blocks.modify block fun found =>
        { found with
          exit := match found.exit with
            | .jump _ args => .jump target args
            | .jumpIfZero cond _ => .jumpIfZero cond target
            | .done => .done } }

/-- End the block being lowered by jumping to the next one with `views`, and return its index. -/
private def enter
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    {tys : List Ty}
    (views : LowerEnv tys)
  : LowerM I Nat := do
  let header := (← get).blocks.size + 1
  let _ ← jumpTo header views
  pure header

/-- How a lowered term ends. -/
private inductive Exits (tys : List Ty) where
  /-- In the block being lowered, which goes on with `results`. -/
  | through (results : LowerEnv tys)
  /-- In `blocks`, each ending in a jump that `join` points at the block its results start. -/
  | jumps (blocks : List Nat)

/-- End the block being lowered with a jump, whose target is set by `join`, unless it ended. -/
private def leave
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    {tys : List Ty}
  : Exits tys → LowerM I (List Nat)
  | .through results => do pure [← jumpTo 0 results]
  | .jumps blocks => pure blocks

/--
Start a block with a parameter for each of `tys`, and point each jump `leave` made at it. Without
such a jump, nothing reaches it, and there is no block.
-/
private def join
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (tys : List Ty)
    (jumps : List Nat)
  : LowerM I (Option (LowerEnv tys)) := do
  if jumps.isEmpty then
    pure none
  else
    let target := (← get).blocks.size
    for block in jumps do
      retarget block target
    pure (some (← emitParams tys))

/-- Whether `term` recurs to the loop `depth` loops out from it. -/
private def recursTo {c : Context} {tys : List Ty} (depth : Nat) : Term c tys → Bool
  | .exit _ => false
  | .let_ _ _ body => recursTo depth body
  | .branch _ ifNonzero ifZero => recursTo depth ifNonzero || recursTo depth ifZero
  | .loop _ body rest => recursTo (depth + 1) body || recursTo depth rest
  | .recur label _ => label.position == depth

/-- How often `term` names the variable at `index` of its context's values. -/
private def usesOf {c : Context} {tys : List Ty} (index : Nat) : Term c tys → Nat
  | .exit vars => named vars
  | .let_ _ operands body => named operands + usesOf (index + 1) body
  | .branch cond ifNonzero ifZero =>
    (if cond.position == index then 1 else 0) + usesOf index ifNonzero + usesOf index ifZero
  | .loop (state := state) (outs := outs) init body rest =>
    named init + usesOf (index + state.length) body + usesOf (index + outs.length) rest
  | .recur _ args => named args
where
  named {vars : List Ty} {values : List Ty} (members : Vars values vars) : Nat :=
    (members.toList (·.position)).count index

/-- Count the reads to come of `views`, which `term` names first in its context. -/
private def countReads
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    {tys : List Ty}
    {c : Context}
    {results : List Ty}
    (views : LowerEnv tys)
    (term : Term c results)
  : LowerM I Unit :=
  for (buffer, index) in (views.toList (·.buffer)).zipIdx do
    addUses buffer (usesOf index term)

/-- Count `views` as read here, and as `term` reads them again under the first names it has. -/
private def rename
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    {tys : List Ty}
    {c : Context}
    {results : List Ty}
    (views : LowerEnv tys)
    (term : Term c results)
  : LowerM I Unit := do
  readAll views
  countReads views term

/--
Lower `term`, inside the loops whose first blocks are `headers`, and return how it ends. A branch
tests its flag at the end of the block being lowered; the arm for a nonzero flag follows, then the
arm for a zero flag. A loop that its body recurs to starts a block with its state, which a jump
back to it assigns; one that never recurs goes on in the block being lowered. Where its body ends
in several blocks, each jumps to the block where `rest` starts, whose parameters are the results.
-/
private def lowerBody
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    {c : Context}
    {tys : List Ty}
  : Term c tys → HList (fun _ => Nat) c.labels → LowerEnv c.values → LowerM I (Exits tys)
  | .exit vars, _, env => pure (.through (vars.map (env.get ·)))
  | .let_ p operands body, headers, env => do
    let operands := operands.map (env.get ·)
    readAll operands
    let view ← lowerPrim p operands
    countReads (.cons view .nil) body
    lowerBody body headers (.cons view env)
  | .branch cond ifNonzero ifZero, headers, env => do
    let flag := (env.get cond).buffer
    -- Where the arm for a zero flag starts is known once the other is lowered.
    let test ← endBlock (.jumpIfZero flag 0)
    let fromNonzero ← leave (← lowerBody ifNonzero headers env)
    retarget test (← get).blocks.size
    let fromZero ← leave (← lowerBody ifZero headers env)
    pure (.jumps (fromNonzero ++ fromZero))
  | .loop (state := state) (outs := outs) init body rest, headers, env => do
    let initial := init.map (env.get ·)
    let (header, start) ← if recursTo 0 body then do
        let header ← enter initial
        pure (header, ← emitParams state)
      else do
        rename initial body
        pure (0, initial)
    match ← lowerBody body (.cons header headers) (start.append env) with
    | .through results =>
      rename results rest
      lowerBody rest headers (results.append env)
    | .jumps blocks =>
      let some results ← join outs blocks | pure (.jumps [])
      lowerBody rest headers (results.append env)
  | .recur label args, headers, env => do
    let _ ← jumpTo (headers.get label) (args.map (env.get ·))
    pure (.jumps [])

--
-- The lowering entry points
--

/-- Lower a closed first-order tensor `Term` into a pruned `Program`. -/
def Program.lowerTerm
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (term : Term ⟨PyTree.tys I, []⟩ (PyTree.tys O))
  : Except String (Program I O) := do
  let build : LowerM I (O fun _ shape => BufferView shape) := do
    let inputs : I (fun _ shape => BufferView shape) ←
      PyTree.generateM fun d shape pos => emitBuffer (.tensor d shape) (some (.input pos))
    let inputEnv : LowerEnv (PyTree.tys I) ← MonadExcept.ofExcept (PyTree.toHList inputs)
    let outputs ← match ← lowerBody term .nil inputEnv with
      | .through results => pure results
      | .jumps blocks => do
        let some results ← join (PyTree.tys O) blocks | throw "lowerTerm: the program never ends"
        pure results
    let _ ← endBlock .done
    MonadExcept.ofExcept (PyTree.ofHList outputs)
  let (outputs, lowered) ← build.run {}
  let program : Program I O :=
    { buffers := lowered.buffers, steps := lowered.steps, blocks := lowered.blocks, outputs }
  -- An input the term never reads still has a step, as does a kernel only a constant replaced.
  pure program.compact

/-- Trace `f` over input pytree `I` into a `Term`, and lower it into a `Program`. -/
def Program.stage
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (f : I Tensor → O Tensor)
  : Except String (Program I O) := do
  let term ← stageFn f
  Program.lowerTerm term

end Glean.Lower

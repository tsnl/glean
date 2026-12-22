import Glean.Lower.IR

namespace Glean.Lower

/-!
Fusion of each block's kernels, as ordered typed fusion (Kennedy and McKinley, "Typed Fusion with
Applications to Parallel and Sequential Code Generation", 1993; `docs/typed-fusion.html` explains
it). Kernels of one type may fuse. The types are ranked, and each gets one greedy pass, which
gives it the fewest kernels that the passes before it leave possible, if none reaches its limit of
buffers or of one reduction.

A kernel computes its steps over one space, each reading another only at the element it is at, as
a local, so it computes no element twice. What a step reads through any other view is a buffer,
which another kernel must write first.
-/

variable {In : DType → Shape → Type}

--
-- Dependences
--

/-- The space `step` writes in. -/
private def Step.space : Step In → Shape
  | .input (shape := shape) .. | .literal (shape := shape) .. => shape
  | .elementwise (shape := shape) .. | .scatter (shape := shape) .. => shape
  | .reduce (inputShape := inputShape) _ _ _ axis .. => inputShape.eraseAxis axis

/-- Whether `later` loads a buffer that `earlier` makes, and so must run after it. -/
private def Step.feeds (earlier later : Step In) : Bool :=
  let loaded := later.loadBuffers
  earlier.made.any loaded.contains

/-- Whether `later`, over the space of `earlier`, which feeds it, can be in one kernel with it. -/
private def Step.extendedBy (earlier later : Step In) : Bool :=
  earlier.made.all later.updatesInPlace

/--
Whether something reads `buffer` besides the kernels left out of `others`: one of those loads it,
or it `escapes` its block.
-/
private def readBeyond
    (escapes : Array Bool)
    (others : Array (Step In))
    (buffer : BufferId)
  : Bool :=
  escapes.getD buffer false || others.any (·.loadBuffers.contains buffer)

--
-- Kernels
--

/-- How many buffers a kernel may bind: WebGPU's default limit for one shader stage. -/
private def maxBindings : Nat := 8

/--
Whether `kernel`, made of some of `kernels`, binds few enough buffers: those it loads, and those
of its own that something else reads.
-/
private def fits (escapes : Array Bool) (kernels : Array (Step In)) (kernel : Step In) : Bool :=
  let others := kernels.filter fun other => !other.made.any kernel.made.contains
  kernel.loadBuffers.size + (kernel.made.filter (readBeyond escapes others)).size ≤ maxBindings

private def ScalarOp.remapLocals
    {shape : Shape}
    (f : LocalId → LocalId)
  : ScalarOp shape → ScalarOp shape
  | .op operator args => .op operator (args.map f)
  | .lt a b => .lt (f a) (f b)
  | .select mask ifNonzero ifZero => .select (f mask) (f ifNonzero) (f ifZero)
  | .convert how dtype value => .convert how dtype (f value)
  | .gather dtype buffer numel index => .gather dtype buffer numel (f index)
  | inst => inst

private def Write.remap (map : Array LocalId) (write : Write) : Write :=
  { write with value := map.getD write.value 0 }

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

/-- `step` with one load of each view that it reads, however many of its operands that is. -/
private def Step.loadOnce : Step In → Step In
  | .elementwise expr writes =>
    let (expr, map) := appendExpr #[] #[] expr
    .elementwise expr (writes.map (·.remap map))
  | step => step

/-- What a kernel computes in `shape`, the space it writes in, and the kernel it is part of. -/
private structure Final (In : DType → Shape → Type) (shape : Shape) where
  expr : Expr shape
  writes : Array Write
  rebuild : Expr shape → Array Write → Step In

/-- What `kernel` computes where it writes, if that is `shape`: its own, or its epilogue's. -/
private def Step.final (shape : Shape) : Step In → Option (Final In shape)
  | .elementwise (shape := over) expr writes =>
    if h : over = shape then some ⟨h ▸ expr, writes, fun expr writes => .elementwise expr writes⟩
    else none
  | .reduce (inputShape := inputShape) body folded operator axis epilogue writes =>
    if h : inputShape.eraseAxis axis = shape then
      some ⟨h ▸ epilogue, writes, fun epilogue => .reduce body folded operator axis (h ▸ epilogue)⟩
    else none
  | _ => none

/-- The kernel of `first` that then computes what `second` does. -/
private def Final.append {shape : Shape} (first second : Final In shape) : Step In :=
  let (into, map) := appendExpr first.expr first.writes second.expr
  first.rebuild into (first.writes ++ second.writes.map (·.remap map))

/--
The kernel that computes `kernel` and `step`, which `kernel` need not wait on. A kernel folds one
reduction at most, before all else, so a reduction cannot read what joins it.
-/
private def Step.join (kernel step : Step In) : Option (Step In) := do
  let first ← kernel.final step.space
  let second ← step.final step.space
  match kernel, step with
  | .reduce .., .reduce .. => none
  | _, .reduce .. => some (second.append first)
  | _, _ => some (first.append second)

--
-- Reductions
--

/--
`reduction`, nothing yet fused into its epilogue, with `step` in its body, if it folds over that
space and reads `step` in place.
-/
private def Step.takenBy (step reduction : Step In) : Option (Step In) :=
  match step, reduction with
  | .elementwise (shape := shape) expr made,
      .reduce (inputShape := inputShape) body folded operator axis epilogue writes =>
    if h : shape = inputShape then
      let (taken, map) := appendExpr (h ▸ expr) made body
      if step.made.all body.loadsInPlace then
        some (.reduce taken (map.getD folded 0) operator axis epilogue writes)
      else none
    else none
  | _, _ => none

/--
`kernels`, each of one step and in the order the term computes them, but for those that a
reduction takes into its body: each that nothing else reads, from the last back, so that what
reads one is already in the body. Such a value needs no buffer.
-/
private def takeOperands (escapes : Array Bool) (kernels : Array (Step In)) : Array (Step In) :=
  kernels.foldr (init := #[]) fun step later =>
    let taken := later.zipIdx.findSome? fun (reduction, index) => do
      guard (step.feeds reduction)
      let others := later.eraseIdxIfInBounds index
      let taken ← step.takenBy reduction
      guard (!step.made.any (readBeyond escapes others) && fits escapes later taken)
      pure (later.set! index taken)
    taken.getD (#[step] ++ later)

--
-- Types
--

/-- A kernel and its type: those of one type are over one space, and may fuse. -/
private structure Typed (In : DType → Shape → Type) where
  type : Nat
  step : Step In

/--
Whether fusing `earlier` and `later` would save a binding: they load one buffer, or `later` reads
what `earlier` makes at the element it is at.
-/
private def Step.sharesWith (earlier later : Step In) : Bool :=
  earlier.space == later.space &&
    (earlier.loadBuffers.any later.loadBuffers.contains ||
      (earlier.feeds later && earlier.extendedBy later))

/--
`kernels` with their types: two have one type if a chain of kernels leads from one to the other,
each sharing a value with the next. A type is named by the index of a kernel of it.
-/
private def typeKernels (kernels : Array (Step In)) : Array (Typed In) :=
  kernels.foldl (init := #[]) fun typed step =>
    let type := typed.size
    let shared := (typed.filter (·.step.sharesWith step)).map (·.type)
    let typed := typed.map fun kernel =>
      if shared.contains kernel.type then { kernel with type } else kernel
    typed.push { type, step }

/-- The types that have kernels to fuse, those over the most elements first. -/
private def rankTypes (kernels : Array (Typed In)) : List Nat :=
  let types := kernels.zipIdx.toList.filter fun (kernel, id) =>
    kernel.type == id && kernels.countP (·.type == id) > 1
  let ranked := types.mergeSort fun (a, _) (b, _) => a.step.space.numel ≥ b.step.space.numel
  ranked.map (·.2)

--
-- The greedy pass
--

/--
The least group that `kernel` can be in, or run before if it is not of `type`, given the level of
each kernel `placed` so far: the group that one of `type` is in, or that another runs before. It is
no less than the level of anything that feeds `kernel`, and more than that of a kernel of `type`
that it cannot fuse with.

So levels never fall along a path, and rise along one that leaves a group: no path comes back to
the group it left, whichever group from the least on `kernel` joins.
-/
private def leastLevel (type : Nat) (placed : Array (Typed In × Nat)) (kernel : Typed In) : Nat :=
  placed.foldl (init := 0) fun least (earlier, level) =>
    let leaves := earlier.type == type &&
      !(kernel.type == type && earlier.step.extendedBy kernel.step)
    if !earlier.step.feeds kernel.step then least
    else max least (if leaves then level + 1 else level)

/--
`kernels`, in an order they can run in, with those of `type` fused: each joins the first group that
it can and that has room for it, or else starts one. The result is in such an order too.
-/
private def fuseType
    (escapes : Array Bool)
    (kernels : Array (Typed In))
    (type : Nat)
  : Array (Typed In) :=
  let (placed, groups) := kernels.foldl (init := ((#[] : Array (Typed In × Nat)), #[]))
    fun (placed, groups) kernel =>
      let least := leastLevel type placed kernel
      if kernel.type != type then (placed.push (kernel, least), groups) else
      let joined := (List.range' least (groups.size - least)).findSome? fun level => do
        let group ← (← groups[level]?).join kernel.step
        if fits escapes (kernels.map (·.step)) group then some (level, group) else none
      match joined with
      | some (level, group) => (placed.push (kernel, level), groups.set! level group)
      | none => (placed.push (kernel, groups.size), groups.push kernel.step)
  (Array.range (groups.size + 1)).flatMap fun level =>
    let before := placed.filter fun (kernel, at_) => kernel.type != type && at_ == level
    before.map (·.1) ++ groups[level]?.toArray.map fun step => { type, step }

--
-- The pass
--

/--
`kernels`, in an order they can run in, by how long a chain of kernels waits on each: the longest
first, and then as the term completed them. A kernel has a longer chain than any that it feeds, so
they can run in this order too.
-/
private def longestChainFirst (kernels : Array (Step In)) : Array (Step In) :=
  let chained := kernels.foldr (init := []) fun kernel later =>
    let chain := later.foldl (init := 0) fun chain (other, length) =>
      if kernel.feeds other then max chain (length + 1) else chain
    (kernel, chain) :: later
  -- Buffers are numbered as the term computes them.
  let completed (kernel : Step In) := kernel.made.foldl max 0
  let ordered := chained.mergeSort fun (a, chainA) (b, chainB) =>
    chainA > chainB || (chainA == chainB && completed a ≤ completed b)
  (ordered.map (·.1)).toArray

/-- `step` with `f` of the buffers it writes, if it is a kernel. -/
private def Step.mapWrites (f : Array Write → Array Write)
  : Step In → Step In
  | .elementwise expr writes => .elementwise expr (f writes)
  | .reduce body folded operator axis epilogue writes =>
    .reduce body folded operator axis epilogue (f writes)
  | step => step

/--
The steps of a block with its kernels fused: first each reduction with the operands that only it
reads, then those of each type. A kernel writes only the buffers that something else reads.
-/
private def fuseBlock (escapes : Array Bool) (steps : Array (Step In)) : Array (Step In) :=
  let (kernels, sources) := steps.partition fun step =>
    step matches .elementwise .. || step matches .reduce .. || step matches .scatter ..
  let kernels := kernels.map (·.loadOnce)
  let kernels := takeOperands escapes kernels
  let typed := typeKernels kernels
  let fused := (rankTypes typed).foldl (fuseType escapes) typed
  let kernels := fused.map (·.step)
  let written := kernels.map fun kernel =>
    kernel.mapWrites (·.filter fun write => readBeyond escapes kernels write.buffer)
  sources ++ longestChainFirst written

/-- Which buffers something outside their block reads: a step of another block, or an exit. -/
private def Program.escapes
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
  : Array Bool :=
  (List.range program.blocks.size).foldl (init := program.readByExits) fun escapes block =>
    let steps := program.blockSteps block
    let made := steps.flatMap (·.made)
    (steps.flatMap (·.loadBuffers)).foldl (init := escapes) fun escapes buffer =>
      if made.contains buffer then escapes else escapes.setIfInBounds buffer true

/-- `program`, in which something reads every buffer made, with the kernels of each block fused. -/
def Program.fuse
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
  : Program I O :=
  let escapes := program.escapes
  let (steps, blocks) := program.blocks.zipIdx.foldl (init := (#[], #[]))
    fun (steps, blocks) (block, index) =>
      let steps := steps ++ fuseBlock escapes (program.blockSteps index)
      (steps, blocks.push { block with stop := steps.size })
  { program with steps, blocks }

end Glean.Lower

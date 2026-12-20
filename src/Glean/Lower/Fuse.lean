import Glean.Lower.IR

namespace Glean.Lower

private instance {In : DType → Shape → Type} : Inhabited (Step In) :=
  ⟨.elementwise (shape := #[]) #[] #[]⟩

--
-- Kernels
--

/-- The kernel step that writes each buffer, for a buffer one writes. -/
private def writers {In : DType → Shape → Type} (numBuffers : Nat) (steps : Array (Step In))
  : Array (Option Nat) :=
  steps.zipIdx.foldl (init := Array.replicate numBuffers none) fun writers (step, index) =>
    match step with
    | .elementwise .. | .reduce .. => step.made.foldl (·.setIfInBounds · (some index)) writers
    | _ => writers

/-- The steps that load each buffer. -/
private def readers {In : DType → Shape → Type} (numBuffers : Nat) (steps : Array (Step In))
  : Array (Array Nat) :=
  steps.zipIdx.foldl (init := Array.replicate numBuffers #[]) fun readers (step, index) =>
    step.loadBuffers.foldl (init := readers) fun readers buffer =>
      readers.modify buffer (·.push index)

/--
The kernel each step is in, named by one of its steps. A kernel computes its steps over one space,
each reading another only at the element it is at, so it computes no element twice; only a
reduction's body runs over the space before it is reduced.
-/
private structure Kernels where
  kernelOf : Array Nat
  /-- A kernel that a step outside it has read, which can take no more steps. -/
  closed : Array Bool
  hasReduce : Array Bool
  /-- The steps that a reduction takes into its body. -/
  inBody : Array Bool

private def Kernels.members (kernels : Kernels) (kernel : Nat) : List Nat :=
  (List.range kernels.kernelOf.size).filter (kernels.kernelOf[·]! == kernel)

/--
The kernels whose buffers step `index` loads, in its block, each with whether `inPlace` holds of
all those buffers.
-/
private def readKernels
    {In : DType → Shape → Type}
    (kernels : Kernels)
    (writers : Array (Option Nat))
    (blockOf : Array Nat)
    (index : Nat)
    (step : Step In)
    (inPlace : BufferId → Bool)
  : List (Nat × Bool) :=
  step.loadBuffers.toList.foldl (init := []) fun read buffer =>
    match writers.getD buffer none with
    | some writer =>
      if blockOf[writer]! != blockOf[index]! then read else
      let kernel := kernels.kernelOf[writer]!
      match read.lookup kernel with
      | some whole => (kernel, whole && inPlace buffer) :: read.filter (·.1 != kernel)
      | none => (kernel, inPlace buffer) :: read
    | none => read

/--
Whether reduction `index` can take `kernel` into its body: a kernel without a reduction, whose
buffers nothing else reads.
-/
private def absorbable
    {In : DType → Shape → Type}
    (kernels : Kernels)
    (steps : Array (Step In))
    (readers : Array (Array Nat))
    (readByExits : Array Bool)
    (index kernel : Nat)
  : Bool :=
  !kernels.hasReduce[kernel]! && (kernels.members kernel).all fun member =>
    steps[member]!.made.all fun buffer =>
      !readByExits.getD buffer false &&
        (readers.getD buffer #[]).all fun reader =>
          reader == index || kernels.kernelOf[reader]! == kernel

/--
The open kernels that step `index` can join: for an element-wise step, those it reads only at the
element it is at, with one reduction at most; for a reduction, those it can take into its body.
-/
private def joinable
    {In : DType → Shape → Type}
    (steps : Array (Step In))
    (writers : Array (Option Nat))
    (readers : Array (Array Nat))
    (readByExits : Array Bool)
    (blockOf : Array Nat)
    (kernels : Kernels)
    (index : Nat)
  : List Nat :=
  let step := steps[index]!
  let whole (inPlace : BufferId → Bool) :=
    (readKernels kernels writers blockOf index step inPlace).filterMap fun (kernel, whole) =>
      if whole && !kernels.closed[kernel]! then some kernel else none
  match step with
  | .elementwise expr _ =>
    let candidates := whole expr.loadsInPlace
    let reductions := candidates.filter (kernels.hasReduce[·]!)
    candidates.filter (!kernels.hasReduce[·]!) ++ reductions.take 1
  | .reduce body _ _ _ epilogue _ =>
    (whole fun buffer => body.loadsInPlace buffer && !epilogue.loadBuffers.contains buffer).filter
      (absorbable kernels steps readers readByExits index)
  | _ => []

/-- Put step `index` in a kernel with those it can join, and close the others it reads. -/
private def Kernels.add
    {In : DType → Shape → Type}
    (steps : Array (Step In))
    (writers : Array (Option Nat))
    (readers : Array (Array Nat))
    (readByExits : Array Bool)
    (blockOf : Array Nat)
    (kernels : Kernels)
    (index : Nat)
  : Kernels :=
  let joined := joinable steps writers readers readByExits blockOf kernels index
  let reduce := steps[index]! matches .reduce ..
  let read := readKernels kernels writers blockOf index steps[index]! fun _ => true
  let kernels :=
    { kernels with
      kernelOf := kernels.kernelOf.map fun kernel =>
        if joined.contains kernel then index else kernel
      closed := read.foldl (init := kernels.closed) fun closed (kernel, _) =>
        if joined.contains kernel then closed else closed.set! kernel true
      hasReduce := kernels.hasReduce.set! index (reduce || joined.any (kernels.hasReduce[·]!)) }
  if reduce then
    { kernels with
      inBody := (kernels.members index).foldl (init := kernels.inBody) fun inBody member =>
        if member == index then inBody else inBody.set! member true }
  else kernels

--
-- Fused steps
--

/-- The one element of each literal that has one, which a kernel inlines as a constant. -/
private def scalars {In : DType → Shape → Type} (numBuffers : Nat) (steps : Array (Step In))
  : Array (Option ((d : DType) × d.Host)) :=
  steps.foldl (init := Array.replicate numBuffers none) fun scalars step =>
    match step with
    | .literal (d := d) (shape := shape) value buffer =>
      if h : shape = #[] then
        let scalar : Data d #[] := h ▸ value
        scalars.setIfInBounds buffer (some ⟨d, scalar[0]⟩)
      else scalars
    | _ => scalars

/-- The instructions of a kernel being fused in one space, and the local each buffer it makes is. -/
private structure Fusing (shape : Shape) where
  expr : Expr shape := #[]
  localOf : List (BufferId × LocalId) := []

/-- `fusing` with `inst`, whose operands are the locals `map` gives, and the local it is. -/
private def Fusing.add
    {shape : Shape}
    (scalars : Array (Option ((d : DType) × d.Host)))
    (fusing : Fusing shape)
    (map : Array LocalId)
    (inst : ScalarOp shape)
  : Fusing shape × LocalId :=
  let push (inst : ScalarOp shape) :=
    ({ fusing with expr := fusing.expr.push inst }, fusing.expr.size)
  match inst with
  | .load _ view =>
    let made := if view.contiguous then fusing.localOf.lookup view.buffer else none
    match made, scalars.getD view.buffer none with
    | some made, _ => (fusing, made)
    | none, some ⟨_, value⟩ => push (.const value)
    | none, none =>
      let same : ScalarOp shape → Bool
        | .load _ loaded => loaded.buffer == view.buffer && AxisMap.beq loaded.axes view.axes
        | _ => false
      match fusing.expr.findIdx? same with
      | some loaded => (fusing, loaded)
      | none => push inst
  | inst => push (inst.remapLocals (map.getD · 0))

/-- `fusing` with `expr`, whose `writes` it makes, and the local each local of `expr` is. -/
private def Fusing.append
    {shape : Shape}
    (scalars : Array (Option ((d : DType) × d.Host)))
    (fusing : Fusing shape)
    (expr : Expr shape)
    (writes : Array Write)
  : Fusing shape × Array LocalId :=
  let (fusing, map) := expr.foldl (init := (fusing, #[])) fun (fusing, map) inst =>
    let (fusing, made) := fusing.add scalars map inst
    (fusing, map.push made)
  let localOf := writes.foldl (init := fusing.localOf) fun localOf write =>
    (write.buffer, map.getD write.value 0) :: localOf
  ({ fusing with localOf }, map)

/-- `fusing` with the element-wise step `step`, if it is over `shape`. -/
private def Fusing.addStep
    {In : DType → Shape → Type}
    {shape : Shape}
    (scalars : Array (Option ((d : DType) × d.Host)))
    (fusing : Fusing shape)
  : Step In → Fusing shape
  | .elementwise (shape := over) expr writes =>
    if h : over = shape then (fusing.append scalars (h ▸ expr) writes).1 else fusing
  | _ => fusing

/-- The writes of the buffers `kept` says that `fusing` makes. -/
private def Fusing.writes {shape : Shape} (fusing : Fusing shape) (kept : BufferId → Bool)
  : Array Write :=
  (fusing.localOf.reverse.filter (kept ·.1)).toArray.map fun (buffer, value) => { buffer, value }

/-- The step that computes `members` in order, a kernel's, writing the buffers `kept` says. -/
private def fuseKernel
    {In : DType → Shape → Type}
    (steps : Array (Step In))
    (scalars : Array (Option ((d : DType) × d.Host)))
    (inBody : Array Bool)
    (kept : BufferId → Bool)
    (members : List Nat)
  : Step In :=
  let reduction := members.find? (steps[·]! matches .reduce ..)
  match (reduction.map (steps[·]!) : Option (Step In)) with
  | some (.reduce (inputShape := inputShape) body folded operator axis epilogue writes) =>
    let (fusedBody, bodyMap) :=
      ((members.filter (inBody[·]!)).foldl (init := ({} : Fusing inputShape)) fun fusing member =>
        fusing.addStep scalars steps[member]!).append scalars body #[]
    let fused := (members.filter (!inBody[·]!)).foldl
      (init := ({} : Fusing (inputShape.eraseAxis axis))) fun fusing member =>
        if some member == reduction then (fusing.append scalars epilogue writes).1
        else fusing.addStep scalars steps[member]!
    .reduce fusedBody.expr (bodyMap.getD folded 0) operator axis fused.expr (fused.writes kept)
  | _ =>
    match steps[members.head!]! with
    | .elementwise (shape := shape) .. =>
      let fused := members.foldl (init := ({} : Fusing shape)) fun fusing member =>
        fusing.addStep scalars steps[member]!
      .elementwise fused.expr (fused.writes kept)
    | step => step

/--
Fuse steps into kernels, each of which writes the buffers that something outside it reads. A
kernel is a step and the steps it reads at the element it is at, which it computes as locals, so
that no element is computed twice: what a step reads through a view that broadcasts or permutes
stays a buffer. A reduction takes into its body the steps over its input that nothing else reads,
and the steps that read its result go into its epilogue. Kernels stay within a block, so a loop
does not redo each iteration what ran once before it.
-/
def Program.fuse
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
  : Program I O :=
  let steps := program.steps
  let numBuffers := program.buffers.size
  let writers := writers numBuffers steps
  let readers := readers numBuffers steps
  let readByExits := program.readByExits
  let blockOf := blockOfStep program.blocks steps.size
  let start : Kernels :=
    { kernelOf := Array.ofFn (n := steps.size) (·.val)
      closed := Array.replicate steps.size false
      hasReduce := Array.replicate steps.size false
      inBody := Array.replicate steps.size false }
  let kernels := (List.range steps.size).foldl
    (Kernels.add steps writers readers readByExits blockOf) start
  let scalars := scalars numBuffers steps
  let kept (kernel : Nat) (buffer : BufferId) :=
    readByExits.getD buffer false || (readers.getD buffer #[]).any (kernels.kernelOf[·]! != kernel)
  -- A kernel runs where its last step was.
  let last := kernels.kernelOf.zipIdx.foldl (init := Array.replicate steps.size 0)
    fun last (kernel, index) => last.set! kernel index
  let (fused, before) := (List.range steps.size).foldl (init := (#[], #[]))
    fun (fused, before) index =>
      let before := before.push fused.size
      let kernel := kernels.kernelOf[index]!
      if last[kernel]! != index then (fused, before) else
      let members := kernels.members kernel
      (fused.push (fuseKernel steps scalars kernels.inBody (kept kernel) members), before)
  let before := before.push fused.size
  let blocks := program.blocks.map fun block => { block with stop := before[block.stop]! }
  { program with steps := fused, blocks }.compact

end Glean.Lower

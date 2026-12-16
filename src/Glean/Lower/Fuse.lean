import Glean.Lower.Program

namespace Glean.Lower

open Glean.Tensor

--
-- Use analysis
--

private def consumerCounts
    {In : Shape → Type}
    {DType : Type}
    (steps : Array (Step In DType))
  : Array Nat :=
  steps.foldl (init := Array.replicate steps.size 0) fun counts step =>
    step.op.loadBuffers.foldl (init := counts) fun counts b =>
      if h : b < counts.size then counts.set b (counts[b] + 1) else counts

private def outputFlags
    {O : (Shape → Type) → Type}
    [PyTree O]
    (numSteps : Nat)
    (outputs : O View)
  : Array Bool :=
  (PyTree.toList (fun _ v => v.buffer) outputs).foldl
    (init := Array.replicate numSteps false) fun flags b => flags.set! b true

--
-- Expression inlining
--

private structure InlinedView (shape : Shape) where
  buffer : BufferId
  raw : Shape
  axes : AxisMap raw shape
  localId : LocalId

private def lookupInlined
    {shape : Shape}
    (cache : Array (InlinedView shape))
    (view : View shape)
  : Option LocalId :=
  (cache.find? fun entry =>
    entry.buffer == view.buffer && AxisMap.beq entry.axes view.axes).map (·.localId)

private def appendExpr
    {DType : Type}
    {shape : Shape}
    (out : Expr DType shape)
    (expr : Expr DType shape)
  : Expr DType shape × LocalId :=
  let base := out.size
  let out := expr.foldl (init := out) fun out inst =>
    out.push (inst.remapLocals (· + base))
  (out, out.size - 1)

private def inlineExpr
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (steps : Array (Option (Step In DType)))
    (counts : Array Nat)
    (isOutput : Array Bool)
    (absorbReduce : Option (BufferId × Expr DType shape))
    (expr : Expr DType shape)
  : Expr DType shape × Array (Option (Step In DType)) := Id.run do
  let mut out : Expr DType shape := #[]
  let mut localMap : Array LocalId := #[]
  let mut cache : Array (InlinedView shape) := #[]
  let mut consumed : Array BufferId := #[]
  for inst in expr do
    match inst with
    | .load view =>
      if let some lid := lookupInlined cache view then
        localMap := localMap.push lid
      else if let some (rId, rEpi) := absorbReduce then
        if view.buffer == rId then
          let (out', lid) := appendExpr out rEpi
          out := out'
          cache := cache.push ⟨view.buffer, view.raw, view.axes, lid⟩
          localMap := localMap.push lid
          if !consumed.contains rId then consumed := consumed.push rId
        else
          let (out', lid, didConsume) := inlineLoad steps counts isOutput out view
          out := out'
          cache := cache.push ⟨view.buffer, view.raw, view.axes, lid⟩
          localMap := localMap.push lid
          if didConsume && !consumed.contains view.buffer then
            consumed := consumed.push view.buffer
      else
        let (out', lid, didConsume) := inlineLoad steps counts isOutput out view
        out := out'
        cache := cache.push ⟨view.buffer, view.raw, view.axes, lid⟩
        localMap := localMap.push lid
        if didConsume && !consumed.contains view.buffer then
          consumed := consumed.push view.buffer
    | other =>
      let lid := out.size
      out := out.push (other.remapLocals fun i => localMap[i]!)
      localMap := localMap.push lid
  let steps := consumed.foldl (init := steps) fun steps b => steps.set! b none
  (out, steps)
where
  inlineLoad
      (steps : Array (Option (Step In DType)))
      (counts : Array Nat)
      (isOutput : Array Bool)
      (out : Expr DType shape)
      (view : View shape)
    : Expr DType shape × LocalId × Bool :=
    match steps[view.buffer]? with
    | some (some ⟨prodShape, _, _, _, .literal value⟩) =>
      if h : prodShape = #[] then
        let scalar : Value DType #[] := h ▸ value
        (out.push (.const scalar[0]), out.size, false)
      else
        (out.push (.load view), out.size, false)
    | some (some ⟨prodShape, _, _, _, .elementwise prodExpr⟩) =>
      if !isOutput[view.buffer]! && counts[view.buffer]! == 1 then
        if h : prodShape = view.raw then
          let axes : AxisMap prodShape shape := h ▸ view.axes
          let reindexed := prodExpr.map (·.reindex axes)
          let (out', lid) := appendExpr out reindexed
          (out', lid, true)
        else
          (out.push (.load view), out.size, false)
      else
        (out.push (.load view), out.size, false)
    | _ =>
      (out.push (.load view), out.size, false)

--
-- Reduce epilogue candidate lookup
--

private def allLoadsContiguous
    {DType : Type}
    {shape : Shape}
    (expr : Expr DType shape)
    (target : BufferId)
  : Bool :=
  expr.all fun
    | .load view => view.buffer != target || view.contiguous
    | _ => true

private def isReduceOp
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
  : LowerOp In DType shape → Bool
  | .reduce .. => true
  | _ => false

private def findAbsorbableReduce
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (steps : Array (Option (Step In DType)))
    (counts : Array Nat)
    (isOutput : Array Bool)
    (expr : Expr DType shape)
  : Option BufferId :=
  expr.loadBuffers.find? fun b =>
    if isOutput[b]! || counts[b]! != 1 || !allLoadsContiguous expr b then
      false
    else
      match steps[b]? with
      | some (some step) => isReduceOp step.op && step.shape == shape
      | _ => false

--
-- Step-level fusion and compaction
--

private def tryAbsorbReduce
    {In : Shape → Type}
    {DType : Type}
    {shape rShape : Shape}
    (steps : Array (Option (Step In DType)))
    (counts : Array Nat)
    (isOutput : Array Bool)
    (rId : BufferId)
    (expr : Expr DType shape)
  : LowerOp In DType rShape → Option (Step In DType × Array (Option (Step In DType)))
  | .reduce (inputShape := inputShape) body op axis inputStrides axisDim innerStride epi =>
    if h : inputShape.eraseAxis axis = shape then
      let (fusedEpi, steps) :=
        inlineExpr steps counts isOutput (some (rId, h ▸ epi)) expr
      let newStep :=
        mkStep (.reduce body op axis inputStrides axisDim innerStride (h.symm ▸ fusedEpi))
      some (newStep, steps)
    else
      none
  | _ => none

private def fuseStepOp
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (steps : Array (Option (Step In DType)))
    (counts : Array Nat)
    (isOutput : Array Bool)
  : LowerOp In DType shape → Step In DType × Array (Option (Step In DType))
  | .elementwise expr =>
    let absorbed? := do
      let rId ← findAbsorbableReduce steps counts isOutput expr
      let rStep ← (steps[rId]?).join
      tryAbsorbReduce steps counts isOutput rId expr rStep.op
    match absorbed? with
    | some result => result
    | none =>
      let (fusedExpr, steps) := inlineExpr steps counts isOutput none expr
      (mkStep (.elementwise fusedExpr), steps)
  | .reduce body op axis inputStrides axisDim innerStride epi =>
    let (fusedBody, steps) := inlineExpr steps counts isOutput none body
    let (fusedEpi, steps) := inlineExpr steps counts isOutput none epi
    (mkStep (.reduce fusedBody op axis inputStrides axisDim innerStride fusedEpi), steps)
  | op => (mkStep op, steps)

private def fuseStep
    {In : Shape → Type}
    {DType : Type}
    (steps : Array (Option (Step In DType)))
    (counts : Array Nat)
    (isOutput : Array Bool)
    (step : Step In DType)
  : Step In DType × Array (Option (Step In DType)) :=
  fuseStepOp steps counts isOutput step.op

private def compactProgram
    {DType : Type}
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (steps : Array (Option (Step (PyTree.Pos I) DType)))
    (outputs : O View)
  : Program DType I O :=
  let mark (marked : Array Bool) (b : BufferId) := marked.set! b true
  let roots := PyTree.toList (fun _ v => v.buffer) outputs
  let demand := steps.zipIdx.foldr
    (init := roots.foldl mark (Array.replicate steps.size false))
    fun (step?, id) marked =>
      if !marked[id]! then marked
      else match step? with
        | some step => step.op.loadBuffers.foldl mark marked
        | none => marked
  let init : Array (Step (PyTree.Pos I) DType) × Array BufferId := (#[], #[])
  let (compacted, remap) := steps.zipIdx.foldl (init := init) fun (acc, remap) (step?, id) =>
    if demand[id]! then
      match step? with
      | some step =>
        let remappedOp := step.op.remapBuffers fun b => remap[b]!
        let newStep : Step (PyTree.Pos I) DType := { step with op := remappedOp }
        (acc.push newStep, remap.push acc.size)
      | none => (acc, remap.push 0)
    else
      (acc, remap.push 0)
  let newOutputs := PyTree.map (fun _ v => v.remapBuffer fun b => remap[b]!) outputs
  { steps := compacted, outputs := newOutputs }

/--
Fuse elementwise chains, elementwise producers into reductions, reduction epilogues, and scalar
literals into combined kernels, then prune and compact dead buffers.
-/
def Program.fuse
    {DType : Type}
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program DType I O)
  : Program DType I O :=
  let counts := consumerCounts program.steps
  let isOutput := outputFlags program.steps.size program.outputs
  let fused := program.steps.foldl (init := #[]) fun acc step =>
    let (newStep, acc) := fuseStep acc counts isOutput step
    acc.push (some newStep)
  compactProgram fused program.outputs

end Glean.Lower

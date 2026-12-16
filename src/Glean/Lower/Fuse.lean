import Glean.Lower.Program

namespace Glean.Lower

open Glean.Tensor

--
-- Use analysis
--

private def addExprUses (counts : Array Nat) (ids : Array BufferId) : Array Nat :=
  ids.foldl (init := counts) fun counts b =>
    if h : b < counts.size then counts.set b (counts[b] + 1) else counts

private def addOpUses
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (counts : Array Nat)
  : LowerOp In DType shape → Array Nat
  | .input _ => counts
  | .literal _ => counts
  | .elementwise expr => addExprUses counts expr.loadBuffers
  | .reduce body _ _ _ _ _ epilogue =>
    addExprUses (addExprUses counts body.loadBuffers) epilogue.loadBuffers

def consumerCounts
    {In : Shape → Type}
    {DType : Type}
    (steps : Array (Step In DType))
  : Array Nat :=
  steps.foldl (init := Array.replicate steps.size 0) fun counts step =>
    addOpUses counts step.op

def outputFlags
    {O : (Shape → Type) → Type}
    [PyTree O]
    (numSteps : Nat)
    (outputs : O View)
  : Array Bool :=
  (PyTree.toList (fun _ v => v.buffer) outputs).foldl
    (init := Array.replicate numSteps false) fun flags b => flags.set! b true

--
-- Expression inlining (pure functional fold)
--

structure InlinedView (shape : Shape) where
  buffer : BufferId
  raw : Shape
  axes : AxisMap raw shape
  localId : LocalId

def lookupInlined
    {shape : Shape}
    (cache : Array (InlinedView shape))
    (view : View shape)
  : Option LocalId :=
  (cache.find? fun entry =>
    entry.buffer == view.buffer && AxisMap.beq entry.axes view.axes).map (·.localId)

def appendExpr
    {DType : Type}
    {shape : Shape}
    (out : Expr DType shape)
    (expr : Expr DType shape)
  : Expr DType shape × LocalId :=
  let base := out.size
  let out := expr.foldl (init := out) fun out inst =>
    out.push (inst.remapLocals (· + base))
  (out, out.size - 1)

def inlineLoad
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (steps : Array (Step In DType))
    (counts : Array Nat)
    (isOutput : Array Bool)
    (absorbReduce : Option (BufferId × Expr DType shape))
    (out : Expr DType shape)
    (view : View shape)
  : Expr DType shape × LocalId :=
  match absorbReduce with
  | some (rId, rEpi) =>
    if view.buffer == rId then appendExpr out rEpi
    else inlineNonReduce
  | none => inlineNonReduce
where
  inlineNonReduce : Expr DType shape × LocalId :=
    match steps[view.buffer]? with
    | some ⟨prodShape, _, _, _, .literal value⟩ =>
      if h : prodShape = #[] then
        let scalar : Value DType #[] := h ▸ value
        (out.push (.const scalar[0]), out.size)
      else
        (out.push (.load view), out.size)
    | some ⟨prodShape, _, _, _, .elementwise prodExpr⟩ =>
      if !isOutput[view.buffer]! && counts[view.buffer]! == 1 then
        if h : prodShape = view.raw then
          let axes : AxisMap prodShape shape := h ▸ view.axes
          appendExpr out (prodExpr.map (·.reindex axes))
        else
          (out.push (.load view), out.size)
      else
        (out.push (.load view), out.size)
    | _ =>
      (out.push (.load view), out.size)

structure InlineState (DType : Type) (shape : Shape) where
  out : Expr DType shape
  localMap : Array LocalId
  cache : Array (InlinedView shape)

def inlineInst
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (steps : Array (Step In DType))
    (counts : Array Nat)
    (isOutput : Array Bool)
    (absorbReduce : Option (BufferId × Expr DType shape))
    (allowCache : Bool)
    (st : InlineState DType shape)
    (inst : ScalarOp DType shape)
  : InlineState DType shape :=
  match inst with
  | .load view =>
    let cached? := if allowCache then lookupInlined st.cache view else none
    match cached? with
    | some lid => { st with localMap := st.localMap.push lid }
    | none =>
      let (out', lid) := inlineLoad steps counts isOutput absorbReduce st.out view
      { out := out'
        localMap := st.localMap.push lid
        cache := st.cache.push ⟨view.buffer, view.raw, view.axes, lid⟩ }
  | other =>
    let lid := st.out.size
    { st with
        out := st.out.push (other.remapLocals fun i => st.localMap[i]!)
        localMap := st.localMap.push lid }

def inlineExpr
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (steps : Array (Step In DType))
    (counts : Array Nat)
    (isOutput : Array Bool)
    (absorbReduce : Option (BufferId × Expr DType shape))
    (expr : Expr DType shape)
  : Expr DType shape :=
  let init : InlineState DType shape := ⟨#[], #[], #[]⟩
  let st := expr.zipIdx.foldl (init := init) fun st (inst, idx) =>
    inlineInst steps counts isOutput absorbReduce (idx + 1 < expr.size) st inst
  st.out

--
-- Reduce epilogue candidate lookup
--

def allLoadsContiguous
    {DType : Type}
    {shape : Shape}
    (expr : Expr DType shape)
    (target : BufferId)
  : Bool :=
  expr.all fun
    | .load view => view.buffer != target || view.contiguous
    | _ => true

def isReduceOp
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
  : LowerOp In DType shape → Bool
  | .reduce .. => true
  | _ => false

def findAbsorbableReduce
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (steps : Array (Step In DType))
    (counts : Array Nat)
    (isOutput : Array Bool)
    (expr : Expr DType shape)
  : Option BufferId :=
  expr.loadBuffers.find? fun b =>
    if isOutput[b]! || counts[b]! != 1 || !allLoadsContiguous expr b then
      false
    else
      match steps[b]? with
      | some step => isReduceOp step.op && step.shape == shape
      | none => false

--
-- Step-level fusion and compaction
--

def tryAbsorbReduce
    {In : Shape → Type}
    {DType : Type}
    {shape rShape : Shape}
    (steps : Array (Step In DType))
    (counts : Array Nat)
    (isOutput : Array Bool)
    (rId : BufferId)
    (expr : Expr DType shape)
  : LowerOp In DType rShape → Option (Step In DType)
  | .reduce (inputShape := inputShape) body op axis inputStrides axisDim innerStride epi =>
    if h : inputShape.eraseAxis axis = shape then
      let fusedEpi := inlineExpr steps counts isOutput (some (rId, h ▸ epi)) expr
      some (mkStep (.reduce body op axis inputStrides axisDim innerStride (h.symm ▸ fusedEpi)))
    else
      none
  | _ => none

def fuseStepOp
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (steps : Array (Step In DType))
    (counts : Array Nat)
    (isOutput : Array Bool)
  : LowerOp In DType shape → Step In DType
  | .elementwise expr =>
    let absorbed? := do
      let rId ← findAbsorbableReduce steps counts isOutput expr
      let rStep ← steps[rId]?
      tryAbsorbReduce steps counts isOutput rId expr rStep.op
    match absorbed? with
    | some fused => fused
    | none => mkStep (.elementwise (inlineExpr steps counts isOutput none expr))
  | .reduce body op axis inputStrides axisDim innerStride epi =>
    let fusedBody := inlineExpr steps counts isOutput none body
    let fusedEpi := inlineExpr steps counts isOutput none epi
    mkStep (.reduce fusedBody op axis inputStrides axisDim innerStride fusedEpi)
  | op => mkStep op

def fuseSteps
    {In : Shape → Type}
    {DType : Type}
    (steps : Array (Step In DType))
    (counts : Array Nat)
    (isOutput : Array Bool)
  : Array (Step In DType) :=
  steps.foldl (init := #[]) fun acc step =>
    acc.push (fuseStepOp acc counts isOutput step.op)

def demandSteps
    {In : Shape → Type}
    {DType : Type}
    (steps : Array (Step In DType))
    (roots : List BufferId)
  : Array Bool :=
  let mark (marked : Array Bool) (b : BufferId) := marked.set! b true
  steps.zipIdx.foldr (init := roots.foldl mark (Array.replicate steps.size false))
    fun (step, id) marked =>
      if marked[id]! then step.op.loadBuffers.foldl mark marked else marked

def compactProgram
    {DType : Type}
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (steps : Array (Step (PyTree.Pos I) DType))
    (outputs : O View)
  : Program DType I O :=
  let roots := PyTree.toList (fun _ v => v.buffer) outputs
  let demand := demandSteps steps roots
  let init : Array (Step (PyTree.Pos I) DType) × Array BufferId := (#[], #[])
  let (compacted, remap) := steps.zipIdx.foldl (init := init) fun (acc, remap) (step, id) =>
    if demand[id]! then
      let remappedOp := step.op.remapBuffers fun b => remap[b]!
      let newStep : Step (PyTree.Pos I) DType := { step with op := remappedOp }
      (acc.push newStep, remap.push acc.size)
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
  compactProgram (fuseSteps program.steps counts isOutput) program.outputs

end Glean.Lower

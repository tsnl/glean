import Glean.Lower.IR

namespace Glean.Lower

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
  | .param => counts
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
    (fusable : BufferId → Bool)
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
      if fusable view.buffer then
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
    (fusable : BufferId → Bool)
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
      let (out', lid) := inlineLoad steps fusable absorbReduce st.out view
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
    (fusable : BufferId → Bool)
    (absorbReduce : Option (BufferId × Expr DType shape))
    (expr : Expr DType shape)
  : Expr DType shape :=
  let init : InlineState DType shape := ⟨#[], #[], #[]⟩
  let st := expr.zipIdx.foldl (init := init) fun st (inst, idx) =>
    inlineInst steps fusable absorbReduce (idx + 1 < expr.size) st inst
  st.out

--
-- Reduce epilogue candidate lookup
--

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
    (fusable : BufferId → Bool)
    (expr : Expr DType shape)
  : Option BufferId :=
  expr.loadBuffers.find? fun b =>
    if !fusable b || !expr.loadsInPlace b then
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
    (fusable : BufferId → Bool)
    (rId : BufferId)
    (expr : Expr DType shape)
  : LowerOp In DType rShape → Option (Step In DType)
  | .reduce (inputShape := inputShape) body op axis inputStrides axisDim innerStride epi =>
    if h : inputShape.eraseAxis axis = shape then
      let fusedEpi := inlineExpr steps fusable (some (rId, h ▸ epi)) expr
      some (mkStep (.reduce body op axis inputStrides axisDim innerStride (h.symm ▸ fusedEpi)))
    else
      none
  | _ => none

def fuseStepOp
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (steps : Array (Step In DType))
    (fusable : BufferId → Bool)
  : LowerOp In DType shape → Step In DType
  | .elementwise expr =>
    let absorbed? := do
      let rId ← findAbsorbableReduce steps fusable expr
      let rStep ← steps[rId]?
      tryAbsorbReduce steps fusable rId expr rStep.op
    match absorbed? with
    | some fused => fused
    | none => mkStep (.elementwise (inlineExpr steps fusable none expr))
  | .reduce body op axis inputStrides axisDim innerStride epi =>
    let fusedBody := inlineExpr steps fusable none body
    let fusedEpi := inlineExpr steps fusable none epi
    mkStep (.reduce fusedBody op axis inputStrides axisDim innerStride fusedEpi)
  | op => mkStep op

def fuseSteps
    {In : Shape → Type}
    {DType : Type}
    (steps : Array (Step In DType))
    (fusable : (consumer : BufferId) → BufferId → Bool)
  : Array (Step In DType) :=
  steps.foldl (init := #[]) fun acc step =>
    acc.push (fuseStepOp acc (fusable acc.size) step.op)

/--
Fuse elementwise chains, elementwise producers into reductions, reduction epilogues, and scalar
literals into combined kernels, then prune and compact dead buffers.

A step takes in the one that makes a buffer only if nothing else reads that buffer and both are in
one block, so that a loop does not redo each iteration what ran once before it.
-/
def Program.fuse
    {DType : Type}
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program DType I O)
  : Program DType I O :=
  let counts := consumerCounts program.steps
  let pinned := program.readByExits
  let blockOf := blockOfStep program.blocks program.steps.size
  let fusable (consumer b : BufferId) :=
    !pinned[b]! && counts[b]! == 1 && blockOf[b]! == blockOf[consumer]!
  let fused := { program with steps := fuseSteps program.steps fusable }
  fused.compact

end Glean.Lower

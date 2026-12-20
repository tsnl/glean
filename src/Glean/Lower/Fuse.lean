import Glean.Lower.IR

namespace Glean.Lower

--
-- Use analysis
--

private def addExprUses (counts : Array Nat) (ids : Array BufferId) : Array Nat :=
  ids.foldl (init := counts) fun counts b =>
    if h : b < counts.size then counts.set b (counts[b] + 1) else counts

private def addOpUses
    {In : DType → Shape → Type}
    {d : DType}
    {shape : Shape}
    (counts : Array Nat)
  : LowerOp In d shape → Array Nat
  | .input _ => counts
  | .literal _ => counts
  | .param => counts
  | .elementwise expr => addExprUses counts expr.loadBuffers
  | .reduce body _ _ _ _ _ epilogue =>
    addExprUses (addExprUses counts body.loadBuffers) epilogue.loadBuffers

def consumerCounts
    {In : DType → Shape → Type}
    (steps : Array (Step In))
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
    {shape : Shape}
    (out : Expr shape)
    (expr : Expr shape)
  : Expr shape × LocalId :=
  let base := out.size
  let out := expr.foldl (init := out) fun out inst =>
    out.push (inst.remapLocals (· + base))
  (out, out.size - 1)

def inlineLoad
    {In : DType → Shape → Type}
    {shape : Shape}
    (steps : Array (Step In))
    (fusable : BufferId → Bool)
    (absorbReduce : Option (BufferId × Expr shape))
    (out : Expr shape)
    (dtype : DType)
    (view : View shape)
  : Expr shape × LocalId :=
  match absorbReduce with
  | some (rId, rEpi) =>
    if view.buffer == rId then appendExpr out rEpi
    else inlineNonReduce
  | none => inlineNonReduce
where
  inlineNonReduce : Expr shape × LocalId :=
    match steps[view.buffer]? with
    | some ⟨dtype, prodShape, _, _, _, .literal value⟩ =>
      if h : prodShape = #[] then
        let scalar : Data dtype #[] := h ▸ value
        (out.push (.const scalar[0]), out.size)
      else
        (out.push (.load dtype view), out.size)
    | some ⟨_, prodShape, _, _, _, .elementwise prodExpr⟩ =>
      if fusable view.buffer then
        if h : prodShape = view.raw then
          let axes : AxisMap prodShape shape := h ▸ view.axes
          appendExpr out (prodExpr.map (·.reindex axes))
        else
          (out.push (.load dtype view), out.size)
      else
        (out.push (.load dtype view), out.size)
    | _ =>
      (out.push (.load dtype view), out.size)

structure InlineState (shape : Shape) where
  out : Expr shape
  localMap : Array LocalId
  cache : Array (InlinedView shape)

def inlineInst
    {In : DType → Shape → Type}
    {shape : Shape}
    (steps : Array (Step In))
    (fusable : BufferId → Bool)
    (absorbReduce : Option (BufferId × Expr shape))
    (allowCache : Bool)
    (st : InlineState shape)
    (inst : ScalarOp shape)
  : InlineState shape :=
  match inst with
  | .load dtype view =>
    let cached? := if allowCache then lookupInlined st.cache view else none
    match cached? with
    | some lid => { st with localMap := st.localMap.push lid }
    | none =>
      let (out', lid) := inlineLoad steps fusable absorbReduce st.out dtype view
      { out := out'
        localMap := st.localMap.push lid
        cache := st.cache.push ⟨view.buffer, view.raw, view.axes, lid⟩ }
  | other =>
    let lid := st.out.size
    { st with
        out := st.out.push (other.remapLocals fun i => st.localMap[i]!)
        localMap := st.localMap.push lid }

def inlineExpr
    {In : DType → Shape → Type}
    {shape : Shape}
    (steps : Array (Step In))
    (fusable : BufferId → Bool)
    (absorbReduce : Option (BufferId × Expr shape))
    (expr : Expr shape)
  : Expr shape :=
  let init : InlineState shape := ⟨#[], #[], #[]⟩
  let st := expr.zipIdx.foldl (init := init) fun st (inst, idx) =>
    inlineInst steps fusable absorbReduce (idx + 1 < expr.size) st inst
  st.out

--
-- Reduce epilogue candidate lookup
--

def isReduceOp
    {In : DType → Shape → Type}
    {d : DType}
    {shape : Shape}
  : LowerOp In d shape → Bool
  | .reduce .. => true
  | _ => false

def findAbsorbableReduce
    {In : DType → Shape → Type}
    {shape : Shape}
    (steps : Array (Step In))
    (fusable : BufferId → Bool)
    (expr : Expr shape)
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
    {In : DType → Shape → Type}
    {reduced : DType}
    {shape rShape : Shape}
    (d : DType)
    (steps : Array (Step In))
    (fusable : BufferId → Bool)
    (rId : BufferId)
    (expr : Expr shape)
  : LowerOp In reduced rShape → Option (Step In)
  | .reduce (inputShape := inputShape) body op axis inputStrides axisDim innerStride epi =>
    if h : inputShape.eraseAxis axis = shape then
      let fusedEpi := inlineExpr steps fusable (some (rId, h ▸ epi)) expr
      some (mkStep (d := d)
        (.reduce body op axis inputStrides axisDim innerStride (h.symm ▸ fusedEpi)))
    else
      none
  | _ => none

def fuseStepOp
    {In : DType → Shape → Type}
    {d : DType}
    {shape : Shape}
    (steps : Array (Step In))
    (fusable : BufferId → Bool)
  : LowerOp In d shape → Step In
  | .elementwise expr =>
    let absorbed? := do
      let rId ← findAbsorbableReduce steps fusable expr
      let rStep ← steps[rId]?
      tryAbsorbReduce d steps fusable rId expr rStep.op
    match absorbed? with
    | some fused => fused
    | none => mkStep (d := d) (.elementwise (inlineExpr steps fusable none expr))
  | .reduce body op axis inputStrides axisDim innerStride epi =>
    let fusedBody := inlineExpr steps fusable none body
    let fusedEpi := inlineExpr steps fusable none epi
    mkStep (d := d) (.reduce fusedBody op axis inputStrides axisDim innerStride fusedEpi)
  | op => mkStep op

def fuseSteps
    {In : DType → Shape → Type}
    (steps : Array (Step In))
    (fusable : (consumer : BufferId) → BufferId → Bool)
  : Array (Step In) :=
  steps.foldl (init := #[]) fun acc step =>
    acc.push (fuseStepOp acc (fusable acc.size) step.op)

/-- One round of fusion: each step takes in what only it reads, then dead buffers go. -/
private def Program.fuseOnce
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
  : Program I O :=
  let counts := consumerCounts program.steps
  let pinned := program.readByExits
  let blockOf := blockOfStep program.blocks program.steps.size
  let fusable (consumer b : BufferId) :=
    !pinned[b]! && counts[b]! == 1 && blockOf[b]! == blockOf[consumer]!
  let fused := { program with steps := fuseSteps program.steps fusable }
  fused.compact

/--
Fuse elementwise chains, elementwise producers into reductions, reduction epilogues, and scalar
literals into combined kernels, then prune and compact dead buffers.

A step takes in the one that makes a buffer only if nothing else reads that buffer and both are in
one block, so that a loop does not redo each iteration what ran once before it. Rounds repeat
until one removes no step: once a step is taken in, what it read may have no other reader.
-/
def Program.fuse
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
  : Program I O :=
  go program.steps.size program
where
  go (fuel : Nat) (program : Program I O) : Program I O :=
    let fused := program.fuseOnce
    match fuel with
    | 0 => fused
    | fuel + 1 => if fused.steps.size < program.steps.size then go fuel fused else fused

end Glean.Lower

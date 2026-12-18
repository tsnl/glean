import Glean.Std.NN
import Glean.Lower.Fuse
import Glean.Lower.Interp
import Glean.Lower.Vulkan

open Glean Glean.Std Glean.Lower Glean.Lower.Vulkan

--
-- Helpers
--

private structure Leaf (shape : Shape) (F : Shape → Type) where
  leaf : F shape
deriving PyTree

private structure Pair (s t : Shape) (F : Shape → Type) where
  first : F s
  second : F t
deriving PyTree

private structure Args (P C : (Shape → Type) → Type) (F : Shape → Type) where
  params : P F
  consts : C F
deriving PyTree

private structure Solution (P : (Shape → Type) → Type) (F : Shape → Type) where
  loss : F #[]
  grads : P F
deriving PyTree

private def evalCpu
    {d : DType}
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (f : {σ : Type} → I (Tensor σ d) → Stage σ (O (Tensor σ d)))
    (inputs : I (Value d.Host))
  : Option (O fun _ => Array d.Host) :=
  let result : Except String (O fun _ => Array d.Host) := do
    let program ← Program.stage f
    let out ← Interp.run program inputs
    pure (PyTree.map (fun _ v => v.toArray) out)
  result.toOption

--
-- Operations
--

private def reluBias
    {σ : Type}
    (inputs : Pair #[2, 2] #[2] (Tensor σ Int32))
  : Stage σ (Tensor σ Int32 #[2, 2]) := do
  let b : Tensor σ Int32 #[2, 2] ← inputs.second.broadcast #[2]
  (← inputs.first + b).relu

private def reluBiasInputs : Pair #[2, 2] #[2] (Value Int32) :=
  ⟨⟨#[1, -3, 2, 0], rfl⟩, ⟨#[-1, 2], rfl⟩⟩

private def reluBiasLeaf
    {σ : Type}
    (inputs : Pair #[2, 2] #[2] (Tensor σ Int32))
  : Stage σ (Leaf #[2, 2] (Tensor σ Int32)) := do
  pure ⟨← reluBias inputs⟩

private def reluBiasTransposedLeaf
    {σ : Type}
    (inputs : Pair #[2, 2] #[2] (Tensor σ Int32))
  : Stage σ (Leaf (Shape.swapAxes #[2, 2] 0 1) (Tensor σ Int32)) := do
  pure ⟨← (← reluBias inputs).swapAxes 0 1⟩

#guard (evalCpu reluBiasLeaf reluBiasInputs).map (·.leaf) == some #[0, 0, 1, 2]
#guard (evalCpu reluBiasTransposedLeaf reluBiasInputs).map (·.leaf) == some #[0, 1, 0, 2]

/-- Reducing `max` over an empty axis fails, unless lowering prunes it as undemanded. -/
private def failingMax {σ : Type} : Stage σ (Tensor σ Int32 (Shape.eraseAxis #[0] 0)) := do
  let empty : Tensor σ Int32 #[0] ← literal ⟨#[], rfl⟩
  empty.reduce .max 0

private def unusedFailingMax
    {σ : Type}
    (inputs : Pair #[2, 2] #[2] (Tensor σ Int32))
  : Stage σ (Leaf #[2, 2] (Tensor σ Int32)) := do
  let _ ← failingMax
  pure ⟨← reluBias inputs⟩

#guard (evalCpu (O := Leaf _) (fun _ => do pure ⟨← failingMax⟩) reluBiasInputs).isNone
#guard (evalCpu unusedFailingMax reluBiasInputs).map (·.leaf) == some #[0, 0, 1, 2]

/-- Statements the result does not depend on are pruned before lowering, whatever their dtype. -/
private def unusedMixedDType
    {σ : Type}
    (inputs : Pair #[2, 2] #[2] (Tensor σ Int32))
  : Stage σ (Leaf #[2, 2] (Tensor σ Int32)) := do
  let _ ← Scalar.lit (7 : UInt32)
  pure ⟨← reluBias inputs⟩

#guard (evalCpu unusedMixedDType reluBiasInputs).map (·.leaf) == some #[0, 0, 1, 2]

private def Glean.Term.lets {Γ tys : List Ty} : Term Γ tys → Nat
  | .results _ => 0
  | .let_ _ _ body => body.lets + 1

/-- A saturated `Prim` stages one statement per operation. -/
private def countAddStmts : Option Nat :=
  let doubled := stageTerm (inputs := [.tensor .i32 #[2]]) fun
    | .cons (x : Tensor _ Int32 #[2]) .nil => do pure (.cons (← x + x) .nil)
  doubled.toOption.map (·.lets)

#guard countAddStmts == some 1

private def matmulLeaf
    {σ : Type}
    {d : DType}
    {m k n : Nat}
    (inputs : Pair #[m, k] #[k, n] (Tensor σ d))
  : Stage σ (Leaf #[m, n] (Tensor σ d)) := do
  pure ⟨← matmul inputs.first inputs.second⟩

private def bmatmulLeaf
    {σ : Type}
    (inputs : Pair (#[2] ++ #[1, 2]) (#[2] ++ #[2, 1]) (Tensor σ Int32))
  : Stage σ (Leaf (#[2] ++ #[1, 1]) (Tensor σ Int32)) := do
  pure ⟨← bmatmul inputs.first inputs.second⟩

private def matmulIntInputs : Pair #[2, 2] #[2, 2] (Value Int32) :=
  ⟨⟨#[1, 2, 3, 4], rfl⟩, ⟨#[5, 6, 7, 8], rfl⟩⟩

private def matmulF32Inputs : Pair #[1, 2] #[2, 2] (Value Float32) :=
  ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩

private def matmulF16Inputs : Pair #[2, 3] #[3, 2] (Value Float16) :=
  ⟨⟨#[1.5, -2.0, 0.25, 0.1, 3.0, -0.5], rfl⟩,
   ⟨#[2.0, 0.5, -1.0, 3.0, 4.0, -0.25], rfl⟩⟩

private def matmulBF16Inputs : Pair #[2, 3] #[3, 2] (Value BFloat16) :=
  ⟨⟨#[1.5, -2.0, 0.25, 0.1, 3.0, -0.5], rfl⟩,
   ⟨#[2.0, 0.5, -1.0, 3.0, 4.0, -0.25], rfl⟩⟩

private def bmatmulIntInputs : Pair (#[2] ++ #[1, 2]) (#[2] ++ #[2, 1]) (Value Int32) :=
  ⟨⟨#[1, 2, 5, 6], rfl⟩, ⟨#[3, 4, 7, 8], rfl⟩⟩

#guard (evalCpu (d := Int32) matmulLeaf matmulIntInputs).map (·.leaf) == some #[19, 22, 43, 50]
#guard (evalCpu (d := Float32) matmulLeaf matmulF32Inputs).map (·.leaf) == some #[4.0, 6.0]
#guard (evalCpu (d := Float16) matmulLeaf matmulF16Inputs).map (·.leaf) ==
  some #[6.0, -5.3125, -4.80078125, 9.171875]
#guard (evalCpu (d := BFloat16) matmulLeaf matmulBF16Inputs).map (·.leaf) ==
  some #[6.0, -5.3125, -4.8125, 9.1875]
#guard (evalCpu bmatmulLeaf bmatmulIntInputs).map (·.leaf) == some #[11, 83]

private def elemSuite
    {σ : Type}
    {d : DType}
    (inputs : Pair #[4] #[4] (Tensor σ d))
  : Stage σ (Leaf #[4] (Tensor σ d)) := do
  let a := inputs.first
  let b := inputs.second
  let sum ← a + b
  let diff ← a - b
  let prod ← sum * diff
  let quot : Tensor σ d #[4] ← prod / (← (← b.unary .abs) + (← fill (d := d) #[4] Datatype.one))
  let scaled ← (← quot.relu) + (← (← a.neg).unary .sign)
  pure ⟨scaled⟩

private def elemF16Inputs : Pair #[4] #[4] (Value Float16) :=
  ⟨⟨#[0.1, -1.5, 3.25, 0.0], rfl⟩, ⟨#[0.2, 0.3, -2.5, 1.0], rfl⟩⟩

private def elemBF16Inputs : Pair #[4] #[4] (Value BFloat16) :=
  ⟨⟨#[0.1, -1.5, 3.25, 0.0], rfl⟩, ⟨#[0.2, 0.3, -2.5, 1.0], rfl⟩⟩

private def elemBF16TieInputs : Pair #[4] #[4] (Value BFloat16) :=
  ⟨⟨#[1.0, 1.0078125, 3.0, -0.333], rfl⟩,
   ⟨#[BFloat16.ofBits 0x3C00, BFloat16.ofBits 0x3C00, 7.0, 0.667], rfl⟩⟩

private def matmulBiasReluLeaf
    {σ : Type}
    {d : DType}
    (inputs : Args (Pair #[2, 3] #[3, 2]) (Leaf #[2]) (Tensor σ d))
  : Stage σ (Leaf #[2, 2] (Tensor σ d)) := do
  let bias : Tensor σ d #[2, 2] ← inputs.consts.leaf.broadcast #[2]
  pure ⟨← (← (← matmul inputs.params.first inputs.params.second) + bias).relu⟩

private def matmulBiasReluF16Inputs :
    Args (Pair #[2, 3] #[3, 2]) (Leaf #[2]) (Value Float16) :=
  { params := matmulF16Inputs, consts := ⟨⟨#[-1.0, 6.0], rfl⟩⟩ }

private def matmulBiasReluBF16Inputs :
    Args (Pair #[2, 3] #[3, 2]) (Leaf #[2]) (Value BFloat16) :=
  { params := matmulBF16Inputs, consts := ⟨⟨#[-1.0, 6.0], rfl⟩⟩ }

private def matmulTransposedLeaf
    {σ : Type}
    {d : DType}
    (inputs : Pair #[2, 3] #[3, 2] (Tensor σ d))
  : Stage σ (Leaf (Shape.swapAxes #[2, 2] 0 1) (Tensor σ d)) := do
  pure ⟨← (← matmul inputs.first inputs.second).swapAxes 0 1⟩

--
-- Gradients
--

private def solve
    {σ : Type}
    {d : DType}
    {P C : (Shape → Type) → Type}
    [PyTree P]
    [PyTree C]
    (f : {σ : Type} → P (Tensor σ d) → C (Tensor σ d) → Stage σ (Scalar σ d))
    (args : Args P C (Tensor σ d))
  : Stage σ (Solution P (Tensor σ d)) := do
  let (loss, grads) ← valueAndGrad f args.params args.consts
  pure { loss, grads }

private structure Mlp (F : Shape → Type) where
  x : F #[2, 2]
  wEnc : F #[2, 2]
  bEnc : F #[2]
  wProj : F #[2, 2]
  wOut : F #[2, 1]
  bOut : F #[1]
deriving PyTree

private def mlpLoss
    {σ : Type}
    (m : Mlp (Tensor σ Int32))
    (y : Leaf #[2, 1] (Tensor σ Int32))
  : Stage σ (Scalar σ Int32) := do
  let bEnc : Tensor σ Int32 #[2, 2] ← m.bEnc.broadcast #[2]
  let enc ← (← (← matmul m.x m.wEnc) + bEnc).relu
  let proj ← matmul enc m.wProj
  let bOut : Tensor σ Int32 #[2, 1] ← m.bOut.broadcast #[2]
  let diff ← (← (← matmul proj m.wOut) + bOut) - y.leaf
  (← diff * diff).sum

private def mlpInputs : Args Mlp (Leaf #[2, 1]) (Value Int32) := {
  params := {
    x := ⟨#[1, 1, 0, -1], rfl⟩
    wEnc := ⟨#[1, -1, 2, 1], rfl⟩
    bEnc := ⟨#[0, -2], rfl⟩
    wProj := ⟨#[1, 1, 0, 2], rfl⟩
    wOut := ⟨#[3, -1], rfl⟩
    bOut := ⟨#[1], rfl⟩ }
  consts := ⟨⟨#[4, 0], rfl⟩⟩ }

private def mlp : Option (Solution Mlp fun _ => Array Int32) :=
  evalCpu (solve mlpLoss) mlpInputs

#guard mlp.map (·.loss) == some #[10]
#guard mlp.map (·.grads.x) == some #[12, 24, 0, 0]
#guard mlp.map (·.grads.wEnc) == some #[12, 0, 12, 0]
#guard mlp.map (·.grads.bEnc) == some #[12, 0]
#guard mlp.map (·.grads.wProj) == some #[54, -18, 0, 0]
#guard mlp.map (·.grads.wOut) == some #[18, 18]
#guard mlp.map (·.grads.bOut) == some #[8]

private def sharedLoss
    {σ : Type}
    (params : Pair #[2] #[2] (Tensor σ Int32))
    (c : Leaf #[2] (Tensor σ Int32))
  : Stage σ (Scalar σ Int32) := do
  let x := params.first
  (← (← x * x) + (← x * c.leaf)).sum

private def sharedInputs : Args (Pair #[2] #[2]) (Leaf #[2]) (Value Int32) :=
  { params := ⟨⟨#[3, -2], rfl⟩, ⟨#[5, 5], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def shared : Option (Solution (Pair #[2] #[2]) fun _ => Array Int32) :=
  evalCpu (solve sharedLoss) sharedInputs

#guard shared.map (·.grads.first) == some #[7, -3]
#guard shared.map (·.grads.second) == some #[0, 0]

private def matmulLoss
    {σ : Type}
    {d : DType}
    (params : Pair #[1, 2] #[2, 2] (Tensor σ d))
    (c : Leaf #[1, 2] (Tensor σ d))
  : Stage σ (Scalar σ d) := do
  (← (← matmul params.first params.second) * c.leaf).sum

private def matmulLossInputs : Args (Pair #[1, 2] #[2, 2]) (Leaf #[1, 2]) (Value Float32) :=
  { params := ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def matmulLossF16Inputs : Args (Pair #[1, 2] #[2, 2]) (Leaf #[1, 2]) (Value Float16) :=
  { params := ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def matmulLossBF16Inputs : Args (Pair #[1, 2] #[2, 2]) (Leaf #[1, 2]) (Value BFloat16) :=
  { params := ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def matmulGrads : Option (Solution (Pair #[1, 2] #[2, 2]) fun _ => Array Float32) :=
  evalCpu (solve (d := Float32) matmulLoss) matmulLossInputs

#guard matmulGrads.map (·.grads.first) == some #[2.0, 3.5]
#guard matmulGrads.map (·.grads.second) == some #[1.5, 1.5, 2.0, 2.0]
#guard (evalCpu (solve (d := Float16) matmulLoss) matmulLossF16Inputs).map (·.grads.first) ==
  some #[2.0, 3.5]
#guard (evalCpu (solve (d := BFloat16) matmulLoss) matmulLossBF16Inputs).map (·.grads.first) ==
  some #[2.0, 3.5]

private def emptyLoss
    {σ : Type}
    (x : Leaf #[3, 0] (Tensor σ Int32))
    (_ : Leaf #[] (Tensor σ Int32))
  : Stage σ (Scalar σ Int32) :=
  x.leaf.sum

private def emptyInputs : Args (Leaf #[3, 0]) (Leaf #[]) (Value Int32) :=
  { params := ⟨⟨#[], rfl⟩⟩, consts := ⟨⟨#[0], rfl⟩⟩ }

#guard (evalCpu (solve emptyLoss) emptyInputs).map
  (fun s => (s.loss, s.grads.leaf)) == some (#[0], #[])

/-- `grad` rejects a view that reads one buffer axis twice, such as a diagonal. -/
private def diagonalGrad :
    Except String (Term [.tensor .i32 #[2, 2]] [.tensor .i32 #[], .tensor .i32 #[2, 2]]) := do
  let loss ← stageTerm (inputs := [.tensor .i32 #[2, 2]]) (outputs := [.tensor .i32 #[]]) fun
    | .cons (x : Tensor _ Int32 #[2, 2]) .nil => do
      let diagonal : Tensor _ Int32 #[2] ← x.view ⟨⟨#[0, 0], rfl⟩⟩
      pure (.cons (← diagonal.sum) .nil)
  grad loss

#guard diagonalGrad.isOk == false

--
-- Optimizers
--

private structure Quadratic (F : Shape → Type) where
  weight : F #[2]
deriving PyTree

private def quadraticLoss
    {σ : Type}
    {d : DType}
    (params target : Quadratic (Tensor σ d))
  : Stage σ (Scalar σ d) :=
  sumSquaredError params.weight target.weight

private def quadraticInputs
    {α : Type}
    [OfScientific α]
    [Neg α]
    {State : (Shape → Type) → Type}
    (state : State (Value α))
  : StepInputs Quadratic Quadratic State (Value α) :=
  { params := ⟨⟨#[3.0, -1.0], rfl⟩⟩, state, batch := ⟨⟨#[1.0, 1.0], rfl⟩⟩ }

private def sgdStep
    {σ : Type}
    {d : DType}
    (rate : d.Host)
    (inputs : StepInputs Quadratic Quadratic NoState (Tensor σ d))
  : Stage σ (StepOutputs Quadratic NoState (Tensor σ d)) :=
  (sgd rate).step quadraticLoss inputs

private def momentumStep
    {σ : Type}
    {d : DType}
    (rate decay : d.Host)
    (inputs : StepInputs Quadratic Quadratic (MomentumState Quadratic) (Tensor σ d))
  : Stage σ (StepOutputs Quadratic (MomentumState Quadratic) (Tensor σ d)) :=
  (momentum rate decay).step quadraticLoss inputs

/-- One definition of a training step, staged and run at the dtype `d`. -/
private def trainsAt
    (d : DType)
    [OfScientific d.Host]
    [Neg d.Host]
    [BEq d.Host]
  : Bool :=
  let sgdWeight := (evalCpu (sgdStep (d := d) 0.25) (quadraticInputs {})).map (·.params.weight)
  let momentumWeight :=
    (evalCpu (momentumStep (d := d) 0.25 0.5)
      (quadraticInputs { velocity := ⟨⟨#[2.0, 0.0], rfl⟩⟩ })).map (·.params.weight)
  sgdWeight == some #[2.0, 0.0] && momentumWeight == some #[1.75, 0.0]

#guard trainsAt Float32
#guard trainsAt Float16
#guard trainsAt BFloat16

--
-- Vulkan differential tests against `Interp`
--

private def checkGpuMatchesCpu
    {d : DType}
    [GpuScalar d.Host]
    [BEq d.Host]
    [ToString d.Host]
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (ctx : Context)
    (label : String)
    (f : {σ : Type} → I (Tensor σ d) → Stage σ (O (Tensor σ d)))
    (batches : List (I (Value d.Host)))
  : IO Unit := do
  let program ← IO.ofExcept (Program.stage f)
  let fused := program.fuse
  let execUnfused ← Vulkan.compile ctx program
  let execFused ← Vulkan.compile ctx fused
  for (inputs, idx) in batches.zipIdx do
    let cpuOut ← IO.ofExcept (Interp.run program inputs)
    let cpuFusedOut ← IO.ofExcept (Interp.run fused inputs)
    let gpuUnfusedOut ← execUnfused.run inputs
    let gpuFusedOut ← execFused.run inputs
    let cpuLeaves := PyTree.toList (fun _ v => v.toArray) cpuOut
    let cpuFusedLeaves := PyTree.toList (fun _ v => v.toArray) cpuFusedOut
    let gpuUnfusedLeaves := PyTree.toList (fun _ v => v.toArray) gpuUnfusedOut
    let gpuFusedLeaves := PyTree.toList (fun _ v => v.toArray) gpuFusedOut
    unless cpuLeaves == cpuFusedLeaves do
      throw (.userError
        s!"{label} (dispatch {idx}): fused CPU {cpuFusedLeaves} != unfused CPU {cpuLeaves}")
    unless cpuLeaves == gpuUnfusedLeaves do
      throw (.userError
        s!"{label} (dispatch {idx}): unfused GPU {gpuUnfusedLeaves} != CPU {cpuLeaves}")
    unless cpuLeaves == gpuFusedLeaves do
      throw (.userError
        s!"{label} (dispatch {idx}): fused GPU {gpuFusedLeaves} != CPU {cpuLeaves}")

private def checkFusionCounts : IO Unit := do
  -- matmul + bias + relu: 3 inputs + 1 fused GEMM-bias-relu step = 4 steps total.
  let prog ← IO.ofExcept (Program.stage (d := Int32) (O := Leaf #[2, 2])
    fun (args : Args Mlp (Leaf #[2, 1]) (Tensor _ Int32)) => do
      let bEnc : Tensor _ Int32 #[2, 2] ← args.params.bEnc.broadcast #[2]
      pure ⟨← (← (← matmul args.params.x args.params.wEnc) + bEnc).relu⟩)
  let fused := prog.fuse
  unless fused.steps.size == 4 && fused.steps.size < prog.steps.size do
    throw (.userError
      s!"expected matmul+bias+relu to fuse from {prog.steps.size} to 4, got {fused.steps.size}")
  -- Full MLP forward + backward should shrink substantially after fusion.
  let mlpProg ← IO.ofExcept (Program.stage (solve mlpLoss))
  let mlpFused := mlpProg.fuse
  unless mlpFused.steps.size < mlpProg.steps.size do
    throw (.userError
      s!"expected mlpGrad to fuse fewer steps: {mlpFused.steps.size} >= {mlpProg.steps.size}")
  IO.println (s!"Fusion: matmul+bias+relu {prog.steps.size} -> {fused.steps.size} steps, " ++
    s!"mlpGrad {mlpProg.steps.size} -> {mlpFused.steps.size} steps")

private def isContractionOp
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
  : LowerOp In DType shape → Bool
  | .reduce body op axis _ _ _ _ => (matchContraction body op axis).isSome
  | _ => false

private def countContractions
    {DType : Type}
    {I O : (Shape → Type) → Type}
    [PyTree I]
    (program : Program DType I O)
  : Nat :=
  program.steps.foldl (init := 0) fun acc step =>
    if isContractionOp step.op then acc + 1 else acc

private def checkContractionRecognition : IO Unit := do
  -- matmul + bias + relu fuses into 1 contraction with fused epilogue.
  let mbrProg ← IO.ofExcept (Program.stage (d := Int32) (O := Leaf #[2, 2])
    fun (args : Args Mlp (Leaf #[2, 1]) (Tensor _ Int32)) => do
      let bEnc : Tensor _ Int32 #[2, 2] ← args.params.bEnc.broadcast #[2]
      pure ⟨← (← (← matmul args.params.x args.params.wEnc) + bEnc).relu⟩)
  let mbrFused := mbrProg.fuse
  let mbrCount := countContractions mbrFused
  unless mbrCount == 1 do
    throw (.userError s!"expected 1 contraction in matmul+bias+relu, got {mbrCount}")
  -- 3-layer MLP forward + backward has 3 forward + 6 backward = 9 contractions.
  let mlpProg ← IO.ofExcept (Program.stage (solve mlpLoss))
  let mlpFused := mlpProg.fuse
  let mlpCount := countContractions mlpFused
  unless mlpCount == 9 do
    throw (.userError s!"expected 9 contractions in mlpGrad (3 fwd + 6 bwd), got {mlpCount}")
  -- Non-contraction reduction (sumSquaredError) must not match as a contraction.
  let sseProg ← IO.ofExcept (Program.stage (d := Float32) (O := Leaf #[])
    fun (p : Pair #[4] #[4] (Tensor _ Float32)) => do
      pure ⟨← sumSquaredError p.first p.second⟩)
  let sseCount := countContractions sseProg.fuse
  unless sseCount == 0 do
    throw (.userError s!"expected 0 contractions in sumSquaredError, got {sseCount}")
  IO.println (s!"Contractions recognized: matmul+bias+relu = {mbrCount}, " ++
    s!"mlpGrad = {mlpCount}, sumSquaredError = {sseCount}")

private def detInt32 (shape : Shape) (seed : Nat) : Value Int32 shape :=
  Vector.ofFn fun i =>
    let x : Int := Int.ofNat ((i.val * 37 + seed * 13 + 7) % 19) - 9
    Int32.ofInt x

private def detFloat32 (shape : Shape) (seed : Nat) : Value Float32 shape :=
  Vector.ofFn fun i =>
    let x : Int := Int.ofNat ((i.val * 37 + seed * 13 + 7) % 19) - 9
    x.toFloat.toFloat32 * (0.125 : Float32)

private def checkGpuFloat32Close
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (ctx : Context)
    (label : String)
    (tol : Float)
    (f : {σ : Type} → I (Tensor σ Float32) → Stage σ (O (Tensor σ Float32)))
    (inputs : I (Value Float32))
  : IO Unit := do
  let program ← IO.ofExcept (Program.stage f)
  let fused := program.fuse
  let execFused ← Vulkan.compile ctx fused
  let cpuOut ← IO.ofExcept (Interp.run fused inputs)
  let gpuOut ← execFused.run inputs
  let cpuLeaves := PyTree.toList (fun _ v => v.toArray) cpuOut
  let gpuLeaves := PyTree.toList (fun _ v => v.toArray) gpuOut
  for (cpuArr, gpuArr) in cpuLeaves.zip gpuLeaves do
    if cpuArr.size != gpuArr.size then
      throw (.userError s!"{label}: size mismatch {gpuArr.size} != {cpuArr.size}")
    for i in [0:cpuArr.size] do
      let diff := Float.abs (cpuArr[i]!.toFloat - gpuArr[i]!.toFloat)
      if diff > tol then
        throw (.userError
          s!"{label}[{i}]: GPU {gpuArr[i]!} != CPU {cpuArr[i]!} (diff {diff} > {tol})")

private def matmulBiasReluShape
    {σ : Type}
    {d : DType}
    {m k n : Nat}
    (inputs : Args (Pair #[m, k] #[k, n]) (Leaf #[n]) (Tensor σ d))
  : Stage σ (Leaf #[m, n] (Tensor σ d)) := do
  let bias : Tensor σ d #[m, n] ← inputs.consts.leaf.broadcast #[m]
  pure ⟨← (← (← matmul inputs.params.first inputs.params.second) + bias).relu⟩

private theorem swapAxes2D (a b : Nat) : Shape.swapAxes #[a, b] 0 1 = #[b, a] := by
  apply Array.ext
  · simp [Shape.swapAxes, Shape.permute]
  · intro i hi₁ hi₂
    simp only [Shape.swapAxes, Shape.permute, Perm.swap, Array.getElem_ofFn]
    have hlt : i < 2 := by simpa using hi₂
    match i, hlt with
    | 0, _ => rfl
    | 1, _ => rfl

private def transposedMatmuls
    {σ : Type}
    {d : DType}
    {m k n : Nat}
    (inputs : Pair #[k, m] #[n, k] (Tensor σ d))
  : Stage σ (Leaf #[m, n] (Tensor σ d)) := do
  -- Exercises col-major A^T @ B^T tile loads on both operands.
  let aT : Tensor σ d #[m, k] := swapAxes2D k m ▸ (← inputs.first.swapAxes 0 1)
  let bT : Tensor σ d #[k, n] := swapAxes2D n k ▸ (← inputs.second.swapAxes 0 1)
  pure ⟨← matmul aT bT⟩

private def bmatmul4D
    {σ : Type}
    {d : DType}
    {b0 b1 m k n : Nat}
    (inputs : Pair (#[b0, b1] ++ #[m, k]) (#[b0, b1] ++ #[k, n]) (Tensor σ d))
  : Stage σ (Leaf (#[b0, b1] ++ #[m, n]) (Tensor σ d)) := do
  pure ⟨← bmatmul (batch := #[b0, b1]) inputs.first inputs.second⟩

private def broadcastBatchMatmul
    {σ : Type}
    {d : DType}
    {b m k n : Nat}
    (inputs : Pair (#[b] ++ #[m, k]) #[k, n] (Tensor σ d))
  : Stage σ (Leaf (#[b] ++ #[m, n]) (Tensor σ d)) := do
  let wBcast : Tensor σ d (#[b] ++ #[k, n]) ← inputs.second.broadcast #[b]
  pure ⟨← bmatmul (batch := #[b]) inputs.first wBcast⟩

private def aliasedMatmul
    {σ : Type}
    {d : DType}
    {n : Nat}
    (x : Leaf #[n, n] (Tensor σ d))
  : Stage σ (Leaf #[n, n] (Tensor σ d)) := do
  pure ⟨← matmul x.leaf x.leaf⟩

private def mediumMatmulLoss
    {σ : Type}
    (params : Pair #[19, 23] #[23, 17] (Tensor σ Int32))
    (c : Leaf #[19, 17] (Tensor σ Int32))
  : Stage σ (Scalar σ Int32) := do
  (← (← matmul params.first params.second) * c.leaf).sum

private def middleAxisReduce
    {σ : Type}
    (x : Leaf #[5, 11, 7] (Tensor σ Int32))
  : Stage σ (Leaf (Shape.eraseAxis #[7, 11, 5] 1) (Tensor σ Int32)) := do
  let swapped : Tensor σ Int32 #[7, 11, 5] :=
    (by decide : Shape.swapAxes #[5, 11, 7] 0 2 = #[7, 11, 5]) ▸ (← x.leaf.swapAxes 0 2)
  pure ⟨← swapped.reduce .add 1⟩

private def checkMappedBufferRoundTrip (ctx : Context) : IO Unit := do
  let raw := ByteArray.mk #[1, 2, 3, 4, 5, 6, 7, 8]
  let buf ← ctx.allocBuffer raw.size.toUSize
  buf.writeBytes raw
  let back ← buf.readBytes
  unless back == raw do
    throw (.userError "mapped buffer ByteArray round-trip failed")

private def checkFloat16Suite (ctx : Context) : IO Unit := do
  checkGpuMatchesCpu (d := Float16) ctx "matmulFloat16" matmulLeaf [matmulF16Inputs]
  checkGpuMatchesCpu (d := BFloat16) ctx "matmulBFloat16" matmulLeaf [matmulBF16Inputs]
  checkGpuMatchesCpu (d := Float16) ctx "elemFloat16" elemSuite [elemF16Inputs]
  checkGpuMatchesCpu (d := BFloat16) ctx "elemBFloat16" elemSuite
    [elemBF16Inputs, elemBF16TieInputs]
  checkGpuMatchesCpu (d := Float16) ctx "matmulBiasReluFloat16" matmulBiasReluLeaf
    [matmulBiasReluF16Inputs]
  checkGpuMatchesCpu (d := BFloat16) ctx "matmulBiasReluBFloat16" matmulBiasReluLeaf
    [matmulBiasReluBF16Inputs]
  checkGpuMatchesCpu (d := Float16) ctx "matmulTransposedFloat16" matmulTransposedLeaf
    [matmulF16Inputs]
  checkGpuMatchesCpu (d := BFloat16) ctx "matmulTransposedBFloat16" matmulTransposedLeaf
    [matmulBF16Inputs]
  checkGpuMatchesCpu (d := Float16) ctx "matmulGradFloat16" (solve matmulLoss) [matmulLossF16Inputs]
  checkGpuMatchesCpu (d := BFloat16) ctx "matmulGradBFloat16" (solve matmulLoss)
    [matmulLossBF16Inputs]
  checkGpuMatchesCpu (d := Float16) ctx "sgdStepFloat16" (sgdStep 0.25) [quadraticInputs {}]
  checkGpuMatchesCpu (d := BFloat16) ctx "sgdStepBFloat16" (sgdStep 0.25) [quadraticInputs {}]
  checkGpuMatchesCpu (d := Float16) ctx "momentumStepFloat16" (momentumStep 0.25 0.5)
    [quadraticInputs { velocity := ⟨⟨#[2.0, 0.0], rfl⟩⟩ }]
  checkGpuMatchesCpu (d := BFloat16) ctx "momentumStepBFloat16" (momentumStep 0.25 0.5)
    [quadraticInputs { velocity := ⟨⟨#[2.0, 0.0], rfl⟩⟩ }]

private def checkTiledGemmSuite (ctx : Context) : IO Unit := do
  -- Tiled GEMM stress tests across all adaptive tile sizes (16x16, 32x32, 64x64),
  -- non-multiple dimensions, transposes, 4D batching, broadcasted batches, aliasing,
  -- fused epilogues, backward contractions, and hoisted non-contraction reductions.
  checkGpuMatchesCpu (d := Int32) ctx "gemmSmall16x16NonMult"
    (matmulLeaf (m := 13) (k := 19) (n := 11))
    [⟨detInt32 #[13, 19] 1, detInt32 #[19, 11] 2⟩]
  checkGpuMatchesCpu (d := Int32) ctx "gemmMnistOutBiasRelu"
    (matmulBiasReluShape (m := 32) (k := 64) (n := 10))
    [{ params := ⟨detInt32 #[32, 64] 3, detInt32 #[64, 10] 4⟩, consts := ⟨detInt32 #[10] 5⟩ }]
  checkGpuMatchesCpu (d := Int32) ctx "gemmMedium32x32NonMult"
    (matmulLeaf (m := 45) (k := 37) (n := 51))
    [⟨detInt32 #[45, 37] 6, detInt32 #[37, 51] 7⟩]
  checkGpuMatchesCpu (d := Int32) ctx "gemmLarge64x64NonMultInt32"
    (matmulLeaf (m := 70) (k := 49) (n := 67))
    [⟨detInt32 #[70, 49] 8, detInt32 #[49, 67] 9⟩]
  checkGpuFloat32Close ctx "gemmLarge64x64NonMultF32" 1e-4
    (matmulLeaf (m := 70) (k := 49) (n := 67))
    ⟨detFloat32 #[70, 49] 8, detFloat32 #[49, 67] 9⟩
  checkGpuFloat32Close ctx "gemmMnistHiddenF32BiasRelu" 1e-4
    (matmulBiasReluShape (m := 32) (k := 196) (n := 64))
    { params := ⟨detFloat32 #[32, 196] 10, detFloat32 #[196, 64] 11⟩
      consts := ⟨detFloat32 #[64] 12⟩ }
  checkGpuMatchesCpu (d := Int32) ctx "gemmTransposedATBT"
    (transposedMatmuls (m := 21) (k := 35) (n := 19))
    [⟨detInt32 #[35, 21] 13, detInt32 #[19, 35] 14⟩]
  checkGpuMatchesCpu (d := Int32) ctx "gemm4DBatched"
    (bmatmul4D (b0 := 2) (b1 := 3) (m := 19) (k := 25) (n := 17))
    [⟨detInt32 (#[2, 3] ++ #[19, 25]) 15, detInt32 (#[2, 3] ++ #[25, 17]) 16⟩]
  checkGpuMatchesCpu (d := Int32) ctx "gemmBroadcastBatch"
    (broadcastBatchMatmul (b := 3) (m := 17) (k := 21) (n := 13))
    [⟨detInt32 (#[3] ++ #[17, 21]) 17, detInt32 #[21, 13] 18⟩]
  checkGpuMatchesCpu (d := Int32) ctx "gemmAliased" (aliasedMatmul (n := 23))
    [⟨detInt32 #[23, 23] 19⟩]
  checkGpuMatchesCpu (d := Int32) ctx "gemmBackwardGradNonMult" (solve mediumMatmulLoss)
    [{ params := ⟨detInt32 #[19, 23] 20, detInt32 #[23, 17] 21⟩
       consts := ⟨detInt32 #[19, 17] 22⟩ }]
  checkGpuMatchesCpu (d := Int32) ctx "hoistedMiddleAxisReduce" middleAxisReduce
    [⟨detInt32 #[5, 11, 7] 23⟩]

def main : IO Unit := do
  let ctx ← Context.create
  IO.println s!"Vulkan device: {← ctx.deviceName}"
  checkMappedBufferRoundTrip ctx
  checkFusionCounts
  checkContractionRecognition
  -- Exercise repeated dispatch of the same compiled graph on different inputs.
  let reluBiasInputs2 : Pair #[2, 2] #[2] (Value Int32) :=
    ⟨⟨#[-5, 4, 0, -1], rfl⟩, ⟨#[10, -2], rfl⟩⟩
  checkGpuMatchesCpu (d := Int32) ctx "reluBias" reluBiasLeaf [reluBiasInputs, reluBiasInputs2]
  checkGpuMatchesCpu (d := Int32) ctx "reluBiasTransposed" reluBiasTransposedLeaf
    [reluBiasInputs, reluBiasInputs2]
  checkGpuMatchesCpu (d := Int32) ctx "unusedFailingMax" unusedFailingMax [reluBiasInputs]
  checkGpuMatchesCpu (d := Int32) ctx "unusedMixedDType" unusedMixedDType [reluBiasInputs]
  checkGpuMatchesCpu (d := Int32) ctx "matmulInt32" matmulLeaf [matmulIntInputs]
  checkGpuMatchesCpu (d := Float32) ctx "matmulFloat32" matmulLeaf [matmulF32Inputs]
  checkFloat16Suite ctx
  checkGpuMatchesCpu (d := Int32) ctx "bmatmulInt32" bmatmulLeaf [bmatmulIntInputs]
  checkGpuMatchesCpu (d := Int32) ctx "mlpGrad" (solve mlpLoss) [mlpInputs]
  checkGpuMatchesCpu (d := Int32) ctx "sharedGrad" (solve sharedLoss) [sharedInputs]
  checkGpuMatchesCpu (d := Float32) ctx "matmulGrad" (solve matmulLoss) [matmulLossInputs]
  checkGpuMatchesCpu (d := Int32) ctx "emptyGrad" (solve emptyLoss) [emptyInputs]
  checkGpuMatchesCpu (d := Float32) ctx "sgdStep" (sgdStep 0.25) [quadraticInputs {}]
  -- Two consecutive momentum steps reusing one compiled graph.
  let mProgram ← IO.ofExcept (Program.stage (momentumStep (0.25 : Float32) 0.5))
  let mExec ← Vulkan.compile ctx mProgram
  let mIn1 : StepInputs Quadratic Quadratic (MomentumState Quadratic) (Value Float32) :=
    quadraticInputs { velocity := ⟨⟨#[2, 0], rfl⟩⟩ }
  let mCpu1 ← IO.ofExcept (Interp.run mProgram mIn1)
  let mGpu1 ← mExec.run mIn1
  let mIn2 : StepInputs Quadratic Quadratic (MomentumState Quadratic) (Value Float32) :=
    { params := mGpu1.params, state := mGpu1.state, batch := mIn1.batch }
  let mCpu2 ← IO.ofExcept (Interp.run mProgram mIn2)
  let mGpu2 ← mExec.run mIn2
  unless mGpu1.params.weight.toArray == mCpu1.params.weight.toArray &&
         mGpu2.params.weight.toArray == mCpu2.params.weight.toArray do
    throw (.userError "multi-step momentum reuse mismatch")
  checkTiledGemmSuite ctx
  IO.println "All Vulkan differential tests passed!"

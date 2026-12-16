import Glean

open Glean.Tensor Glean.Transforms Glean.Lower Glean.Lower.Vulkan Glean.ML

--
-- Helpers
--

private structure Leaf (shape : Shape) (F : Shape → Type) where
  leaf : F shape
deriving Pytree

private structure Pair (s t : Shape) (F : Shape → Type) where
  first : F s
  second : F t
deriving Pytree

private structure Args (P C : (Shape → Type) → Type) (F : Shape → Type) where
  params : P F
  consts : C F
deriving Pytree

private structure Solution (P : (Shape → Type) → Type) (F : Shape → Type) where
  loss : F #[]
  grads : P F
deriving Pytree

private def evalCpu
    {DType : Type}
    [Datatype DType]
    {I O : (Shape → Type) → Type}
    [Pytree I]
    [Pytree O]
    (f : I (Tensor (Pytree.Pos I) DType) →
      Build (Pytree.Pos I) DType (O (Tensor (Pytree.Pos I) DType)))
    (inputs : I (Value DType))
  : Option (O fun _ => Array DType) :=
  let result : Except String (O fun _ => Array DType) := do
    let program ← Program.stage f
    let out ← Interp.run program inputs
    pure (Pytree.map (fun _ v => v.toArray) out)
  result.toOption

--
-- Operations
--

private def reluBias
    {In : Shape → Type}
    (inputs : Pair #[2, 2] #[2] (Tensor In Int32))
  : Build In Int32 (Tensor In Int32 #[2, 2]) := do
  let b : Tensor In Int32 #[2, 2] := inputs.second.broadcast #[2]
  (← inputs.first + b).relu

private def reluBiasInputs : Pair #[2, 2] #[2] (Value Int32) :=
  ⟨⟨#[1, -3, 2, 0], rfl⟩, ⟨#[-1, 2], rfl⟩⟩

private def reluBiasLeaf
    {In : Shape → Type}
    (inputs : Pair #[2, 2] #[2] (Tensor In Int32))
  : Build In Int32 (Leaf #[2, 2] (Tensor In Int32)) := do
  pure ⟨← reluBias inputs⟩

private def reluBiasTransposedLeaf
    {In : Shape → Type}
    (inputs : Pair #[2, 2] #[2] (Tensor In Int32))
  : Build In Int32 (Leaf (Shape.swapAxes #[2, 2] 0 1) (Tensor In Int32)) := do
  pure ⟨(← reluBias inputs).swapAxes 0 1⟩

#guard (evalCpu reluBiasLeaf reluBiasInputs).map (·.leaf) == some #[0, 0, 1, 2]
#guard (evalCpu reluBiasTransposedLeaf reluBiasInputs).map (·.leaf) == some #[0, 1, 0, 2]

/-- Reducing `max` over an empty axis fails, unless lowering prunes it as undemanded. -/
private def failingMax {In : Shape → Type}
  : Build In Int32 (Tensor In Int32 (Shape.eraseAxis #[0] 0)) := do
  let empty : Tensor In Int32 #[0] ← Tensor.literal ⟨#[], rfl⟩
  empty.reduce .max 0

private def unusedFailingMax
    {In : Shape → Type}
    (inputs : Pair #[2, 2] #[2] (Tensor In Int32))
  : Build In Int32 (Leaf #[2, 2] (Tensor In Int32)) := do
  let _ ← failingMax
  pure ⟨← reluBias inputs⟩

#guard (evalCpu (O := Leaf _) (fun _ => do pure ⟨← failingMax⟩) reluBiasInputs).isNone
#guard (evalCpu unusedFailingMax reluBiasInputs).map (·.leaf) == some #[0, 0, 1, 2]

private def matmulLeaf
    {DType : Type}
    {m k n : Nat}
    {In : Shape → Type}
    (inputs : Pair #[m, k] #[k, n] (Tensor In DType))
  : Build In DType (Leaf #[m, n] (Tensor In DType)) := do
  pure ⟨← matmul inputs.first inputs.second⟩

private def bmatmulLeaf
    {In : Shape → Type}
    (inputs : Pair (#[2] ++ #[1, 2]) (#[2] ++ #[2, 1]) (Tensor In Int32))
  : Build In Int32 (Leaf (#[2] ++ #[1, 1]) (Tensor In Int32)) := do
  pure ⟨← bmatmul inputs.first inputs.second⟩

private def matmulIntInputs : Pair #[2, 2] #[2, 2] (Value Int32) :=
  ⟨⟨#[1, 2, 3, 4], rfl⟩, ⟨#[5, 6, 7, 8], rfl⟩⟩

private def matmulF32Inputs : Pair #[1, 2] #[2, 2] (Value Float32) :=
  ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩

private def bmatmulIntInputs : Pair (#[2] ++ #[1, 2]) (#[2] ++ #[2, 1]) (Value Int32) :=
  ⟨⟨#[1, 2, 5, 6], rfl⟩, ⟨#[3, 4, 7, 8], rfl⟩⟩

#guard (evalCpu matmulLeaf matmulIntInputs).map (·.leaf) == some #[19, 22, 43, 50]
#guard (evalCpu matmulLeaf matmulF32Inputs).map (·.leaf) == some #[4.0, 6.0]
#guard (evalCpu bmatmulLeaf bmatmulIntInputs).map (·.leaf) == some #[11, 83]

--
-- Gradients
--

private def solve
    {DType : Type}
    [Datatype DType]
    {P C : (Shape → Type) → Type}
    [Pytree P]
    [Pytree C]
    (f : P (Tensor (Pytree.Pos (Args P C)) DType) →
      C (Tensor (Pytree.Pos (Args P C)) DType) →
      Build (Pytree.Pos (Args P C)) DType (Tensor (Pytree.Pos (Args P C)) DType #[]))
    (args : Args P C (Tensor (Pytree.Pos (Args P C)) DType))
  : Build (Pytree.Pos (Args P C)) DType (Solution P (Tensor (Pytree.Pos (Args P C)) DType)) := do
  let loss ← f args.params args.consts
  let grads ← grad loss args.params
  pure { loss, grads }

private structure Mlp (F : Shape → Type) where
  x : F #[2, 2]
  wEnc : F #[2, 2]
  bEnc : F #[2]
  wProj : F #[2, 2]
  wOut : F #[2, 1]
  bOut : F #[1]
deriving Pytree

private def mlpLoss
    {In : Shape → Type}
    (m : Mlp (Tensor In Int32))
    (y : Leaf #[2, 1] (Tensor In Int32))
  : Build In Int32 (Tensor In Int32 #[]) := do
  let bEnc : Tensor In Int32 #[2, 2] := m.bEnc.broadcast #[2]
  let enc ← (← (← matmul m.x m.wEnc) + bEnc).relu
  let proj ← matmul enc m.wProj
  let bOut : Tensor In Int32 #[2, 1] := m.bOut.broadcast #[2]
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
    {In : Shape → Type}
    (params : Pair #[2] #[2] (Tensor In Int32))
    (c : Leaf #[2] (Tensor In Int32))
  : Build In Int32 (Tensor In Int32 #[]) := do
  let x := params.first
  (← (← x * x) + (← x * c.leaf)).sum

private def sharedInputs : Args (Pair #[2] #[2]) (Leaf #[2]) (Value Int32) :=
  { params := ⟨⟨#[3, -2], rfl⟩, ⟨#[5, 5], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def shared : Option (Solution (Pair #[2] #[2]) fun _ => Array Int32) :=
  evalCpu (solve sharedLoss) sharedInputs

#guard shared.map (·.grads.first) == some #[7, -3]
#guard shared.map (·.grads.second) == some #[0, 0]

private def matmulLoss
    {In : Shape → Type}
    (params : Pair #[1, 2] #[2, 2] (Tensor In Float32))
    (c : Leaf #[1, 2] (Tensor In Float32))
  : Build In Float32 (Tensor In Float32 #[]) := do
  (← (← matmul params.first params.second) * c.leaf).sum

private def matmulLossInputs : Args (Pair #[1, 2] #[2, 2]) (Leaf #[1, 2]) (Value Float32) :=
  { params := ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def matmulGrads : Option (Solution (Pair #[1, 2] #[2, 2]) fun _ => Array Float32) :=
  evalCpu (solve matmulLoss) matmulLossInputs

#guard matmulGrads.map (·.grads.first) == some #[2.0, 3.5]
#guard matmulGrads.map (·.grads.second) == some #[1.5, 1.5, 2.0, 2.0]

private def emptyLoss
    {In : Shape → Type}
    (x : Leaf #[3, 0] (Tensor In Int32))
    (_ : Leaf #[] (Tensor In Int32))
  : Build In Int32 (Tensor In Int32 #[]) :=
  x.leaf.sum

private def emptyInputs : Args (Leaf #[3, 0]) (Leaf #[]) (Value Int32) :=
  { params := ⟨⟨#[], rfl⟩⟩, consts := ⟨⟨#[0], rfl⟩⟩ }

#guard (evalCpu (solve emptyLoss) emptyInputs).map
  (fun s => (s.loss, s.grads.leaf)) == some (#[0], #[])

--
-- Optimizers
--

private structure Quadratic (F : Shape → Type) where
  weight : F #[2]
deriving Pytree

private def quadraticLoss
    {In : Shape → Type}
    (params target : Quadratic (Tensor In Float32))
  : Build In Float32 (Tensor In Float32 #[]) :=
  sumSquaredError params.weight target.weight

private def quadraticInputs
    {State : (Shape → Type) → Type}
    (state : State (Value Float32))
  : StepInputs Quadratic Quadratic State (Value Float32) :=
  { params := ⟨⟨#[3, -1], rfl⟩⟩, state, batch := ⟨⟨#[1, 1], rfl⟩⟩ }

private def sgdOpt : Optimizer Float32 Quadratic NoState :=
  sgd (0.25 : Float32)

private def momentumOpt : Optimizer Float32 Quadratic (MomentumState Quadratic) :=
  momentum (0.25 : Float32) 0.5

#guard (evalCpu (sgdOpt.step quadraticLoss)
  (quadraticInputs sgdOpt.init)).map (·.params.weight) == some #[2, 0]
#guard (evalCpu (momentumOpt.step quadraticLoss)
  (quadraticInputs { velocity := ⟨⟨#[2, 0], rfl⟩⟩ })).map (·.params.weight) == some #[1.75, 0]

--
-- Vulkan differential tests against `Interp`
--

private def checkGpuMatchesCpu
    {DType : Type}
    [Datatype DType]
    [GpuScalar DType]
    [BEq DType]
    [ToString DType]
    {I O : (Shape → Type) → Type}
    [Pytree I]
    [Pytree O]
    (ctx : Context)
    (label : String)
    (f : I (Tensor (Pytree.Pos I) DType) →
      Build (Pytree.Pos I) DType (O (Tensor (Pytree.Pos I) DType)))
    (batches : List (I (Value DType)))
  : IO Unit := do
  let program ← IO.ofExcept (Program.stage f)
  let exec ← Vulkan.compile ctx program
  for (inputs, idx) in batches.zipIdx do
    let cpuOut ← IO.ofExcept (Interp.run program inputs)
    let gpuOut ← exec.run inputs
    let cpuLeaves := Pytree.toList (fun _ v => v.toArray) cpuOut
    let gpuLeaves := Pytree.toList (fun _ v => v.toArray) gpuOut
    unless cpuLeaves == gpuLeaves do
      throw (.userError
        s!"{label} (dispatch {idx}): GPU {gpuLeaves} != CPU {cpuLeaves}")

private def checkMappedBufferRoundTrip (ctx : Context) : IO Unit := do
  let raw := ByteArray.mk #[1, 2, 3, 4, 5, 6, 7, 8]
  let buf ← ctx.allocBuffer raw.size.toUSize
  buf.writeBytes raw
  let back ← buf.readBytes
  unless back == raw do
    throw (.userError "mapped buffer ByteArray round-trip failed")

def main : IO Unit := do
  let ctx ← Context.create
  IO.println s!"Vulkan device: {← ctx.deviceName}"
  checkMappedBufferRoundTrip ctx
  -- Exercise repeated dispatch of the same compiled graph on different inputs.
  let reluBiasInputs2 : Pair #[2, 2] #[2] (Value Int32) :=
    ⟨⟨#[-5, 4, 0, -1], rfl⟩, ⟨#[10, -2], rfl⟩⟩
  checkGpuMatchesCpu ctx "reluBias" reluBiasLeaf [reluBiasInputs, reluBiasInputs2]
  checkGpuMatchesCpu ctx "reluBiasTransposed" reluBiasTransposedLeaf
    [reluBiasInputs, reluBiasInputs2]
  checkGpuMatchesCpu ctx "unusedFailingMax" unusedFailingMax [reluBiasInputs]
  checkGpuMatchesCpu ctx "matmulInt32" matmulLeaf [matmulIntInputs]
  checkGpuMatchesCpu ctx "matmulFloat32" matmulLeaf [matmulF32Inputs]
  checkGpuMatchesCpu ctx "bmatmulInt32" bmatmulLeaf [bmatmulIntInputs]
  checkGpuMatchesCpu ctx "mlpGrad" (solve mlpLoss) [mlpInputs]
  checkGpuMatchesCpu ctx "sharedGrad" (solve sharedLoss) [sharedInputs]
  checkGpuMatchesCpu ctx "matmulGrad" (solve matmulLoss) [matmulLossInputs]
  checkGpuMatchesCpu ctx "emptyGrad" (solve emptyLoss) [emptyInputs]
  checkGpuMatchesCpu ctx "sgdStep" (sgdOpt.step quadraticLoss)
    [quadraticInputs sgdOpt.init]
  -- Two consecutive momentum steps reusing one compiled graph.
  let mProgram ← IO.ofExcept (Program.stage (momentumOpt.step quadraticLoss))
  let mExec ← Vulkan.compile ctx mProgram
  let mIn1 := quadraticInputs { velocity := ⟨⟨#[2, 0], rfl⟩⟩ }
  let mCpu1 ← IO.ofExcept (Interp.run mProgram mIn1)
  let mGpu1 ← mExec.run mIn1
  let mIn2 : StepInputs Quadratic Quadratic (MomentumState Quadratic) (Value Float32) :=
    { params := mGpu1.params, state := mGpu1.state, batch := mIn1.batch }
  let mCpu2 ← IO.ofExcept (Interp.run mProgram mIn2)
  let mGpu2 ← mExec.run mIn2
  unless mGpu1.params.weight.toArray == mCpu1.params.weight.toArray &&
         mGpu2.params.weight.toArray == mCpu2.params.weight.toArray do
    throw (.userError "multi-step momentum reuse mismatch")
  IO.println "All Vulkan differential tests passed!"

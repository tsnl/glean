import Glean.Tensor.Core
import Glean.Tensor.Eval
import Glean.Tensor.Matmul

namespace Glean.Tensor.Checks

open Glean.Tensor.Core Glean.Tensor.Eval Glean.Tensor.Matmul

private def evalArray
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (env : Env DType)
    (t : Tensor DType shape)
  : Option (Array DType) :=
  (eval env t).toOption.map (·.toArray)

--
-- Matrix multiplication
--

private def matmulInt : Tensor Int #[2, 2] :=
  matmul (.input #[2, 2] 0) (.input #[2, 2] 1)

private def envMatmulInt : Env Int :=
  Std.HashMap.ofList [(0, #[1, 2, 3, 4]), (1, #[5, 6, 7, 8])]

#guard evalArray envMatmulInt matmulInt == some #[19, 22, 43, 50]

private def bmatmulInt : Tensor Int #[2, 1, 1] :=
  bmatmul (batch := #[2]) (.input #[2, 1, 2] 0) (.input #[2, 2, 1] 1)

private def envBmatmulInt : Env Int :=
  Std.HashMap.ofList [(0, #[1, 2, 5, 6]), (1, #[3, 4, 7, 8])]

#guard evalArray envBmatmulInt bmatmulInt == some #[11, 83]

private def matmulF32 : Tensor Float32 #[1, 2] :=
  matmul (.input #[1, 2] 0) (.input #[2, 2] 1)

private def envMatmulF32 : Env Float32 :=
  Std.HashMap.ofList [(0, #[1.5, 2.0]), (1, #[2.0, 0.0, 0.5, 3.0])]

#guard evalArray envMatmulF32 matmulF32 == some #[4.0, 6.0]

--
-- Milestone 1 MLP: encoder -> frozen projection -> output -> SSE loss
--

private def addT
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (a b : Tensor DType shape)
  : Tensor DType shape :=
  .ofNode <| .elementwise .add fun
    | ⟨0, _⟩ => a
    | ⟨1, _⟩ => b

private def subT
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (a b : Tensor DType shape)
  : Tensor DType shape :=
  .ofNode <| .elementwise .sub fun
    | ⟨0, _⟩ => a
    | ⟨1, _⟩ => b

private def mulT
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (a b : Tensor DType shape)
  : Tensor DType shape :=
  .ofNode <| .elementwise .mul fun
    | ⟨0, _⟩ => a
    | ⟨1, _⟩ => b

private def reluT
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (x : Tensor DType shape)
  : Tensor DType shape :=
  .ofNode <| .elementwise .relu fun
    | ⟨0, _⟩ => x

private def mlpEnc : Tensor Int #[2, 2] :=
  let x : Tensor Int #[2, 2] := .input #[2, 2] 0
  let wEnc : Tensor Int #[2, 2] := .input #[2, 2] 1
  let bEnc : Tensor Int #[2] := .input #[2] 2
  reluT (addT (matmul x wEnc) (bEnc.broadcast #[2]))

private def mlpProj : Tensor Int #[2, 2] :=
  matmul mlpEnc (.input #[2, 2] 3)

private def mlpPred : Tensor Int #[2, 1] :=
  let wOut : Tensor Int #[2, 1] := .input #[2, 1] 4
  let bOut : Tensor Int #[1] := .input #[1] 5
  addT (matmul mlpProj wOut) (bOut.broadcast #[2])

private def mlpLoss : Tensor Int #[] :=
  let diff := subT mlpPred (.input #[2, 1] 6)
  let sq := mulT diff diff
  let s1 : Tensor Int #[2] :=
    (by simp [Shape.eraseAxis] : Shape.eraseAxis #[2, 1] ⟨1, by simp⟩ = #[2]) ▸
      .ofNode (.reduce sq .add ⟨1, by simp⟩)
  (by simp [Shape.eraseAxis] : Shape.eraseAxis #[2] ⟨0, by simp⟩ = #[]) ▸
    .ofNode (.reduce s1 .add ⟨0, by simp⟩)

private def mlpWeights : List (Nat × Array Int) :=
  [ (1, #[1, -1, 2, 1])
  , (2, #[0, -2])
  , (3, #[1, 1, 0, 2])
  , (4, #[3, -1])
  , (5, #[1])
  ]

private def batch1 : Env Int :=
  Std.HashMap.ofList ((0, #[1, 1, 0, -1]) :: (6, #[4, 0]) :: mlpWeights)

private def batch2 : Env Int :=
  Std.HashMap.ofList ((0, #[-1, 2, 2, 3]) :: (6, #[10, 20]) :: mlpWeights)

#guard evalArray batch1 mlpEnc == some #[3, 0, 0, 0]
#guard evalArray batch1 mlpProj == some #[3, 3, 0, 0]
#guard evalArray batch1 mlpPred == some #[7, 1]
#guard evalArray batch1 mlpLoss == some #[10]

#guard evalArray batch2 mlpEnc == some #[3, 1, 8, 0]
#guard evalArray batch2 mlpProj == some #[3, 5, 8, 8]
#guard evalArray batch2 mlpPred == some #[5, 17]
#guard evalArray batch2 mlpLoss == some #[34]

end Glean.Tensor.Checks

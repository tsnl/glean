import Glean.Tensor

namespace Glean.ML

open Glean.Tensor

--
-- Layers
--

structure Linear (inDim outDim : Nat) (F : Shape → Type) where
  weight : F #[inDim, outDim]
  bias : F #[outDim]
deriving Pytree

def Linear.forward
    {S : Shape → Type}
    {DType : Type}
    {M : Type → Type}
    [Backend S DType M]
    {batch inDim outDim : Nat}
    (layer : Linear inDim outDim (Tensor S))
    (x : Tensor S #[batch, inDim])
  : Backend.Run S (Tensor S #[batch, outDim]) := do
  let bias : Tensor S #[batch, outDim] := layer.bias.broadcast #[batch]
  (← matmul x layer.weight) + bias

--
-- Losses
--

def sumSquaredError
    {S : Shape → Type}
    {DType : Type}
    {M : Type → Type}
    [Backend S DType M]
    {shape : Shape}
    (prediction target : Tensor S shape)
  : Backend.Run S (Tensor S #[]) := do
  let diff ← prediction - target
  (← diff * diff).sum

--
-- Initialization
--

private def uniform (bound : Float) : StateM StdGen Float32 :=
  modifyGet fun gen =>
    let (n, gen) := randNat gen 0 (2 ^ 24)
    (((n.toFloat / (2 ^ 24 : Float)) * 2 - 1) * bound |>.toFloat32, gen)

/--
PyTorch's default for `Linear`: a matrix `#[fanIn, fanOut]` draws from `U(-1/√fanIn, 1/√fanIn)`;
any other leaf starts at zero.
-/
def initFanIn (shape : Shape) : StateM StdGen (Value Float32 shape) :=
  if h : shape.size = 2 then
    let fanIn := shape[0]'(by omega)
    Vector.ofFnM fun _ => uniform (1 / fanIn.toFloat.sqrt)
  else
    pure (Vector.replicate shape.numel 0)

end Glean.ML

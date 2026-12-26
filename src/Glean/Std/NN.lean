import Glean.Std.Grad
import Glean.Std.Matmul

namespace Glean.Std

variable {Γ : Context}

--
-- Layers
--

structure Linear (d : DType) (inDim outDim : Nat) (F : DType → Shape → Type) where
  weight : F d #[inDim, outDim]
  bias : F d #[outDim]
deriving PyTree

def Linear.forward
    {d : DType}
    {batch inDim outDim : Nat}
    (layer : Linear d inDim outDim (Tensor Γ))
    (x : Tensor Γ d #[batch, inDim])
  : Tensor Γ d #[batch, outDim] :=
  let bias : Tensor Γ d #[batch, outDim] := layer.bias.broadcast #[batch]
  matmul x layer.weight + bias

--
-- Activations
--

def _root_.Glean.Tensor.sigmoid {d : DType} {shape : Shape} (x : Tensor Γ d shape)
  : Tensor Γ d shape :=
  1 / (1 + (-x).exp)

--
-- Losses
--

def sumSquaredError
    {d : DType}
    {shape : Shape}
    (prediction target : Tensor Γ d shape)
  : Scalar Γ d :=
  let diff := prediction - target
  (diff * diff).sum

--
-- Initialization
--

private def uniform (bound : Float) : StateM StdGen Float :=
  modifyGet fun gen =>
    let (n, gen) := randNat gen 0 (2 ^ 24)
    (((n.toFloat / (2 ^ 24 : Float)) * 2 - 1) * bound, gen)

/--
PyTorch's default for `Linear`: a matrix `#[fanIn, fanOut]` draws from `U(-1/√fanIn, 1/√fanIn)`;
any other leaf starts at zero.
-/
def initFanIn (d : DType) (shape : Shape) : StateM StdGen (Value d.Host shape) :=
  if h : shape.size = 2 then
    let fanIn := shape[0]'(by omega)
    Vector.ofFnM fun _ => do pure (Datatype.ofFloat (← uniform (1 / fanIn.toFloat.sqrt)))
  else
    pure (Vector.replicate shape.numel Datatype.zero)

--
-- Optimizer
--

/--
An optimizer over parameter pytree `P` whose state is its own pytree `State`, in the scope `Γ`. A
rate is a scalar of the program, so it may be computed there: from how many steps a loop has taken,
for one. Each leaf takes it in its own dtype, so an integer leaf truncates it.
-/
structure Optimizer
    (Γ : Context)
    (P : (DType → Shape → Type) → Type)
    (State : (DType → Shape → Type) → Type)
    [PyTree State]
  where
  init : State (Tensor Γ)
  update (params grads : P (Tensor Γ)) (state : State (Tensor Γ)) : P (Tensor Γ) × State (Tensor Γ)

private def zerosTree
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
  : P (Tensor Γ) :=
  PyTree.generate fun _ shape _ => fill shape Datatype.zero

private def scaleBy
    {d : DType}
    {shape : Shape}
    (factor : Float)
    (t : Tensor Γ d shape)
  : Tensor Γ d shape :=
  fill shape (Datatype.ofFloat factor) * t

structure NoState (F : DType → Shape → Type) where
deriving PyTree

/-- `scalar` at every coordinate of `shape`, as a value of `d`. -/
private def everywhere {d : DType} (shape : Shape) (scalar : Scalar Γ .f32) : Tensor Γ d shape :=
  (Array.append_empty : shape ++ #[] = shape) ▸ (scalar.cast d).broadcast shape

def sgd
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (rate : Scalar Γ .f32)
  : Optimizer Γ P NoState where
  init := {}
  update params grads state :=
    let params := PyTree.zipWith (fun _ shape param grad => param - everywhere shape rate * grad)
      params grads
    (params, state)

structure MomentumState (P : (DType → Shape → Type) → Type) (F : DType → Shape → Type) where
  velocity : P F
deriving PyTree

def momentum
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (rate : Scalar Γ .f32)
    (decay : Float)
  : Optimizer Γ P (MomentumState P) where
  init := { velocity := zerosTree }
  update params grads state :=
    let velocity := PyTree.zipWith (fun _ _ vel grad => scaleBy decay vel + grad)
      state.velocity grads
    let params := PyTree.zipWith (fun _ shape param vel => param - everywhere shape rate * vel)
      params velocity
    (params, { velocity })

structure AdamState (P : (DType → Shape → Type) → Type) (F : DType → Shape → Type) where
  /-- A running mean of each gradient. -/
  mean : P F
  /-- A running mean of each gradient's square. -/
  meanSquare : P F
  /-- How much of each mean is still the zero it started as: its decay, to the power of the step. -/
  meanBias : F .f32 #[]
  squareBias : F .f32 #[]
deriving PyTree

/-- Adam's state before its first step. -/
def AdamState.init {P : (DType → Shape → Type) → Type} [PyTree P] : AdamState P (Tensor Γ) :=
  { mean := zerosTree, meanSquare := zerosTree, meanBias := 1, squareBias := 1 }

/--
Adam (Kingma and Ba, 2015), with a rate for each leaf: a step along the running mean of a
gradient, over the root of the running mean of its square, so that each element moves about its
rate per step whatever the scale of its gradient.
-/
def adam
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (rates : P fun _ _ => Scalar Γ .f32)
    (meanDecay : Float := 0.9)
    (squareDecay : Float := 0.999)
    (epsilon : Float := 1e-8)
  : Optimizer Γ P (AdamState P) where
  init := AdamState.init
  update params grads state :=
    let meanBias := state.meanBias * fill #[] meanDecay.toFloat32
    let squareBias := state.squareBias * fill #[] squareDecay.toFloat32
    let mean := PyTree.zipWith (fun _ _ mean grad =>
      scaleBy meanDecay mean + scaleBy (1 - meanDecay) grad) state.mean grads
    let meanSquare := PyTree.zipWith (fun _ _ square grad =>
      scaleBy squareDecay square + scaleBy (1 - squareDecay) (grad * grad)) state.meanSquare grads
    let params := PyTree.generate fun _ shape pos =>
      let mean := PyTree.get mean pos / everywhere shape (1 - meanBias)
      let square := PyTree.get meanSquare pos / everywhere shape (1 - squareBias)
      let step := mean / (square.sqrt + fill shape (Datatype.ofFloat epsilon))
      let rate := PyTree.get rates pos
      PyTree.get params pos - everywhere shape rate * step
    (params, { mean, meanSquare, meanBias, squareBias })

--
-- Training step
--

structure StepInputs
    (P B State : (DType → Shape → Type) → Type)
    (F : DType → Shape → Type)
  where
  params : P F
  state : State F
  batch : B F
deriving PyTree

structure StepOutputs
    (d : DType)
    (P State : (DType → Shape → Type) → Type)
    (F : DType → Shape → Type)
  where
  loss : F d #[]
  params : P F
  state : State F
deriving PyTree

/-- One symbolic training step: compute `loss`, differentiate it, and update every parameter. -/
def Optimizer.step
    {d : DType}
    {P B State : (DType → Shape → Type) → Type}
    [PyTree P]
    [PyTree B]
    [PyTree State]
    (opt : Optimizer Γ P State)
    (loss : Loss P B d)
    (inputs : StepInputs P B State (Tensor Γ))
  : StepOutputs d P State (Tensor Γ) :=
  let (lossValue, grads) := valueAndGrad loss inputs.params inputs.batch
  let (params, state) := opt.update inputs.params grads inputs.state
  { loss := lossValue, params, state }

--
-- Training loop
--

structure TrainInputs
    (P B State : (DType → Shape → Type) → Type)
    (F : DType → Shape → Type)
  where
  params : P F
  state : State F
  batch : B F
  /-- How many steps to take. -/
  steps : F .i32 #[]
deriving PyTree

/--
`steps` training steps on one batch as a single loop, so that the parameters and the optimizer's
state never leave the device that runs it. `loss` is that of the last step, or zero after none.
-/
def Optimizer.train
    {d : DType}
    {P B State : (DType → Shape → Type) → Type}
    [PyTree P]
    [PyTree B]
    [PyTree State]
    [Loops Γ]
    (opt : {Δ : Context} → [Around Γ Δ] → Optimizer Δ P State)
    (loss : Loss P B d)
    (inputs : TrainInputs P B State (Tensor Γ))
  : StepOutputs d P State (Tensor Γ) :=
  let start : StepOutputs d P State (Tensor Γ) :=
    { loss := 0, params := inputs.params, state := inputs.state }
  for_ inputs.steps start fun _ now =>
    let batch : B (Tensor (_ :: Γ)) := inputs.batch
    opt.step loss { params := now.params, state := now.state, batch }

end Glean.Std

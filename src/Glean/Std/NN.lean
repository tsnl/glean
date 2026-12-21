import Glean.Std.Grad
import Glean.Std.Matmul

namespace Glean.Std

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
    (layer : Linear d inDim outDim Tensor)
    (x : Tensor d #[batch, inDim])
  : Tensor d #[batch, outDim] :=
  let bias : Tensor d #[batch, outDim] := layer.bias.broadcast #[batch]
  matmul x layer.weight + bias

--
-- Losses
--

def sumSquaredError
    {d : DType}
    {shape : Shape}
    (prediction target : Tensor d shape)
  : Scalar d :=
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
def initFanIn (d : DType) (shape : Shape) : StateM StdGen (Data d shape) :=
  if h : shape.size = 2 then
    let fanIn := shape[0]'(by omega)
    Vector.ofFnM fun _ => do pure (Datatype.ofFloat (← uniform (1 / fanIn.toFloat.sqrt)))
  else
    pure (Vector.replicate shape.numel Datatype.zero)

--
-- Optimizer
--

/--
An optimizer over parameter pytree `P` whose state is its own pytree `State`. Its rates are
`Float`s, which each leaf takes in its own dtype, so an integer leaf truncates them.
-/
structure Optimizer
    (P : (DType → Shape → Type) → Type)
    (State : (DType → Shape → Type) → Type)
    [PyTree State]
  where
  init : State Data
  update (params grads : P Tensor) (state : State Tensor) : P Tensor × State Tensor

private def zerosTree
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
  : P Data :=
  PyTree.generate fun _ shape _ => Vector.replicate shape.numel Datatype.zero

private def scaleBy
    {d : DType}
    {shape : Shape}
    (factor : Float)
    (t : Tensor d shape)
  : Tensor d shape :=
  (Datatype.ofFloat factor : d.Host) * t

structure NoState (F : DType → Shape → Type) where
deriving PyTree

def sgd
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (rate : Float)
  : Optimizer P NoState where
  init := {}
  update params grads state :=
    (PyTree.zipWith (fun _ _ param grad => param - scaleBy rate grad) params grads, state)

structure MomentumState (P : (DType → Shape → Type) → Type) (F : DType → Shape → Type) where
  velocity : P F
deriving PyTree

def momentum
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (rate decay : Float)
  : Optimizer P (MomentumState P) where
  init := { velocity := zerosTree }
  update params grads state :=
    let velocity := PyTree.zipWith (fun _ _ vel grad => scaleBy decay vel + grad)
      state.velocity grads
    (PyTree.zipWith (fun _ _ param vel => param - scaleBy rate vel) params velocity, { velocity })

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
    (opt : Optimizer P State)
    (loss : P Tensor → B Tensor → Scalar d)
    (inputs : StepInputs P B State Tensor)
  : StepOutputs d P State Tensor :=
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

/-- What one training step hands the next. -/
private structure Training
    (d : DType)
    (P State : (DType → Shape → Type) → Type)
    (F : DType → Shape → Type)
  where
  taken : F .i32 #[]
  loss : F d #[]
  params : P F
  state : State F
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
    (opt : Optimizer P State)
    (loss : P Tensor → B Tensor → Scalar d)
    (inputs : TrainInputs P B State Tensor)
  : StepOutputs d P State Tensor :=
  let start : Training d P State Tensor :=
    { taken := Scalar.lit (0 : Int32), loss := Scalar.lit (d := d) Datatype.zero
      params := inputs.params, state := inputs.state }
  let last := while_ start (fun now => now.taken.lt inputs.steps) fun now =>
    let next := opt.step loss { params := now.params, state := now.state, batch := inputs.batch }
    { next with taken := now.taken + Scalar.lit (1 : Int32) }
  { loss := last.loss, params := last.params, state := last.state }

end Glean.Std

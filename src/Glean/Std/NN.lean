import Glean.Std.Grad
import Glean.Std.Matmul

namespace Glean.Std

--
-- Layers
--

structure Linear (inDim outDim : Nat) (F : Shape → Type) where
  weight : F #[inDim, outDim]
  bias : F #[outDim]
deriving PyTree

def Linear.forward
    {σ : Type}
    {d : DType}
    {batch inDim outDim : Nat}
    (layer : Linear inDim outDim (Tensor σ d))
    (x : Tensor σ d #[batch, inDim])
  : Stage σ (Tensor σ d #[batch, outDim]) := do
  let bias : Tensor σ d #[batch, outDim] ← layer.bias.broadcast #[batch]
  (← matmul x layer.weight) + bias

--
-- Losses
--

def sumSquaredError
    {σ : Type}
    {d : DType}
    {shape : Shape}
    (prediction target : Tensor σ d shape)
  : Stage σ (Scalar σ d) := do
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

--
-- Optimizer
--

/-- An optimizer over parameter pytree `P` whose state is its own pytree `State`. -/
structure Optimizer
    (d : DType)
    (P : (Shape → Type) → Type)
    (State : (Shape → Type) → Type)
    [PyTree State]
  where
  init : State (Value d.Host)
  update
      {σ : Type}
      (params grads : P (Tensor σ d))
      (state : State (Tensor σ d))
    : Stage σ (P (Tensor σ d) × State (Tensor σ d))

private def zerosTree
    {d : DType}
    {P : (Shape → Type) → Type}
    [PyTree P]
  : P (Value d.Host) :=
  PyTree.generate fun shape _ => Vector.replicate shape.numel Datatype.zero

structure NoState (F : Shape → Type) where
deriving PyTree

def sgd
    {d : DType}
    {P : (Shape → Type) → Type}
    [PyTree P]
    (rate : d.Host)
  : Optimizer d P NoState where
  init := {}
  update params grads state := do
    let params ← PyTree.zipWithM (fun _ param grad => do
      param - (← rate * grad)) params grads
    pure (params, state)

structure MomentumState (P : (Shape → Type) → Type) (F : Shape → Type) where
  velocity : P F
deriving PyTree

def momentum
    {d : DType}
    {P : (Shape → Type) → Type}
    [PyTree P]
    (rate decay : d.Host)
  : Optimizer d P (MomentumState P) where
  init := { velocity := zerosTree }
  update params grads state := do
    let velocity ← PyTree.zipWithM (fun _ vel grad => do
      (← decay * vel) + grad) state.velocity grads
    let params ← PyTree.zipWithM (fun _ param vel => do
      param - (← rate * vel)) params velocity
    pure (params, { velocity })

--
-- Training step
--

structure StepInputs
    (P B State : (Shape → Type) → Type)
    (F : Shape → Type)
  where
  params : P F
  state : State F
  batch : B F
deriving PyTree

structure StepOutputs
    (P State : (Shape → Type) → Type)
    (F : Shape → Type)
  where
  loss : F #[]
  params : P F
  state : State F
deriving PyTree

/-- One symbolic training step: compute `loss`, differentiate it, and update every parameter. -/
def Optimizer.step
    {σ : Type}
    {d : DType}
    {P B State : (Shape → Type) → Type}
    [PyTree P]
    [PyTree B]
    [PyTree State]
    (opt : Optimizer d P State)
    (loss : {σ : Type} → P (Tensor σ d) → B (Tensor σ d) → Stage σ (Scalar σ d))
    (inputs : StepInputs P B State (Tensor σ d))
  : Stage σ (StepOutputs P State (Tensor σ d)) := do
  let (lossValue, grads) ← valueAndGrad loss inputs.params inputs.batch
  let (params, state) ← opt.update inputs.params grads inputs.state
  pure { loss := lossValue, params, state }

--
-- Training loop
--

structure TrainInputs
    (P B State : (Shape → Type) → Type)
    (F : Shape → Type)
  where
  params : P F
  state : State F
  batch : B F
  /--
  How many steps to take, as a whole number of the program's dtype. The loop counts in that dtype,
  and never ends once `steps` is past where the dtype counts by ones: 2^24 in f32, 2^11 in f16.
  -/
  steps : F #[]
deriving PyTree

/-- What one training step hands the next. -/
private structure Training
    (P State : (Shape → Type) → Type)
    (F : Shape → Type)
  where
  taken : F #[]
  loss : F #[]
  params : P F
  state : State F
deriving PyTree

/--
`steps` training steps on one batch as a single loop, so that the parameters and the optimizer's
state never leave the device that runs it. `loss` is that of the last step, or zero after none.
-/
def Optimizer.train
    {σ : Type}
    {d : DType}
    {P B State : (Shape → Type) → Type}
    [PyTree P]
    [PyTree B]
    [PyTree State]
    (opt : Optimizer d P State)
    (loss : {σ : Type} → P (Tensor σ d) → B (Tensor σ d) → Stage σ (Scalar σ d))
    (inputs : TrainInputs P B State (Tensor σ d))
  : Stage σ (StepOutputs P State (Tensor σ d)) := do
  let zero ← Scalar.lit (d := d) Datatype.zero
  let one ← Scalar.lit (d := d) Datatype.one
  let start : Training P State (Tensor σ d) :=
    { taken := zero, loss := zero, params := inputs.params, state := inputs.state }
  loop start fun again now => do
    branch (← now.taken.lt inputs.steps)
      (do
        let next ← opt.step loss { params := now.params, state := now.state, batch := inputs.batch }
        again { next with taken := ← now.taken + one })
      (pure { loss := now.loss, params := now.params, state := now.state })

end Glean.Std

import Glean.Tensor
import Glean.Transforms

namespace Glean.ML

open Glean.Tensor Glean.Transforms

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
      (params grads : P (Tensor d))
      (state : State (Tensor d))
    : Stage (P (Tensor d) × State (Tensor d))

private def zerosTree
    {d : DType}
    [NumericDType d]
    {P : (Shape → Type) → Type}
    [PyTree P]
  : P (Value d.Host) :=
  PyTree.generate fun shape _ => Vector.replicate shape.numel Datatype.zero

structure NoState (F : Shape → Type) where
deriving PyTree

def sgd
    {d : DType}
    [NumericDType d]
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
    [NumericDType d]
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
    {d : DType}
    [NumericDType d]
    {P B State : (Shape → Type) → Type}
    [PyTree P]
    [PyTree State]
    (opt : Optimizer d P State)
    (loss : P (Tensor d) → B (Tensor d) → Stage (Scalar d))
    (inputs : StepInputs P B State (Tensor d))
  : Stage (StepOutputs P State (Tensor d)) := do
  let lossValue ← loss inputs.params inputs.batch
  let grads ← grad lossValue inputs.params
  let (params, state) ← opt.update inputs.params grads inputs.state
  pure { loss := lossValue, params, state }

end Glean.ML

import Glean.Tensor
import Glean.Transforms

namespace Glean.ML

open Glean.Tensor Glean.Transforms

--
-- Optimizer
--

/-- An optimizer over parameter pytree `P` whose state is its own pytree `State`. -/
structure Optimizer
    (DType : Type)
    (P : (Shape → Type) → Type)
    (State : (Shape → Type) → Type)
    [PyTree State]
  where
  init : State (Value DType)
  update
      {In : Shape → Type}
      (params grads : P (Tensor In DType))
      (state : State (Tensor In DType))
    : Build In DType (P (Tensor In DType) × State (Tensor In DType))

private def zerosTree
    {DType : Type}
    [Datatype DType]
    {P : (Shape → Type) → Type}
    [PyTree P]
  : P (Value DType) :=
  PyTree.generate fun shape _ => Vector.replicate shape.numel Datatype.zero

structure NoState (F : Shape → Type) where
deriving PyTree

def sgd
    {DType : Type}
    {P : (Shape → Type) → Type}
    [PyTree P]
    (rate : DType)
  : Optimizer DType P NoState where
  init := {}
  update params grads state := do
    let params ← PyTree.zipWithM (fun _ param grad => do
      param - (← rate * grad)) params grads
    pure (params, state)

structure MomentumState (P : (Shape → Type) → Type) (F : Shape → Type) where
  velocity : P F
deriving PyTree

def momentum
    {DType : Type}
    [Datatype DType]
    {P : (Shape → Type) → Type}
    [PyTree P]
    (rate decay : DType)
  : Optimizer DType P (MomentumState P) where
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
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {P B State : (Shape → Type) → Type}
    [PyTree P]
    [PyTree State]
    (opt : Optimizer DType P State)
    (loss : P (Tensor In DType) → B (Tensor In DType) → Build In DType (Tensor In DType #[]))
    (inputs : StepInputs P B State (Tensor In DType))
  : Build In DType (StepOutputs P State (Tensor In DType)) := do
  let lossValue ← loss inputs.params inputs.batch
  let grads ← grad lossValue inputs.params
  let (params, state) ← opt.update inputs.params grads inputs.state
  pure { loss := lossValue, params, state }

end Glean.ML

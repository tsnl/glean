import Glean.Tensor
import Glean.Transforms

namespace Glean.ML

open Glean.Tensor Glean.Transforms

--
-- Slots
--

/-- `k` tensors of optimizer state at each leaf of `P`, kept together so one rule sees them all. -/
def Slots (k : Nat) (P : (Shape → Type) → Type) (F : Shape → Type) : Type :=
  P fun shape => Vector (F shape) k

instance {k : Nat} {P : (Shape → Type) → Type} [Pytree P] : Pytree (Slots k P) where
  Pos shape := Fin k × Pytree.Pos P shape
  get slots pos := (Pytree.get (P := P) slots pos.2)[pos.1]
  generateM leaf :=
    Pytree.generateM (P := P) fun shape pos => Vector.ofFnM fun slot => leaf shape (slot, pos)

def Slots.zeros
    {DType : Type}
    [Datatype DType]
    {k : Nat}
    {P : (Shape → Type) → Type}
    [Pytree P]
  : Slots k P (Value DType) :=
  Pytree.generate (P := P) fun shape _ =>
    Vector.replicate k (Vector.replicate shape.numel Datatype.zero)

--
-- Optimizer
--

/-- A per-leaf symbolic update rule. -/
structure Optimizer (DType : Type) (slots : Nat) where
  update
      {In : Shape → Type}
      {shape : Shape}
      (param grad : Tensor In DType shape)
      (state : Vector (Tensor In DType shape) slots)
    : Build In DType (Tensor In DType shape × Vector (Tensor In DType shape) slots)

def sgd {DType : Type} (rate : DType) : Optimizer DType 0 where
  update param grad _ := do
    let step ← rate * grad
    pure (← param - step, #v[])

def momentum {DType : Type} (rate decay : DType) : Optimizer DType 1 where
  update param grad state := do
    let velocity ← (← decay * state[0]) + grad
    let step ← rate * velocity
    pure (← param - step, #v[velocity])

private def Optimizer.updateTree
    {In : Shape → Type}
    {DType : Type}
    {slots : Nat}
    {P : (Shape → Type) → Type}
    [Pytree P]
    (opt : Optimizer DType slots)
    (params grads : P (Tensor In DType))
    (state : Slots slots P (Tensor In DType))
  : Build In DType (P (Tensor In DType) × Slots slots P (Tensor In DType)) := do
  let updated ← Pytree.generateM (P := P) fun _ pos =>
    opt.update (Pytree.get params pos) (Pytree.get grads pos) (Pytree.get (P := P) state pos)
  let params := Pytree.map (fun _ leaf => leaf.1) updated
  pure (params, Pytree.map (P := P) (fun _ leaf => leaf.2) updated)

--
-- Training step
--

structure StepInputs (P B : (Shape → Type) → Type) (slots : Nat) (F : Shape → Type) where
  params : P F
  state : Slots slots P F
  batch : B F
deriving Pytree

structure StepOutputs (P : (Shape → Type) → Type) (slots : Nat) (F : Shape → Type) where
  loss : F #[]
  params : P F
  state : Slots slots P F
deriving Pytree

/-- One symbolic training step: compute `loss`, differentiate it, and update every parameter. -/
def Optimizer.step
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {slots : Nat}
    {P B : (Shape → Type) → Type}
    [Pytree P]
    (opt : Optimizer DType slots)
    (loss : P (Tensor In DType) → B (Tensor In DType) → Build In DType (Tensor In DType #[]))
    (inputs : StepInputs P B slots (Tensor In DType))
  : Build In DType (StepOutputs P slots (Tensor In DType)) := do
  let lossValue ← loss inputs.params inputs.batch
  let grads ← grad lossValue inputs.params
  let (params, state) ← opt.updateTree inputs.params grads inputs.state
  pure { loss := lossValue, params, state }

end Glean.ML

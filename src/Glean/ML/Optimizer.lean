import Glean.Tensor.Basic
import Glean.Tensor.Grad
import Glean.ML.Pytree
import Glean.ML.Program

namespace Glean.ML.Optimizer

open Glean.Tensor.Basic Glean.Tensor.Grad Glean.ML.Pytree Glean.ML.Program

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

/-- A per-leaf update rule, built from graph ops so it runs wherever the gradient runs. -/
structure Optimizer (DType : Type) [Datatype DType] (slots : Nat) where
  update
      {shape : Shape}
      (param grad : Tensor DType shape)
      (state : Vector (Tensor DType shape) slots)
    : Tensor DType shape × Vector (Tensor DType shape) slots

def sgd {DType : Type} [Datatype DType] (rate : DType) : Optimizer DType 0 where
  update param grad _ := (param - Tensor.fill _ rate * grad, #v[])

def momentum {DType : Type} [Datatype DType] (rate decay : DType) : Optimizer DType 1 where
  update param grad state :=
    let velocity := Tensor.fill _ decay * state[0] + grad
    (param - Tensor.fill _ rate * velocity, #v[velocity])

private def Optimizer.updateTree
    {DType : Type}
    [Datatype DType]
    {slots : Nat}
    {P : (Shape → Type) → Type}
    [Pytree P]
    (opt : Optimizer DType slots)
    (params grads : P (Tensor DType))
    (state : Slots slots P (Tensor DType))
  : P (Tensor DType) × Slots slots P (Tensor DType) :=
  let pairs := Pytree.zipWith (fun _ param grad => (param, grad)) params grads
  let updated := Pytree.zipWith (P := P)
    (fun _ pair state => opt.update pair.1 pair.2 state) pairs state
  (Pytree.map (fun _ leaf => leaf.1) updated, Pytree.map (P := P) (fun _ leaf => leaf.2) updated)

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

/-- Stage `loss`, its gradient, and one update of every parameter as a single program. -/
def trainStep
    {DType : Type}
    [Datatype DType]
    {slots : Nat}
    {P B : (Shape → Type) → Type}
    [Pytree P]
    [Pytree B]
    (opt : Optimizer DType slots)
    (loss : P (Tensor DType) → B (Tensor DType) → Tensor DType #[])
  : Except String (Program DType (StepInputs P B slots) (StepOutputs P slots)) := do
  let ids : StepInputs P B slots InputId := numberInputs
  let inputs : StepInputs P B slots (Tensor DType) := inputTensors ids
  let lossTensor := loss inputs.params inputs.batch
  let gradMap ← grad lossTensor
  let grads ← Pytree.mapM (fun shape id => gradFor gradMap shape id) ids.params
  let (params, state) := opt.updateTree inputs.params grads inputs.state
  pure { inputIds := ids, outputs := { loss := lossTensor, params, state } }

--
-- Checks
--

private structure Quadratic (F : Shape → Type) where
  weight : F #[2]
deriving Pytree

private def quadraticStep
    {slots : Nat}
    (opt : Optimizer Float32 slots)
    (state : Slots slots Quadratic (Value Float32))
  : Option (Array Float32) :=
  let loss (params target : Quadratic (Tensor Float32)) :=
    let diff := params.weight - target.weight
    (diff * diff).sum
  let result : Except String (Array Float32) := do
    let program ← trainStep opt loss
    let out ← program.run
      { params := ⟨⟨#[3, -1], rfl⟩⟩, state, batch := ⟨⟨#[1, 1], rfl⟩⟩ }
    pure out.params.weight.toArray
  result.toOption

-- loss = Σ (w - t)², so the gradient at w = (3, -1), t = (1, 1) is (4, -4):
#guard quadraticStep (sgd 0.25) Slots.zeros == some #[2, 0]
-- velocity (2, 0) becomes 0.5 · (2, 0) + (4, -4) = (5, -4):
#guard quadraticStep (momentum 0.25 0.5) (Quadratic.mk #v[⟨#[2, 0], rfl⟩]) == some #[1.75, 0]

end Glean.ML.Optimizer

import Glean.Tensor
import Glean.Transforms
import Glean.Backends.Dense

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

/-- A per-leaf update rule, written once for every backend. -/
structure Optimizer (DType : Type) (slots : Nat) where
  update
      {S : Shape → Type}
      {M : Type → Type}
      [Backend S DType M]
      {shape : Shape}
      (param grad : Tensor S shape)
      (state : Vector (Tensor S shape) slots)
    : Backend.Run S (Tensor S shape × Vector (Tensor S shape) slots)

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
    {S : Shape → Type}
    {DType : Type}
    {M : Type → Type}
    [Backend S DType M]
    {slots : Nat}
    {P : (Shape → Type) → Type}
    [Pytree P]
    (opt : Optimizer DType slots)
    (params grads : P (Tensor S))
    (state : Slots slots P (Tensor S))
  : Backend.Run S (P (Tensor S) × Slots slots P (Tensor S)) := do
  let pairs := Pytree.zipWith (fun _ param grad => (param, grad)) params grads
  let updated ← Pytree.zipWithM (P := P)
    (fun _ pair state => opt.update pair.1 pair.2 state) pairs state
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

/--
`loss` on one batch, its gradient, and one update of every parameter. Called on a backend's
buffers it runs eagerly; given to `Program.stage` it traces a program that does the same.
-/
def Optimizer.step
    {S : Shape → Type}
    {DType : Type}
    {M : Type → Type}
    [Backend S DType M]
    [Datatype DType]
    {slots : Nat}
    {P B : (Shape → Type) → Type}
    [Pytree P]
    [Pytree B]
    (opt : Optimizer DType slots)
    (loss : Loss DType P B)
    (inputs : StepInputs P B slots S)
  : Backend.Run S (StepOutputs P slots (Tensor S)) := do
  let (lossValue, grads) ← valueAndGrad loss inputs.params inputs.batch
  let (params, state) ←
    opt.updateTree (Pytree.tensors inputs.params) grads (Pytree.tensors inputs.state)
  pure { loss := lossValue, params, state }

--
-- Checks
--

private structure Quadratic (F : Shape → Type) where
  weight : F #[2]
deriving Pytree

private def quadraticLoss
    {S : Shape → Type}
    {M : Type → Type}
    [Backend S Float32 M]
    (params target : Quadratic (Tensor S))
  : Backend.Run S (Tensor S #[]) := do
  let diff ← params.weight - target.weight
  (← diff * diff).sum

/-- The weight after one step, eagerly and by replaying the traced step; `none` unless equal. -/
private def quadraticStep
    {slots : Nat}
    (opt : Optimizer Float32 slots)
    (state : Slots slots Quadratic (Value Float32))
  : Option (Array Float32) :=
  let inputs : StepInputs Quadratic Quadratic slots (Value Float32) :=
    { params := ⟨⟨#[3, -1], rfl⟩⟩, state, batch := ⟨⟨#[1, 1], rfl⟩⟩ }
  let result : Except String (Array Float32) := do
    let eager := (← (opt.step quadraticLoss inputs).run' ()).params.weight.value.toArray
    let program ← Program.stage (opt.step quadraticLoss)
    let lazy := (← (program.run inputs).run' ()).params.weight.value.toArray
    if eager == lazy then pure eager else throw "eager and lazy steps differ"
  result.toOption

-- loss = Σ (w - t)², so the gradient at w = (3, -1), t = (1, 1) is (4, -4):
#guard quadraticStep (sgd 0.25) Slots.zeros == some #[2, 0]
-- velocity (2, 0) becomes 0.5 · (2, 0) + (4, -4) = (5, -4):
#guard quadraticStep (momentum 0.25 0.5) (Quadratic.mk #v[⟨#[2, 0], rfl⟩]) == some #[1.75, 0]

end Glean.ML

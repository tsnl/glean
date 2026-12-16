import Glean.Tensor
import Glean.Transforms
import Glean.Lower
import Glean.ML

namespace Glean.Checks

open Glean.Tensor Glean.Transforms Glean.Lower Glean.ML

--
-- Staging and interpretation helper
--

private structure Leaf (shape : Shape) (F : Shape → Type) where
  leaf : F shape
deriving Pytree

private structure Pair (s t : Shape) (F : Shape → Type) where
  first : F s
  second : F t
deriving Pytree

private def eval
    {DType : Type}
    [Datatype DType]
    {I O : (Shape → Type) → Type}
    [Pytree I]
    [Pytree O]
    (f : I (Tensor (Pytree.Pos I) DType) →
      Build (Pytree.Pos I) DType (O (Tensor (Pytree.Pos I) DType)))
    (inputs : I (Value DType))
  : Option (O fun _ => Array DType) :=
  let result : Except String (O fun _ => Array DType) := do
    let program ← Program.stage f
    let out ← Interp.run program inputs
    pure (Pytree.map (fun _ v => v.toArray) out)
  result.toOption

--
-- Operations
--

private def reluBias
    {In : Shape → Type}
    (inputs : Pair #[2, 2] #[2] (Tensor In Int))
  : Build In Int (Tensor In Int #[2, 2]) := do
  let b : Tensor In Int #[2, 2] := inputs.second.broadcast #[2]
  (← inputs.first + b).relu

private def reluBiasInputs : Pair #[2, 2] #[2] (Value Int) :=
  ⟨⟨#[1, -3, 2, 0], rfl⟩, ⟨#[-1, 2], rfl⟩⟩

#guard (eval (O := Leaf _) (fun inputs => do pure ⟨← reluBias inputs⟩) reluBiasInputs).map
  (·.leaf) == some #[0, 0, 1, 2]
#guard (eval (O := Leaf (Shape.swapAxes #[2, 2] 0 1))
  (fun inputs => do pure ⟨(← reluBias inputs).swapAxes 0 1⟩) reluBiasInputs).map
  (·.leaf) == some #[0, 1, 0, 2]

/-- Reducing `max` over an empty axis fails, unless lowering prunes it as undemanded. -/
private def failingMax {In : Shape → Type}
  : Build In Int (Tensor In Int (Shape.eraseAxis #[0] 0)) := do
  let empty : Tensor In Int #[0] ← Tensor.literal ⟨#[], rfl⟩
  empty.reduce .max 0

#guard (eval (O := Leaf _) (fun _ => do pure ⟨← failingMax⟩) reluBiasInputs).isNone
#guard (eval (O := Leaf #[2, 2]) (fun inputs => do
    let _ ← failingMax
    pure ⟨← reluBias inputs⟩) reluBiasInputs).map (·.leaf) == some #[0, 0, 1, 2]

private def matmulLeaf
    {DType : Type}
    {m k n : Nat}
    {In : Shape → Type}
    (inputs : Pair #[m, k] #[k, n] (Tensor In DType))
  : Build In DType (Leaf #[m, n] (Tensor In DType)) := do
  pure ⟨← matmul inputs.first inputs.second⟩

#guard (eval matmulLeaf (⟨⟨#[1, 2, 3, 4], rfl⟩, ⟨#[5, 6, 7, 8], rfl⟩⟩
  : Pair #[2, 2] #[2, 2] (Value Int))).map (·.leaf) == some #[19, 22, 43, 50]
#guard (eval matmulLeaf (⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩
  : Pair #[1, 2] #[2, 2] (Value Float32))).map (·.leaf) == some #[4.0, 6.0]
#guard (eval (O := Leaf (#[2] ++ #[1, 1]))
  (fun (inputs : Pair (#[2] ++ #[1, 2]) (#[2] ++ #[2, 1]) _) => do
    pure ⟨← bmatmul inputs.first inputs.second⟩)
  (⟨⟨#[1, 2, 5, 6], rfl⟩, ⟨#[3, 4, 7, 8], rfl⟩⟩ : Pair _ _ (Value Int))).map (·.leaf) ==
  some #[11, 83]

--
-- Gradients
--

private structure Args (P C : (Shape → Type) → Type) (F : Shape → Type) where
  params : P F
  consts : C F
deriving Pytree

private structure Solution (P : (Shape → Type) → Type) (F : Shape → Type) where
  loss : F #[]
  grads : P F
deriving Pytree

private def solve
    {DType : Type}
    [Datatype DType]
    {P C : (Shape → Type) → Type}
    [Pytree P]
    [Pytree C]
    (f : P (Tensor (Pytree.Pos (Args P C)) DType) →
      C (Tensor (Pytree.Pos (Args P C)) DType) →
      Build (Pytree.Pos (Args P C)) DType (Tensor (Pytree.Pos (Args P C)) DType #[]))
    (args : Args P C (Tensor (Pytree.Pos (Args P C)) DType))
  : Build (Pytree.Pos (Args P C)) DType (Solution P (Tensor (Pytree.Pos (Args P C)) DType)) := do
  let loss ← f args.params args.consts
  let grads ← grad loss args.params
  pure { loss, grads }

-- Encoder -> projection -> output -> SSE loss, differentiated with respect to everything but `y`.
private structure Mlp (F : Shape → Type) where
  x : F #[2, 2]
  wEnc : F #[2, 2]
  bEnc : F #[2]
  wProj : F #[2, 2]
  wOut : F #[2, 1]
  bOut : F #[1]
deriving Pytree

private def mlpLoss
    {In : Shape → Type}
    (m : Mlp (Tensor In Int))
    (y : Leaf #[2, 1] (Tensor In Int))
  : Build In Int (Tensor In Int #[]) := do
  let bEnc : Tensor In Int #[2, 2] := m.bEnc.broadcast #[2]
  let enc ← (← (← matmul m.x m.wEnc) + bEnc).relu
  let proj ← matmul enc m.wProj
  let bOut : Tensor In Int #[2, 1] := m.bOut.broadcast #[2]
  let diff ← (← (← matmul proj m.wOut) + bOut) - y.leaf
  (← diff * diff).sum

private def mlp : Option (Solution Mlp fun _ => Array Int) :=
  eval (solve mlpLoss) {
    params := {
      x := ⟨#[1, 1, 0, -1], rfl⟩
      wEnc := ⟨#[1, -1, 2, 1], rfl⟩
      bEnc := ⟨#[0, -2], rfl⟩
      wProj := ⟨#[1, 1, 0, 2], rfl⟩
      wOut := ⟨#[3, -1], rfl⟩
      bOut := ⟨#[1], rfl⟩ }
    consts := ⟨⟨#[4, 0], rfl⟩⟩ }

#guard mlp.map (·.loss) == some #[10]
#guard mlp.map (·.grads.x) == some #[12, 24, 0, 0]
#guard mlp.map (·.grads.wEnc) == some #[12, 0, 12, 0]
#guard mlp.map (·.grads.bEnc) == some #[12, 0]
#guard mlp.map (·.grads.wProj) == some #[54, -18, 0, 0]
#guard mlp.map (·.grads.wOut) == some #[18, 18]
#guard mlp.map (·.grads.bOut) == some #[8]

-- A parameter used twice, and one the loss ignores: loss = sum(x * x + x * c)
private def sharedLoss
    {In : Shape → Type}
    (params : Pair #[2] #[2] (Tensor In Int))
    (c : Leaf #[2] (Tensor In Int))
  : Build In Int (Tensor In Int #[]) := do
  let x := params.first
  (← (← x * x) + (← x * c.leaf)).sum

private def shared : Option (Solution (Pair #[2] #[2]) fun _ => Array Int) :=
  eval (solve sharedLoss)
    { params := ⟨⟨#[3, -2], rfl⟩, ⟨#[5, 5], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

#guard shared.map (·.grads.first) == some #[7, -3]
#guard shared.map (·.grads.second) == some #[0, 0]

-- loss = sum((a @ b) * c), with c all ones
private def matmulLoss
    {In : Shape → Type}
    (params : Pair #[1, 2] #[2, 2] (Tensor In Float32))
    (c : Leaf #[1, 2] (Tensor In Float32))
  : Build In Float32 (Tensor In Float32 #[]) := do
  (← (← matmul params.first params.second) * c.leaf).sum

private def matmulGrads : Option (Solution (Pair #[1, 2] #[2, 2]) fun _ => Array Float32) :=
  eval (solve matmulLoss)
    { params := ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

#guard matmulGrads.map (·.grads.first) == some #[2.0, 3.5]
#guard matmulGrads.map (·.grads.second) == some #[1.5, 1.5, 2.0, 2.0]

-- Empty tensor gradient (contiguous pitch has a zero before a size-0 axis).
private def emptyLoss
    {In : Shape → Type}
    (x : Leaf #[3, 0] (Tensor In Int))
    (_ : Leaf #[] (Tensor In Int))
  : Build In Int (Tensor In Int #[]) :=
  x.leaf.sum

#guard (eval (solve emptyLoss) { params := ⟨⟨#[], rfl⟩⟩, consts := ⟨⟨#[0], rfl⟩⟩ }).map
  (fun s => (s.loss, s.grads.leaf)) == some (#[0], #[])

--
-- Optimizers
--

private structure Quadratic (F : Shape → Type) where
  weight : F #[2]
deriving Pytree

private def quadraticLoss
    {In : Shape → Type}
    (params target : Quadratic (Tensor In Float32))
  : Build In Float32 (Tensor In Float32 #[]) :=
  sumSquaredError params.weight target.weight

private def quadraticStep
    {slots : Nat}
    (opt : Optimizer Float32 slots)
    (state : Slots slots Quadratic (Value Float32))
  : Option (Array Float32) :=
  let inputs : StepInputs Quadratic Quadratic slots (Value Float32) :=
    { params := ⟨⟨#[3, -1], rfl⟩⟩, state, batch := ⟨⟨#[1, 1], rfl⟩⟩ }
  (eval (opt.step quadraticLoss) inputs).map (·.params.weight)

-- loss = Σ (w - t)², so the gradient at w = (3, -1), t = (1, 1) is (4, -4):
#guard quadraticStep (sgd 0.25) Slots.zeros == some #[2, 0]
-- velocity (2, 0) becomes 0.5 · (2, 0) + (4, -4) = (5, -4):
#guard quadraticStep (momentum 0.25 0.5) (Quadratic.mk #v[⟨#[2, 0], rfl⟩]) == some #[1.75, 0]

end Glean.Checks

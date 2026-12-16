import Glean.Tensor
import Glean.Backends
import Glean.Transforms

namespace Glean.Checks

open Glean.Tensor Glean.Backends Glean.Transforms

--
-- Eager and lazy agreement
--

private structure Leaf (shape : Shape) (F : Shape → Type) where
  leaf : F shape
deriving Pytree

private structure Pair (s t : Shape) (F : Shape → Type) where
  first : F s
  second : F t
deriving Pytree

/-- `f inputs` eagerly, and by replaying `f`'s trace; `none` unless both succeed and agree. -/
private def bothWays
    {DType : Type}
    [Datatype DType]
    [BEq DType]
    {I O : (Shape → Type) → Type}
    [Pytree I]
    [Pytree O]
    (f :
      {S : Shape → Type} → {M : Type → Type} → [Backend S DType M] →
        I S → Backend.Run S (O (Tensor S)))
    (inputs : I (Value DType))
  : Option (O fun _ => Array DType) :=
  let arrays (out : O (Tensor (Value DType))) : O fun _ => Array DType :=
    Pytree.map (fun _ t => t.value.toArray) out
  let leaves (out : O fun _ => Array DType) : List (Array DType) :=
    let collect : StateM (List (Array DType)) (O fun _ => Unit) :=
      Pytree.mapM (fun _ leaf => modify (leaf :: ·)) out
    (Id.run (collect.run [])).2
  let result : Except String (O fun _ => Array DType) := do
    let eager := arrays (← (f inputs).run' ())
    let program ← Program.stage f
    let lazy := arrays (← (program.run inputs).run' ())
    if leaves eager == leaves lazy then pure eager else throw "eager and lazy results differ"
  result.toOption

--
-- Operations
--

private def reluBias
    {S : Shape → Type}
    {M : Type → Type}
    [Backend S Int M]
    (inputs : Pair #[2, 2] #[2] S)
  : Backend.Run S (Tensor S #[2, 2]) := do
  let b : Tensor S #[2, 2] := (Tensor.ofStorage inputs.second).broadcast #[2]
  let x : Tensor S #[2, 2] := .ofStorage inputs.first
  (← x + b).relu

private def reluBiasInputs : Pair #[2, 2] #[2] (Value Int) :=
  ⟨⟨#[1, -3, 2, 0], rfl⟩, ⟨#[-1, 2], rfl⟩⟩

#guard (bothWays (O := Leaf _) (fun inputs => do pure ⟨← reluBias inputs⟩) reluBiasInputs).map
  (·.leaf) == some #[0, 0, 1, 2]
#guard (bothWays (O := Leaf (Shape.swapAxes #[2, 2] 0 1))
  (fun inputs => do pure ⟨(← reluBias inputs).swapAxes 0 1⟩) reluBiasInputs).map
  (·.leaf) == some #[0, 1, 0, 2]

/-- Reducing `max` over an empty axis fails, but lazily only if something demands it. -/
private def failingMax
    {S : Shape → Type}
    {M : Type → Type}
    [Backend S Int M]
  : Backend.Run S (Tensor S (Shape.eraseAxis #[0] 0)) := do
  let empty : Tensor S #[0] ← Tensor.literal ⟨#[], rfl⟩
  empty.reduce .max 0

#guard (bothWays (O := Leaf _) (fun _ => do pure ⟨← failingMax⟩) reluBiasInputs).isNone
#guard
  let unused : Except String (Array Int) := do
    let program ← Program.stage (O := Leaf #[2, 2]) fun inputs => do
      let _ ← failingMax (S := Staged (Pair #[2, 2] #[2]) Int)
      pure ⟨← reluBias inputs⟩
    pure (← (program.run reluBiasInputs).run' ()).leaf.value.toArray
  unused.toOption == some #[0, 0, 1, 2]

private def matmulLeaf
    {DType : Type}
    {m k n : Nat}
    {S : Shape → Type}
    {M : Type → Type}
    [Backend S DType M]
    (inputs : Pair #[m, k] #[k, n] S)
  : Backend.Run S (Leaf #[m, n] (Tensor S)) := do
  pure ⟨← matmul (.ofStorage inputs.first) (.ofStorage inputs.second)⟩

#guard (bothWays matmulLeaf (⟨⟨#[1, 2, 3, 4], rfl⟩, ⟨#[5, 6, 7, 8], rfl⟩⟩
  : Pair #[2, 2] #[2, 2] (Value Int))).map (·.leaf) == some #[19, 22, 43, 50]
#guard (bothWays matmulLeaf (⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩
  : Pair #[1, 2] #[2, 2] (Value Float32))).map (·.leaf) == some #[4.0, 6.0]
#guard (bothWays (O := Leaf (#[2] ++ #[1, 1]))
  (fun (inputs : Pair (#[2] ++ #[1, 2]) (#[2] ++ #[2, 1]) _) => do
    pure ⟨← bmatmul (.ofStorage inputs.first) (.ofStorage inputs.second)⟩)
  (⟨⟨#[1, 2, 5, 6], rfl⟩, ⟨#[3, 4, 7, 8], rfl⟩⟩ : Pair _ _ (Value Int))).map (·.leaf) ==
  some #[11, 83]

--
-- Gradients
--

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
    (f : Loss DType P C)
    {S : Shape → Type}
    {M : Type → Type}
    [Backend S DType M]
    (args : Args P C S)
  : Backend.Run S (Solution P (Tensor S)) := do
  let (loss, grads) ← valueAndGrad f args.params args.consts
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
    {S : Shape → Type}
    {M : Type → Type}
    [Backend S Int M]
    (m : Mlp (Tensor S))
    (y : Leaf #[2, 1] (Tensor S))
  : Backend.Run S (Tensor S #[]) := do
  let bEnc : Tensor S #[2, 2] := m.bEnc.broadcast #[2]
  let enc ← (← (← matmul m.x m.wEnc) + bEnc).relu
  let proj ← matmul enc m.wProj
  let bOut : Tensor S #[2, 1] := m.bOut.broadcast #[2]
  let diff ← (← (← matmul proj m.wOut) + bOut) - y.leaf
  (← diff * diff).sum

private def mlp : Option (Solution Mlp fun _ => Array Int) :=
  bothWays (solve mlpLoss) {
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
    {S : Shape → Type}
    {M : Type → Type}
    [Backend S Int M]
    (params : Pair #[2] #[2] (Tensor S))
    (c : Leaf #[2] (Tensor S))
  : Backend.Run S (Tensor S #[]) := do
  let x := params.first
  (← (← x * x) + (← x * c.leaf)).sum

private def shared : Option (Solution (Pair #[2] #[2]) fun _ => Array Int) :=
  bothWays (solve sharedLoss)
    { params := ⟨⟨#[3, -2], rfl⟩, ⟨#[5, 5], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

#guard shared.map (·.grads.first) == some #[7, -3]
#guard shared.map (·.grads.second) == some #[0, 0]

-- loss = sum((a @ b) * c), with c all ones
private def matmulLoss
    {S : Shape → Type}
    {M : Type → Type}
    [Backend S Float32 M]
    (params : Pair #[1, 2] #[2, 2] (Tensor S))
    (c : Leaf #[1, 2] (Tensor S))
  : Backend.Run S (Tensor S #[]) := do
  (← (← matmul params.first params.second) * c.leaf).sum

private def matmulGrads : Option (Solution (Pair #[1, 2] #[2, 2]) fun _ => Array Float32) :=
  bothWays (solve matmulLoss)
    { params := ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

#guard matmulGrads.map (·.grads.first) == some #[2.0, 3.5]
#guard matmulGrads.map (·.grads.second) == some #[1.5, 1.5, 2.0, 2.0]

end Glean.Checks

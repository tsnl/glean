import Glean.Tensor.Basic
import Glean.Tensor.Eval

namespace Glean.Tensor.Matmul

open Glean.Tensor.Basic Glean.Tensor.Eval Glean.Tensor.Perm

--
-- Batch-matrix permutation helpers
--

private def permA (batch : Shape) (m k n : Nat) : Perm (#[n] ++ (batch ++ #[m, k])).size :=
  let r := batch.size
  Vector.ofFn fun i =>
    if _h : i.val < r then ⟨i.val + 1, by simp; omega⟩
    else if i.val == r then ⟨r + 1, by simp; omega⟩
    else if i.val == r + 1 then ⟨0, by simp; omega⟩
    else ⟨r + 2, by simp; omega⟩

private def permB (batch : Shape) (m k n : Nat) : Perm (#[m] ++ (batch ++ #[k, n])).size :=
  let r := batch.size
  Vector.ofFn fun i =>
    if _h : i.val < r then ⟨i.val + 1, by simp; omega⟩
    else if i.val == r then ⟨0, by simp; omega⟩
    else if i.val == r + 1 then ⟨r + 2, by simp; omega⟩
    else ⟨r + 1, by simp; omega⟩

private theorem shape_a_eq (batch : Shape) (m k n : Nat) :
    Shape.permute (#[n] ++ (batch ++ #[m, k])) (permA batch m k n) = batch ++ #[m, n, k] := by
  apply Array.ext
  · simp [Shape.permute]; omega
  · intro i hi₁ hi₂
    simp only [Shape.permute, Array.getElem_ofFn, permA]
    by_cases h1 : i < batch.size
    · simp [h1, Array.getElem_append_right, Array.getElem_append_left]
    · by_cases h2 : i = batch.size
      · subst h2; simp [h1, Array.getElem_append_right]
      · by_cases h3 : i = batch.size + 1
        · subst h3; simp [h1, Array.getElem_append_right]
        · have h4 : i = batch.size + 2 := by simp at hi₂; omega
          subst h4; simp [h1, Array.getElem_append_right]

private theorem shape_b_eq (batch : Shape) (m k n : Nat) :
    Shape.permute (#[m] ++ (batch ++ #[k, n])) (permB batch m k n) = batch ++ #[m, n, k] := by
  apply Array.ext
  · simp [Shape.permute]; omega
  · intro i hi₁ hi₂
    simp only [Shape.permute, Array.getElem_ofFn, permB]
    by_cases h1 : i < batch.size
    · simp [h1, Array.getElem_append_right, Array.getElem_append_left]
    · by_cases h2 : i = batch.size
      · subst h2; simp [h1, Array.getElem_append_right]
      · by_cases h3 : i = batch.size + 1
        · subst h3; simp [h1, Array.getElem_append_right]
        · have h4 : i = batch.size + 2 := by simp at hi₂; omega
          subst h4; simp [h1, Array.getElem_append_right]

private theorem shape_erase_last (batch : Shape) (m n k : Nat) :
    Shape.eraseAxis (batch ++ #[m, n, k]) ⟨batch.size + 2, by simp⟩ = batch ++ #[m, n] := by
  apply Array.ext
  · simp [Shape.eraseAxis]
  · intro i hi₁ hi₂
    simp only [Shape.eraseAxis]
    rw [Array.getElem_eraseIdx]
    have hlt : i < batch.size + 2 := by simp at hi₂; omega
    simp only [hlt]
    by_cases h1 : i < batch.size
    · simp [Array.getElem_append_left, h1]
    · by_cases h2 : i = batch.size
      · subst h2; simp [Array.getElem_append_right]
      · have h3 : i = batch.size + 1 := by omega
        subst h3; simp [Array.getElem_append_right]

--
-- Matrix multiplication
--

/-- Batched matrix multiplication over arbitrary leading `batch` dimensions. -/
def bmatmul
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {batch : Shape}
    {m k n : Nat}
    (a : Tensor DType (batch ++ #[m, k]))
    (b : Tensor DType (batch ++ #[k, n]))
  : Build In DType (Tensor DType (batch ++ #[m, n])) := do
  let a' : Tensor DType (batch ++ #[m, n, k]) :=
    shape_a_eq batch m k n ▸ (a.broadcast #[n]).permute (permA batch m k n)
  let b' : Tensor DType (batch ++ #[m, n, k]) :=
    shape_b_eq batch m k n ▸ (b.broadcast #[m]).permute (permB batch m k n)
  let products ← a'.mul b'
  let sums ← products.reduce .add ⟨batch.size + 2, by simp⟩
  pure (shape_erase_last batch m n k ▸ sums)

/-- 2D matrix multiplication as a special case of `bmatmul` with empty batch shape. -/
def matmul
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {m k n : Nat}
    (a : Tensor DType #[m, k])
    (b : Tensor DType #[k, n])
  : Build In DType (Tensor DType #[m, n]) := do
  let product ← bmatmul (batch := #[])
    ((by simp : #[m, k] = #[] ++ #[m, k]) ▸ a)
    ((by simp : #[k, n] = #[] ++ #[k, n]) ▸ b)
  pure ((by simp : #[] ++ #[m, n] = #[m, n]) ▸ product)

--
-- Checks
--

private def evalArray
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (env : {shape : Shape} → In shape → Value DType shape)
    (build : Build In DType (Tensor DType shape))
  : Option (Array DType) :=
  let result : Except String (Array DType) := do
    let (out, graph) ← build.run { nodes := #[] }
    let values ← eval graph env [out.id]
    let value ← values.read out
    pure value.toArray
  result.toOption

private inductive Operands (shapeA shapeB : Shape) : Shape → Type where
  | a : Operands shapeA shapeB shapeA
  | b : Operands shapeA shapeB shapeB

private def operandsEnv
    {DType : Type}
    [Datatype DType]
    {shapeA shapeB : Shape}
    (a : Value DType shapeA)
    (b : Value DType shapeB)
  : {shape : Shape} → Operands shapeA shapeB shape → Value DType shape
  | _, .a => a
  | _, .b => b

private def matmulInt : Option (Array Int) :=
  let a : Value Int #[2, 2] := ⟨#[1, 2, 3, 4], rfl⟩
  let b : Value Int #[2, 2] := ⟨#[5, 6, 7, 8], rfl⟩
  evalArray (operandsEnv a b) do matmul (← emit (.input .a)) (← emit (.input .b))

private def bmatmulInt : Option (Array Int) :=
  let a : Value Int #[2, 1, 2] := ⟨#[1, 2, 5, 6], rfl⟩
  let b : Value Int #[2, 2, 1] := ⟨#[3, 4, 7, 8], rfl⟩
  evalArray (operandsEnv a b) do
    bmatmul (batch := #[2]) (← emit (.input .a)) (← emit (.input .b))

private def matmulF32 : Option (Array Float32) :=
  let a : Value Float32 #[1, 2] := ⟨#[1.5, 2.0], rfl⟩
  let b : Value Float32 #[2, 2] := ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩
  evalArray (operandsEnv a b) do matmul (← emit (.input .a)) (← emit (.input .b))

#guard matmulInt == some #[19, 22, 43, 50]
#guard bmatmulInt == some #[11, 83]
#guard matmulF32 == some #[4.0, 6.0]

end Glean.Tensor.Matmul

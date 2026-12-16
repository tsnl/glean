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
    {DType : Type}
    [Datatype DType]
    {batch : Shape}
    {m k n : Nat}
    (a : Tensor DType (batch ++ #[m, k]))
    (b : Tensor DType (batch ++ #[k, n]))
  : Tensor DType (batch ++ #[m, n]) :=
  let a' : Tensor DType (batch ++ #[m, n, k]) :=
    shape_a_eq batch m k n ▸ (a.broadcast #[n]).permute (permA batch m k n)
  let b' : Tensor DType (batch ++ #[m, n, k]) :=
    shape_b_eq batch m k n ▸ (b.broadcast #[m]).permute (permB batch m k n)
  let prod : Node DType (batch ++ #[m, n, k]) := .elementwise .mul fun
    | ⟨0, _⟩ => a'
    | ⟨1, _⟩ => b'
  shape_erase_last batch m n k ▸
    .ofNode (.reduce (.ofNode prod) .add ⟨batch.size + 2, by simp⟩)

/-- 2D matrix multiplication as a special case of `bmatmul` with empty batch shape. -/
def matmul
    {DType : Type}
    [Datatype DType]
    {m k n : Nat}
    (a : Tensor DType #[m, k])
    (b : Tensor DType #[k, n])
  : Tensor DType #[m, n] :=
  (by simp : #[] ++ #[m, n] = #[m, n]) ▸
    bmatmul (batch := #[])
      ((by simp : #[m, k] = #[] ++ #[m, k]) ▸ a)
      ((by simp : #[k, n] = #[] ++ #[k, n]) ▸ b)

--
-- Checks
--

private def evalArray
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (env : Env DType)
    (t : Tensor DType shape)
  : Option (Array DType) :=
  (eval env t).toOption.map (·.toArray)

private def matmulInt : Tensor Int #[2, 2] :=
  matmul (.input #[2, 2] 0) (.input #[2, 2] 1)

private def envMatmulInt : Env Int :=
  Std.HashMap.ofList [(0, #[1, 2, 3, 4]), (1, #[5, 6, 7, 8])]

#guard evalArray envMatmulInt matmulInt == some #[19, 22, 43, 50]

private def bmatmulInt : Tensor Int #[2, 1, 1] :=
  bmatmul (batch := #[2]) (.input #[2, 1, 2] 0) (.input #[2, 2, 1] 1)

private def envBmatmulInt : Env Int :=
  Std.HashMap.ofList [(0, #[1, 2, 5, 6]), (1, #[3, 4, 7, 8])]

#guard evalArray envBmatmulInt bmatmulInt == some #[11, 83]

private def matmulF32 : Tensor Float32 #[1, 2] :=
  matmul (.input #[1, 2] 0) (.input #[2, 2] 1)

private def envMatmulF32 : Env Float32 :=
  Std.HashMap.ofList [(0, #[1.5, 2.0]), (1, #[2.0, 0.0, 0.5, 3.0])]

#guard evalArray envMatmulF32 matmulF32 == some #[4.0, 6.0]

end Glean.Tensor.Matmul

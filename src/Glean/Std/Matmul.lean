import Glean.Basic

namespace Glean.Std

--
-- Batch-matrix permutation helpers
--

private def permA (batch : Shape) (m k n : Nat) : Perm (#[n] ++ (batch ++ #[m, k])).size where
  axes := Vector.ofFn fun i =>
    if _h : i.val < batch.size then ⟨i.val + 1, by simp; omega⟩
    else if i.val == batch.size then ⟨batch.size + 1, by simp; omega⟩
    else if i.val == batch.size + 1 then ⟨0, by simp⟩
    else ⟨batch.size + 2, by simp⟩
  inv := Vector.ofFn fun i =>
    if i.val == 0 then ⟨batch.size + 1, by simp; omega⟩
    else if _h : i.val ≤ batch.size then ⟨i.val - 1, by simp; omega⟩
    else if i.val == batch.size + 1 then ⟨batch.size, by simp; omega⟩
    else ⟨batch.size + 2, by simp⟩
  inverts i := by
    have size : i.val < batch.size + 3 := by have := i.isLt; simp at this; omega
    simp only [Fin.getElem_fin, Vector.getElem_ofFn]
    grind

private def permB (batch : Shape) (m k n : Nat) : Perm (#[m] ++ (batch ++ #[k, n])).size where
  axes := Vector.ofFn fun i =>
    if _h : i.val < batch.size then ⟨i.val + 1, by simp; omega⟩
    else if i.val == batch.size then ⟨0, by simp⟩
    else if i.val == batch.size + 1 then ⟨batch.size + 2, by simp⟩
    else ⟨batch.size + 1, by simp; omega⟩
  inv := Vector.ofFn fun i =>
    if i.val == 0 then ⟨batch.size, by simp; omega⟩
    else if _h : i.val ≤ batch.size then ⟨i.val - 1, by simp; omega⟩
    else if i.val == batch.size + 1 then ⟨batch.size + 2, by simp⟩
    else ⟨batch.size + 1, by simp; omega⟩
  inverts i := by
    have size : i.val < batch.size + 3 := by have := i.isLt; simp at this; omega
    simp only [Fin.getElem_fin, Vector.getElem_ofFn]
    grind

private theorem shape_a_eq (batch : Shape) (m k n : Nat) :
    Shape.permute (#[n] ++ (batch ++ #[m, k])) (permA batch m k n) = batch ++ #[m, n, k] := by
  apply Array.ext
  · simp [Shape.permute]; omega
  · intro i hi₁ hi₂
    simp only [Shape.permute, Array.getElem_ofFn, permA]
    by_cases h1 : i < batch.size
    · simp [h1, Array.getElem_append_right, Array.getElem_append_left]
    · by_cases h2 : i = batch.size
      · subst h2; simp [Array.getElem_append_right]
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
      · subst h2; simp [Array.getElem_append_right]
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
    {d : DType}
    {batch : Shape}
    {m k n : Nat}
    (a : Tensor d (batch ++ #[m, k]))
    (b : Tensor d (batch ++ #[k, n]))
  : Tensor d (batch ++ #[m, n]) :=
  let aAxes := ((View.id (batch ++ #[m, k])).broadcast #[n]).permute (permA batch m k n)
  let a' : Tensor d (batch ++ #[m, n, k]) := shape_a_eq batch m k n ▸ a.view aAxes
  let bAxes := ((View.id (batch ++ #[k, n])).broadcast #[m]).permute (permB batch m k n)
  let b' : Tensor d (batch ++ #[m, n, k]) := shape_b_eq batch m k n ▸ b.view bAxes
  shape_erase_last batch m n k ▸ (a' * b').reduce .add ⟨batch.size + 2, by simp⟩

/-- 2D matrix multiplication as a special case of `bmatmul` with empty batch shape. -/
def matmul
    {d : DType}
    {m k n : Nat}
    (a : Tensor d #[m, k])
    (b : Tensor d #[k, n])
  : Tensor d #[m, n] :=
  (by simp : #[] ++ #[m, n] = #[m, n]) ▸ bmatmul (batch := #[])
    ((by simp : #[m, k] = #[] ++ #[m, k]) ▸ a)
    ((by simp : #[k, n] = #[] ++ #[k, n]) ▸ b)

end Glean.Std

import Glean.Basic

namespace Glean.Std

--
-- Batch-matrix permutation helpers
--

private def permA (batch : Shape) (m k n : Nat) : Perm (#[n] ++ (batch ++ #[m, k])).size :=
  let r := batch.size
  Vector.ofFn fun i =>
    if _h : i.val < r then ⟨i.val + 1, by simp; omega⟩
    else if i.val == r then ⟨r + 1, by simp; omega⟩
    else if i.val == r + 1 then ⟨0, by simp⟩
    else ⟨r + 2, by simp; omega⟩

private def permB (batch : Shape) (m k n : Nat) : Perm (#[m] ++ (batch ++ #[k, n])).size :=
  let r := batch.size
  Vector.ofFn fun i =>
    if _h : i.val < r then ⟨i.val + 1, by simp; omega⟩
    else if i.val == r then ⟨0, by simp⟩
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
    {σ : Type}
    {d : DType}
    {batch : Shape}
    {m k n : Nat}
    (a : Tensor σ d (batch ++ #[m, k]))
    (b : Tensor σ d (batch ++ #[k, n]))
  : Stage σ (Tensor σ d (batch ++ #[m, n])) := do
  let aAxes := ((AxisMap.id (batch ++ #[m, k])).broadcast #[n]).permute (permA batch m k n)
  let a' : Tensor σ d (batch ++ #[m, n, k]) := shape_a_eq batch m k n ▸ (← a.view aAxes)
  let bAxes := ((AxisMap.id (batch ++ #[k, n])).broadcast #[m]).permute (permB batch m k n)
  let b' : Tensor σ d (batch ++ #[m, n, k]) := shape_b_eq batch m k n ▸ (← b.view bAxes)
  let sums ← (← a' * b').reduce .add ⟨batch.size + 2, by simp⟩
  pure (shape_erase_last batch m n k ▸ sums)

/-- 2D matrix multiplication as a special case of `bmatmul` with empty batch shape. -/
def matmul
    {σ : Type}
    {d : DType}
    {m k n : Nat}
    (a : Tensor σ d #[m, k])
    (b : Tensor σ d #[k, n])
  : Stage σ (Tensor σ d #[m, n]) := do
  let product ← bmatmul (batch := #[])
    ((by simp : #[m, k] = #[] ++ #[m, k]) ▸ a)
    ((by simp : #[k, n] = #[] ++ #[k, n]) ▸ b)
  pure ((by simp : #[] ++ #[m, n] = #[m, n]) ▸ product)

end Glean.Std

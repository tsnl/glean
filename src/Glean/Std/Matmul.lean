import Glean.Basic

namespace Glean.Std

variable {Γ : Context}

--
-- Matrix multiplication
--

private theorem shape_a_eq (batch : Shape) (m k n : Nat) :
    (batch ++ #[m, k]).insertAxis ⟨batch.size + 2, by simp⟩ n = batch ++ #[m, k, n] := by
  apply Array.ext
  · simp [Shape.insertAxis_eq]
  · intro i _ _
    simp only [Shape.insertAxis_eq, Array.getElem_insertIdx, Array.getElem_append]
    grind

private theorem shape_b_eq (batch : Shape) (m k n : Nat) :
    (batch ++ #[k, n]).insertAxis ⟨batch.size, by simp⟩ m = batch ++ #[m, k, n] := by
  apply Array.ext
  · simp [Shape.insertAxis_eq]
  · intro i _ _
    simp only [Shape.insertAxis_eq, Array.getElem_insertIdx, Array.getElem_append]
    grind

private theorem shape_erase_middle (batch : Shape) (m k n : Nat) :
    Shape.eraseAxis (batch ++ #[m, k, n]) ⟨batch.size + 1, by simp⟩ = batch ++ #[m, n] := by
  apply Array.ext
  · simp [Shape.eraseAxis_eq]
  · intro i _ _
    simp only [Shape.eraseAxis_eq, Array.getElem_eraseIdx, Array.getElem_append]
    grind

/-- Batched matrix multiplication over arbitrary leading `batch` dimensions. -/
def bmatmul
    {d : DType}
    {batch : Shape}
    {m k n : Nat}
    (a : Tensor Γ d (batch ++ #[m, k]))
    (b : Tensor Γ d (batch ++ #[k, n]))
  : Tensor Γ d (batch ++ #[m, n]) :=
  let a' : Tensor Γ d (batch ++ #[m, k, n]) := shape_a_eq batch m k n ▸ a.insertBroadcast _ n
  let b' : Tensor Γ d (batch ++ #[m, k, n]) := shape_b_eq batch m k n ▸ b.insertBroadcast _ m
  shape_erase_middle batch m k n ▸ (a' * b').reduce .add ⟨batch.size + 1, by simp⟩

/-- 2D matrix multiplication as a special case of `bmatmul` with empty batch shape. -/
def matmul
    {d : DType}
    {m k n : Nat}
    (a : Tensor Γ d #[m, k])
    (b : Tensor Γ d #[k, n])
  : Tensor Γ d #[m, n] :=
  (by simp : #[] ++ #[m, n] = #[m, n]) ▸ bmatmul (batch := #[])
    ((by simp : #[m, k] = #[] ++ #[m, k]) ▸ a)
    ((by simp : #[k, n] = #[] ++ #[k, n]) ▸ b)

end Glean.Std

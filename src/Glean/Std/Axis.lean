import Glean.Basic

namespace Glean.Std

variable {Γ : Context}

/-!
What reads or writes along one axis works on tensors of `shape.set axis.val n`: `shape`, but for
`n` elements along `axis`. Each step then says how many elements it leaves, and none needs a proof
about the other axes.
-/

--
-- Elements along an axis
--

private theorem set_self (shape : Shape) (axis : Fin shape.size)
  : shape.set axis.val shape[axis] = shape := by
  simp

/-- `t`, its shape written as `shape` with the elements it has along `axis`. -/
def Along.of {d : DType} {shape : Shape} (t : Tensor Γ d shape) (axis : Fin shape.size)
  : Tensor Γ d (shape.set axis.val shape[axis]) :=
  (set_self shape axis).symm ▸ t

/-- `t`, which has as many elements along `axis` as `shape` does, as a tensor of `shape`. -/
def Along.whole
    {d : DType}
    {shape : Shape}
    {axis : Fin shape.size}
    (t : Tensor Γ d (shape.set axis.val shape[axis]))
  : Tensor Γ d shape :=
  set_self shape axis ▸ t

/-- How many elements `Along.every` leaves along each axis. -/
private abbrev countsAlong (shape : Shape) (axis : Fin shape.size) (n count : Nat)
  : Vector Nat (shape.set axis.val n).size :=
  ⟨shape.set axis.val count, by simp⟩

/-- `slice` along `axis`, and all of any other. -/
private def slicesAlong
    {shape : Shape}
    {axis : Fin shape.size}
    {n count : Nat}
    (slice : Slice n count)
    (i : Fin (shape.set axis.val n).size)
  : Slice (shape.set axis.val n)[i] (countsAlong shape axis n count)[i] :=
  if same : axis.val = i.val then
    { slice with inRange := by simpa [Array.getElem_set, same] using slice.inRange }
  else
    { inRange := by simp [Array.getElem_set, same] }

/--
`count` elements of `t` along `axis`, from `start` and `step` apart: toward the first one, if `step`
is negative.
-/
def Along.every
    {d : DType}
    {shape : Shape}
    {axis : Fin shape.size}
    {n : Nat}
    (t : Tensor Γ d (shape.set axis.val n))
    (start count : Nat)
    (step : Int)
    (inRange : ∀ k < count, 0 ≤ start + step * k ∧ start + step * k < n := by omega)
  : Tensor Γ d (shape.set axis.val count) :=
  t.slice (countsAlong shape axis n count) (slicesAlong { start, step, inRange })

/--
`n` elements along `axis` that are 0 but for those of `t`, which are `step` apart from `start`:
the transpose of `every`.
-/
def Along.spread
    {d : DType}
    {shape : Shape}
    {axis : Fin shape.size}
    {count : Nat}
    (t : Tensor Γ d (shape.set axis.val count))
    (n start : Nat)
    (step : Int)
    (inRange : ∀ k < count, 0 ≤ start + step * k ∧ start + step * k < n := by omega)
  : Tensor Γ d (shape.set axis.val n) :=
  let slices := slicesAlong { start, step, inRange }
  t.scatterAdd ((View.id _).narrow (countsAlong shape axis n count) slices)
    ((View.InRange.id _).narrow _ slices)

/-- `1` at the first `count` of `n` elements along `axis`, and `0` at the rest. -/
def Along.leading
    {shape : Shape}
    (axis : Fin shape.size)
    (n count : Nat)
  : Tensor Γ .i32 (shape.set axis.val n) :=
  (coordinate _ ⟨axis.val, by simp⟩).lt (fill _ count.toInt32)

--
-- Shift
--

/--
`t` moved `count` elements toward the end of `axis`: each element is the one `count` before it,
and `start` where there is none.
-/
def _root_.Glean.Tensor.shift
    {d : DType}
    {shape : Shape}
    (t : Tensor Γ d shape)
    (axis : Fin shape.size)
    (count : Nat)
    (start : d.Host)
  : Tensor Γ d shape :=
  let n := shape[axis]
  let kept := Along.every (Along.of t axis) 0 (n - count) 1
  Along.whole
    (Tensor.select (Along.leading axis n count) (fill _ start) (Along.spread kept n count 1))

end Glean.Std

import Glean.Basic

namespace Glean.Std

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
def Along.of {d : DType} {shape : Shape} (t : Sym.Tensor d shape) (axis : Fin shape.size)
  : Sym.Tensor d (shape.set axis.val shape[axis]) :=
  (set_self shape axis).symm ▸ t

/-- `t`, which has as many elements along `axis` as `shape` does, as a tensor of `shape`. -/
def Along.whole
    {d : DType}
    {shape : Shape}
    {axis : Fin shape.size}
    (t : Sym.Tensor d (shape.set axis.val shape[axis]))
  : Sym.Tensor d shape :=
  set_self shape axis ▸ t

/-- Of `n` elements along `axis`, `count` of them, from `start` and `step` apart. -/
private def viewAlong
    {shape : Shape}
    (axis : Fin shape.size)
    (n start count step : Nat)
    (inRange : ∀ k < count, start + step * k < n)
  : View (shape.set axis.val n) (shape.set axis.val count) :=
  View.narrow (shape.set axis.val n)
    (starts := Vector.ofFn fun i => if i.val = axis.val then start else 0)
    (counts := ⟨shape.set axis.val count, by simp⟩)
    (steps := Vector.ofFn fun i => if i.val = axis.val then step else 1)
    (by
      intro i k
      by_cases same : axis.val = i.val
      · simpa [Array.getElem_set, same] using inRange k
      · simp [Array.getElem_set, same, Ne.symm same])

/-- `count` elements of `t` along `axis`, from `start` and `step` apart. -/
def Along.every
    {d : DType}
    {shape : Shape}
    {axis : Fin shape.size}
    {n : Nat}
    (t : Sym.Tensor d (shape.set axis.val n))
    (start count step : Nat)
    (inRange : ∀ k < count, start + step * k < n := by omega)
  : Sym.Tensor d (shape.set axis.val count) :=
  t.view (viewAlong axis n start count step inRange)

/--
`n` elements along `axis` that are 0 but for those of `t`, which are `step` apart from `start`:
the transpose of `every`.
-/
def Along.spread
    {d : DType}
    {shape : Shape}
    {axis : Fin shape.size}
    {count : Nat}
    (t : Sym.Tensor d (shape.set axis.val count))
    (n start step : Nat)
    (inRange : ∀ k < count, start + step * k < n := by omega)
  : Sym.Tensor d (shape.set axis.val n) :=
  t.scatterAdd (viewAlong axis n start count step inRange)

/-- `1` at the first `count` of `n` elements along `axis`, and `0` at the rest. -/
def Along.leading
    {shape : Shape}
    (axis : Fin shape.size)
    (n count : Nat)
  : Sym.Tensor .i32 (shape.set axis.val n) :=
  (coordinate _ ⟨axis.val, by simp⟩).lt (fill _ count.toInt32)

--
-- Shift
--

/--
`t` moved `count` elements toward the end of `axis`: each element is the one `count` before it,
and `start` where there is none.
-/
def _root_.Glean.Rep.shift
    {d : DType}
    {shape : Shape}
    (t : Sym.Tensor d shape)
    (axis : Fin shape.size)
    (count : Nat)
    (start : d.Host)
  : Sym.Tensor d shape :=
  let n := shape[axis]
  let kept := Along.every (Along.of t axis) 0 (n - count) 1
  Along.whole
    (Rep.select (Along.leading axis n count) (fill _ start) (Along.spread kept n count 1))

end Glean.Std

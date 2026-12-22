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

/-- `axis` of `shape`, in `shape` with `n` elements along it. -/
private def resized {shape : Shape} (axis : Fin shape.size) (n : Nat)
  : Fin (shape.set axis.val n).size :=
  ⟨axis.val, by simp⟩

private theorem set_set (shape : Shape) (axis : Fin shape.size) (n count : Nat)
  : (shape.set axis.val n).set (resized axis n).val count = shape.set axis.val count := by
  simp [resized]

private theorem set_self (shape : Shape) (axis : Fin shape.size)
  : shape.set axis.val shape[axis] = shape := by
  simp

/-- `t`, its shape written as `shape` with the elements it has along `axis`. -/
def Along.of {d : DType} {shape : Shape} (t : Tensor d shape) (axis : Fin shape.size)
  : Tensor d (shape.set axis.val shape[axis]) :=
  (set_self shape axis).symm ▸ t

/-- `t`, which has as many elements along `axis` as `shape` does, as a tensor of `shape`. -/
def Along.whole
    {d : DType}
    {shape : Shape}
    {axis : Fin shape.size}
    (t : Tensor d (shape.set axis.val shape[axis]))
  : Tensor d shape :=
  set_self shape axis ▸ t

/-- `count` elements of `t` along `axis`, from `start` and `step` apart. -/
def Along.every
    {d : DType}
    {shape : Shape}
    {axis : Fin shape.size}
    {n : Nat}
    (t : Tensor d (shape.set axis.val n))
    (start count step : Nat)
  : Tensor d (shape.set axis.val count) :=
  set_set shape axis n count ▸ t.slice (resized axis n) start count step

/--
`n` elements along `axis` that are 0 but for those of `t`, which are `step` apart from `start`:
the transpose of `every`.
-/
def Along.spread
    {d : DType}
    {shape : Shape}
    {axis : Fin shape.size}
    {count : Nat}
    (t : Tensor d (shape.set axis.val count))
    (n start step : Nat)
  : Tensor d (shape.set axis.val n) :=
  Rep.scatterAdd (View.narrow (shape.set axis.val n) (resized axis n) start count step)
    ((set_set shape axis n count).symm ▸ t)

/-- `1` at the first `count` of `n` elements along `axis`, and `0` at the rest. -/
def Along.leading
    {shape : Shape}
    (axis : Fin shape.size)
    (n count : Nat)
  : Tensor .i32 (shape.set axis.val n) :=
  (coordinate _ (resized axis n)).lt (fill _ count.toInt32)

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
    (t : Tensor d shape)
    (axis : Fin shape.size)
    (count : Nat)
    (start : d.Host)
  : Tensor d shape :=
  let n := shape[axis]
  let kept := Along.every (Along.of t axis) 0 (n - count) 1
  Along.whole
    (Rep.select (Along.leading axis n count) (fill _ start) (Along.spread kept n count 1))

end Glean.Std

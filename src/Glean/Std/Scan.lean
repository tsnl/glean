import Glean.Std.Axis

namespace Glean.Std

private def combine
    {d : DType}
    {shape : Shape}
    (f : Fold)
    (a b : Tensor d shape)
  : Tensor d shape :=
  match f with
  | .add => a + b
  | .mul => a * b
  | .max => a.maximum b
  | .min => a.minimum b

/--
Blelloch's scan, written as its recursion: fold each pair of neighbours, which halves the
elements (his up-sweep), scan those, and then give each element the fold of the pairs before it
(his down-sweep). The work is linear in `n`, in a number of steps that is logarithmic in it.
-/
private def scanAlong
    {d : DType}
    {shape : Shape}
    {axis : Fin shape.size}
    (f : Fold)
    (n : Nat)
    (t : Tensor d (shape.set axis.val n))
  : Tensor d (shape.set axis.val n) :=
  if n ≤ 1 then t else
  let half := n / 2
  let evens := Along.every t 0 (n - half) 2
  let pairs := combine f (Along.every evens 0 half 1) (Along.every t 1 half 2)
  -- The fold of the elements up to each odd one.
  let odds := scanAlong f half pairs
  -- An even element adds itself to the fold up to the odd one before it, if there is one.
  let before := Along.spread (Along.every odds 0 (n - half - 1) 1) (n - half) 1 1
  let evens := Tensor.select (Along.leading axis (n - half) 1) evens (combine f before evens)
  Along.spread evens n 0 2 + Along.spread odds n 1 2
termination_by n
decreasing_by omega

/-- The fold by `f` of the elements of `t` up to and including each one along `axis`. -/
def _root_.Glean.Tensor.scan
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (f : Fold)
    (axis : Fin shape.size)
  : Tensor d shape :=
  Along.whole (scanAlong f shape[axis] (Along.of t axis))

/--
The fold by `f` of `start` and the elements of `t` before each one along `axis`, so `start` at
the first.
-/
def _root_.Glean.Tensor.scanBefore
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (f : Fold)
    (axis : Fin shape.size)
    (start : d.Host)
  : Tensor d shape :=
  (t.shift axis 1 start).scan f axis

end Glean.Std

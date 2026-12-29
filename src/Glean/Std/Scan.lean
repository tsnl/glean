import Glean.Std.Axis

namespace Glean.Std

/-!
Running folds: for each element along an axis, the fold of those before it.

Cut the elements into parts. What comes before one is then what comes before its part, and after
that its earlier siblings in the part:

    before[part, child] = before[part] ⊕ (the fold of x[part, sibling] for each sibling < child)

The first is the same question about the parts, of which there are fewer. For the second, each child
asks all of its siblings, through a mask.
-/

--
-- Shapes
--

private theorem numel_eq_prod (shape : Shape) : shape.numel = shape.toList.prod := by
  simp [Shape.numel, List.prod_eq_foldl]

/-- `t` in row-major order, as a tensor of another shape. -/
def _root_.Glean.Tensor.reshape
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (into : Shape)
    (same : into.numel = shape.numel)
  : Tensor d into :=
  let ⟨_, fn, numel⟩ := t.dense
  ⟨fn, .id into, (View.InRange.id into).of_le (by rw [same, numel])⟩

/-- `shape` as three axes: `axis`, and all before it and all after it as one each. -/
private abbrev around (shape : Shape) (axis : Fin shape.size) : Shape :=
  #[Shape.numel (shape.extract 0 axis), shape[axis], Shape.numel (shape.extract (axis + 1))]

private theorem numel_around (shape : Shape) (axis : Fin shape.size)
  : (around shape axis).numel = shape.numel := by
  obtain ⟨dims⟩ := shape
  have after : (dims.drop (axis.val + 1)).take (dims.length - (axis.val + 1))
      = dims.drop (axis.val + 1) := List.take_of_length_le (by simp)
  have whole : (dims.drop axis.val).prod = dims[axis.val] * (dims.drop (axis.val + 1)).prod := by
    rw [List.drop_eq_getElem_cons axis.isLt, List.prod_cons]
  simp [numel_eq_prod, after, ← whole]

--
-- Running folds
--

/-- How many elements a part has. Of 4, 8, 16 and 32, this was fastest for a million numbers. -/
private abbrev partLength : Nat := 16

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

private def earlierSiblings
    {d : DType}
    {parts inner : Nat}
    (f : Fold)
    (x : Tensor d #[parts, partLength, inner])
  : Tensor d #[parts, partLength, inner] :=
  let asked : Tensor d #[parts, partLength, partLength, inner] := x.insertBroadcast 1 partLength
  let earlier := (coordinate #[parts, partLength, partLength, inner] 2).lt (coordinate _ 1)
  (earlier.select asked (fill _ (f.identity d))).reduce f 2

/-- The fold by `f` of the elements before each one along the middle axis. -/
private def foldBefore
    {d : DType}
    {outer inner : Nat}
    (f : Fold)
    (n : Nat)
    (x : Tensor d #[outer, n, inner])
  : Tensor d #[outer, n, inner] :=
  if few : n ≤ 1 then fill _ (f.identity d) else
  let parts := (n + partLength - 1) / partLength
  have enough : n ≤ parts * partLength := by show n ≤ (n + 16 - 1) / 16 * 16; omega
  -- What is past the end comes before nothing, so it may be anything: 0.
  let padded := Along.spread (shape := #[outer, n, inner]) (axis := 1) x (parts * partLength) 0 1
  let children : Tensor d #[outer * parts, partLength, inner] :=
    padded.reshape _ (by simp [Shape.numel, Nat.mul_assoc])
  let ofParts : Tensor d #[outer * parts, inner] := children.reduce f 1
  let beforeParts : Tensor d #[outer * parts, inner] :=
    (foldBefore f parts (ofParts.reshape #[outer, parts, inner] (by simp [Shape.numel]))).reshape _
      (by simp [Shape.numel])
  let before : Tensor d #[outer * parts, partLength, inner] :=
    combine f (beforeParts.insertBroadcast 1 partLength) (earlierSiblings f children)
  let whole : Tensor d #[outer, parts * partLength, inner] :=
    before.reshape _ (by simp [Shape.numel, Nat.mul_assoc])
  Along.every (shape := #[outer, n, inner]) (axis := 1) whole 0 n 1
termination_by n
decreasing_by
  show (n + 16 - 1) / 16 < n
  omega

/-- The fold by `f` of the elements of `t` before each one along `axis`. -/
def _root_.Glean.Tensor.before
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (f : Fold)
    (axis : Fin shape.size)
  : Tensor d shape :=
  let before := foldBefore f shape[axis] (t.reshape (around shape axis) (numel_around shape axis))
  before.reshape shape (numel_around shape axis).symm

end Glean.Std

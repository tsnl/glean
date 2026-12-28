import Glean.PyTree

namespace Glean

--
-- Parameters
--

/-- What the caller gives a program: a parameter for each leaf of `I`, numbered in order. -/
def params {I : (DType → Shape → Type) → Type} [PyTree I] : I Tensor :=
  let numbered : StateM Nat (I Tensor) := PyTree.generateM fun _ _ _ =>
    modifyGet fun number => ((Fn.param number).whole, number + 1)
  numbered.run' 0

--
-- Maps
--

private def map₁ {d a : DType} {shape : Shape} (f : ScalarFn [a] d) (x : Tensor a shape)
  : Tensor d shape :=
  (Fn.map f (.cons x .nil)).whole

private def map₂
    {d a b : DType}
    {shape : Shape}
    (f : ScalarFn [a, b] d)
    (x : Tensor a shape)
    (y : Tensor b shape)
  : Tensor d shape :=
  (Fn.map f (.cons x (.cons y .nil))).whole

/-- `value` at every place of `shape`. -/
def fill {d : DType} (shape : Shape) (value : d.Host) : Tensor d shape :=
  (Fn.map (.const value) .nil).whole

def Scalar.lit {d : DType} (value : d.Host) : Scalar d :=
  fill #[] value

/-- A numeral is a tensor filled with it, by way of `DType.ofFloat` and its rounding. -/
instance {d : DType} {shape : Shape} {n : Nat} : OfNat (Tensor d shape) n :=
  ⟨fill shape (DType.ofFloat n.toFloat)⟩

instance {d : DType} {shape : Shape} : OfScientific (Tensor d shape) :=
  ⟨fun mantissa exponentSign exponent =>
    fill shape (DType.ofFloat (OfScientific.ofScientific mantissa exponentSign exponent))⟩

instance {d : DType} {shape : Shape} : Inhabited (Tensor d shape) := ⟨0⟩

/-- At each place of `shape`, that place: how many elements come before it in row-major order. -/
def index (shape : Shape) : Tensor .i32 shape :=
  (Fn.map .index .nil).whole

--
-- Views
--

/--
`t` read as `read` reads any view of its shape, which `inRange` says stays inside whatever that
view is inside.
-/
private def Tensor.reread
    {d : DType}
    {shape inner : Shape}
    (t : Tensor d shape)
    (read : View shape → View inner)
    (inRange : {raw : Shape} → {v : View shape} → v.InRange raw → (read v).InRange raw)
  : Tensor d inner :=
  ⟨t.fn, read t.view, inRange t.inRange⟩

/-- `t` with its axis `i` as the axis `f i` of `renamed`, and the same all along any other. -/
private def Tensor.rename
    {d : DType}
    {shape renamed : Shape}
    (t : Tensor d shape)
    (f : Fin shape.size → Fin renamed.size)
    (same : ∀ i, renamed[f i] = shape[i])
  : Tensor d renamed :=
  t.reread (·.rename f) (·.rename same)

/-- `counts[i]` elements of `t` along each axis `i`: those that `slices i` says. -/
def Tensor.slice
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (counts : Vector Nat shape.size)
    (slices : (i : Fin shape.size) → Slice shape[i] counts[i])
  : Tensor d counts.toArray :=
  t.reread (·.narrow counts slices) (·.narrow counts slices)

/-- The elements of `t` at `index` of `axis`, without that axis. -/
def Tensor.pick
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (axis : Fin shape.size)
    (index : Nat)
    (inRange : index < shape[axis] := by simp <;> omega)
  : Tensor d (shape.eraseAxis axis) :=
  t.reread (·.pick axis index) (·.pick inRange)

def Tensor.broadcast
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (leading : Shape)
  : Tensor d (leading ++ shape) :=
  t.rename (fun i => ⟨leading.size + i.val, by simp⟩) (by simp)

/-- `t` with an axis after its own for each of `trailing`, the same all along it. -/
def Tensor.broadcastTrailing
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (trailing : Shape)
  : Tensor d (shape ++ trailing) :=
  t.rename (fun i => ⟨i.val, by simp; omega⟩) (by simp)

def Tensor.insertBroadcast
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (axis : Fin (shape.size + 1))
    (dim : Nat)
  : Tensor d (shape.insertAxis axis dim) :=
  t.rename
    (fun i =>
      if i.val < axis.val then
        ⟨i.val, by simp [Shape.insertAxis_eq]⟩
      else
        ⟨i.val + 1, by simp [Shape.insertAxis_eq]⟩)
    (by
      intro i
      simp only [Shape.insertAxis_eq, Fin.getElem_fin]
      split
      · simp [Array.getElem_insertIdx, *]
      · have above : ¬(i.val + 1 < axis.val) := by omega
        have apart : ¬(i.val + 1 = axis.val) := by omega
        simp [Array.getElem_insertIdx, above, apart])

def Tensor.permute
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (perm : Perm shape.size)
  : Tensor d (shape.permute perm) :=
  t.rename (fun i => ⟨(perm.inv.axes[i]).val, by simp [Shape.permute]⟩)
    (fun i => by simpa [Shape.permute] using congrArg (shape[·]) (perm.axes_inv i))

def Tensor.swapAxes
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (i j : Fin shape.size)
  : Tensor d (shape.swapAxes i j) :=
  t.permute (Perm.swap i j)

/-- At each element of `shape`, its coordinate along `axis`: a view of the places along that. -/
def coordinate (shape : Shape) (axis : Fin shape.size) : Tensor .i32 shape :=
  (index #[shape[axis]]).rename (fun _ => axis) (by simp)

--
-- Remaps
--

/--
A function that makes all of `t` in order: that of `t`, or else one that copies what it reads, as
the conversion of a value to its own dtype does.
-/
def Tensor.dense {d : DType} {shape : Shape} (t : Tensor d shape)
  : (raw : Shape) × { _fn : Fn d raw // raw.numel = shape.numel } :=
  if same : t.view.dense ∧ t.raw.numel = shape.numel then ⟨t.raw, t.fn, same.2⟩
  else ⟨shape, .map (.convert .value d) (.cons t .nil), rfl⟩

/-- The places of a `raw`-shaped tensor that `view` reads. -/
private def View.places {raw shape : Shape} (view : View shape) (inRange : view.InRange raw)
  : Tensor .i32 shape :=
  ⟨(index raw).fn, view, inRange⟩

/-- The view that reads `places` of a `raw`-shaped tensor, if one does. -/
def Tensor.asView {shape : Shape} (raw : Shape) (places : Tensor .i32 shape)
  : Option { view : View shape // view.InRange raw } :=
  match places with
  | .mk (raw := held) (.map .index .nil) view inRange =>
    if le : held.numel ≤ raw.numel then some ⟨view, inRange.of_le le⟩ else none
  | _ => none

/--
What `view` reads of `t`, with no copy if `t` is dense, or if all that `view` does is to rename the
axes of a tensor that is.
-/
def Tensor.through
    {d : DType}
    {raw shape : Shape}
    (t : Tensor d raw)
    (view : View shape)
    (inRange : view.InRange raw)
  : Tensor d shape :=
  match (View.id raw).renaming? view with
  | some ⟨axes, same⟩ => t.rename axes same
  | none =>
    let ⟨_, fn, same⟩ := t.dense
    ⟨fn, view, inRange.of_le same.ge⟩

/--
For each place of `space`, the element of `t` at `source` goes to `target`, and `f` folds those that
go to one place, from its identity where none do. A place outside its tensor, at either end, moves
nothing. This is a view of `t` where all that it does is to read one and rename its axes.
-/
def Tensor.remap
    {d : DType}
    {held space : Shape}
    (t : Tensor d held)
    (f : Fold)
    (source target : Tensor .i32 space)
    (shape : Shape)
  : Tensor d shape :=
  match source.asView held with
  | none => (Fn.remap f t.dense.2.1 source target).whole
  | some ⟨view, inRange⟩ =>
    let read := t.through view inRange
    match (target.asView shape).bind (·.1.renaming? (.id shape)) with
    | some ⟨axes, same⟩ => read.rename axes same
    | none => (Fn.remap f read.fn (read.view.places read.inRange) target).whole

/-- The element of `t` at each of `places`, or 0 where one is outside `t`. -/
def Tensor.gather
    {d : DType}
    {raw shape : Shape}
    (t : Tensor d raw)
    (places : Tensor .i32 shape)
  : Tensor d shape :=
  t.remap .add places (index shape) shape

/--
At each place of `raw`, the fold by `f` of the elements of `t` that go there: each goes to the place
that `places` has for it, or nowhere if that is outside `raw`.
-/
def Tensor.scatter
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (f : Fold)
    (raw : Shape)
    (places : Tensor .i32 shape)
  : Tensor d raw :=
  t.remap f (index shape) places raw

/--
The transpose of reading through `view`: each element is the sum of the elements of `t` that the
view reads there, so 0 where it reads none.
-/
def Tensor.scatterAdd
    {d : DType}
    {raw shape : Shape}
    (t : Tensor d shape)
    (view : View shape)
    (inRange : view.InRange raw)
  : Tensor d raw :=
  t.scatter .add raw (view.places inRange)

/-- The fold of `t` by `f` along `axis`: what is along it all goes to one place. -/
def Tensor.reduce
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (f : Fold)
    (axis : Fin shape.size)
  : Tensor d (shape.eraseAxis axis) :=
  t.scatter f _ <| (index (shape.eraseAxis axis)).rename (shape.skip axis) (shape.getElem_skip axis)

def Tensor.sum {d : DType} {shape : Shape} (t : Tensor d shape) : Scalar d :=
  t.scatter .add #[] ((index #[]).rename Fin.elim0 (·.elim0))

--
-- Scans
--

/--
Along `axis`, each element from the one before it: `start` at the first, and `a * y + b` after an
element `y`, of what `a` and `b` have where `y` is. `backward` goes from the last to the first.
-/
def scan
    {d : DType}
    {shape : Shape}
    (a b : Tensor d shape)
    (axis : Fin shape.size)
    (start : d.Host)
    (backward : Bool := false)
  : Tensor d shape :=
  (Fn.scan a b axis backward start).whole

/-- The sum of the elements of `t` before each one along `axis`. -/
def Tensor.sumBefore {d : DType} {shape : Shape} (t : Tensor d shape) (axis : Fin shape.size)
  : Tensor d shape :=
  scan 1 t axis (DType.ofFloat 0)

/-- The product of the elements of `t` before each one along `axis`. -/
def Tensor.productBefore {d : DType} {shape : Shape} (t : Tensor d shape) (axis : Fin shape.size)
  : Tensor d shape :=
  scan t 0 axis (DType.ofFloat 1)

--
-- Arithmetic
--

section

variable {d : DType} {shape : Shape}

instance : Neg (Tensor d shape) := ⟨fun x => map₁ .neg x⟩
instance : Add (Tensor d shape) := ⟨fun x y => map₂ .add x y⟩
instance : Sub (Tensor d shape) := ⟨fun x y => map₂ .sub x y⟩
instance : Mul (Tensor d shape) := ⟨fun x y => map₂ .mul x y⟩
instance : Div (Tensor d shape) := ⟨fun x y => map₂ .div x y⟩

/-- The remainder of an integer division, which rounds toward zero. -/
private def Tensor.remainder (x y : Tensor d shape) : Tensor d shape :=
  x - x / y * y

instance : Mod (Tensor .i32 shape) := ⟨Tensor.remainder⟩
instance : Mod (Tensor .u32 shape) := ⟨Tensor.remainder⟩

end

def Tensor.exp {d : DType} {shape : Shape} (x : Tensor d shape) : Tensor d shape :=
  map₁ .exp x

def Tensor.sqrt {d : DType} {shape : Shape} (x : Tensor d shape) : Tensor d shape :=
  map₁ .sqrt x

/-- `1` where `x` is less than `y`, and `0` elsewhere. -/
def Tensor.lt {d : DType} {shape : Shape} (x y : Tensor d shape) : Tensor .i32 shape :=
  map₂ .lt x y

/-- `ifNonzero` where `mask` is nonzero, and `ifZero` elsewhere. -/
def Tensor.select
    {d : DType}
    {shape : Shape}
    (mask : Tensor .i32 shape)
    (ifNonzero ifZero : Tensor d shape)
  : Tensor d shape :=
  (Fn.map .select (.cons mask (.cons ifNonzero (.cons ifZero .nil)))).whole

--
-- Conversions
--

/-- `x` as the nearest values of `dtype`: toward zero for an integer, which saturates. -/
def Tensor.cast {d : DType} {shape : Shape} (x : Tensor d shape) (dtype : DType)
  : Tensor dtype shape :=
  if same : d = dtype then same ▸ x else map₁ (.convert .value dtype) x

/-- The values of `dtype` with the bits of `x`. -/
def Tensor.bitcast {d : DType} {shape : Shape} (x : Tensor d shape) (dtype : DType)
  : Tensor dtype shape :=
  if same : d = dtype then same ▸ x else map₁ (.convert .bits dtype) x

--
-- Common functions
--

def Tensor.relu {d : DType} {shape : Shape} (x : Tensor d shape) : Tensor d shape :=
  Tensor.select (Tensor.lt 0 x) x 0

def Tensor.abs {d : DType} {shape : Shape} (x : Tensor d shape) : Tensor d shape :=
  Tensor.select (Tensor.lt x 0) (-x) x

/-- The greater of `x` and `y` at each element. -/
def Tensor.maximum {d : DType} {shape : Shape} (x y : Tensor d shape) : Tensor d shape :=
  Tensor.select (x.lt y) y x

/-- The lesser of `x` and `y` at each element. -/
def Tensor.minimum {d : DType} {shape : Shape} (x y : Tensor d shape) : Tensor d shape :=
  Tensor.select (x.lt y) x y

/-- `1` where neither of `x` and `y` is less than the other, and `0` elsewhere. -/
def Tensor.equal {d : DType} {shape : Shape} (x y : Tensor d shape) : Tensor .i32 shape :=
  1 - x.lt y - y.lt x

/-- The mean of `t`. Floats are summed as `f32`s: an `f16` counts no further than 65504. -/
def Tensor.mean {d : DType} {shape : Shape} (t : Tensor d shape) : Scalar d :=
  let count {d : DType} : Scalar d := fill #[] (DType.ofFloat shape.numel.toFloat)
  if d.isFloat then ((t.cast .f32).sum / count).cast d else t.sum / count

end Glean

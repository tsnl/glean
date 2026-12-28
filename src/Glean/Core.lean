import FloatLib.Floats.Formats.BinaryInterchange.Configured.Instances
import FloatLib.Floats.Formats.BinaryInterchange.Configured.Plan.Instances
import FloatLib.Floats.Formats.BinaryInterchange.Configured.Rounding.Runtime

namespace Glean

/-!
# Four rules

What is the least that a language of tensor programs must have? A tensor has places, which its shape
lists, and a value at each. Follow one value through a program, and only two things happen to it:
something is computed from it, or it goes somewhere else. The two are independent. Adding two
numbers is the same wherever they are, and moving a number is the same whatever it is.

So a program is a network that values flow through, in which each step either computes or moves.
Circuits and interaction nets keep the two apart in the same way. A step is a function that makes
one tensor, a `Fn`. With a third kind, for what comes in from outside, there are three rules to
make one by. A fourth is for what such a network can only unroll, a tensor that is made of itself:

| Rule    | Values             | Places          |
|---------|--------------------|-----------------|
| `param` | from outside       | from outside    |
| `map`   | new                | the same        |
| `remap` | the same           | new             |
| `scan`  | new, from its own  | the next of its |

## `map` computes

    map f [a, b, ...]:  out[i] = f(a[i], b[i], ...)

`f` is a function of values, a `ScalarFn`, and how many operands the map has is up to it: one for
`exp`, two for `add`, three for `select`. It can also take no values. It then always gives the same
one, so a constant needs no rule of its own. It is a map of nothing. One more takes no values:
`index`, which gives the place that it is at, as the number of places before it in row-major order.

## `remap` moves

A remap is many moves at once. Each takes a value from a place of the tensor that is read to a place
of the one that is made. The moves have a shape of their own, the *space*, and two tables over it
say all there is to say of them: where each one starts, and where it ends.

    remap f x source target:  for each i in the space, x[source[i]] goes to out[target[i]]

Any number of moves may start or end at one place, and each case means something:

- Many start at one place. Its value goes to all of their ends.
- Many end at one place. Their values have to become one, by a `Fold`. Moves have no order, so the
  fold cannot depend on one.
- None ends at a place. What is there is the fold of no values, `Fold.identity`.
- One starts or ends outside its tensor. It moves nothing.

`source` and `target` are tables of numbers, so they are tensors like any other. `index` makes the
first ones, and maps and remaps make others from those. There is no second language to describe
places in. A remap does not ask whether its places were known when the program was written, or came
out of its data.

## `scan` feeds back

A network of maps and remaps has no cycle: a tensor is made of tensors that were made before it. So
no value depends on another of its own tensor, as each element of a running sum depends on the one
before it. Such a tensor can still be made, by folding its elements in pairs, and those in pairs
again, and then sending the sums back down. That is a round of maps and remaps for each halving,
and another for each on the way back, each of which makes a whole tensor. A cycle says what the
tensor is, and one walk along it makes it.

A cycle needs a computation and a move. Without the move, a value would be made of itself, and the
move has to go one way, so that there is a first place to start from. `scan` moves one place along
an axis, and computes a product and then a sum:

    scan a b axis start:  out[first] = start,  out[next] = a[here] * out[here] + b[here]

A thread walks along the axis and carries one number. It leaves that at each place, and then changes
it by what `a` and `b` have there. So an element is made of those before it, and one map more makes
it of itself too. Where `a` is 1 it is a running sum, and where `b` is 0 a running product. The walk
may go `backward`, from the last place to the first.

Why both, where a running sum alone would be a cycle? A running sum is its own gradient, walked the
other way. A running product is not: its gradient multiplies and adds at each step. This step is
the least that has both, and its gradient needs no other rule: it is a scan the other way, with the
same `a` and the slopes that come back in place of `b`, and a map of what that leaves. Two steps of
it are also one step, which multiplies by one number and adds another. So a long walk can be cut
into parts, for threads to walk at once.

## A `Tensor` is a `Fn` modulo a `View`

Some remaps need no function of their own. Suppose that one move ends at each place, and that the
places where they start follow a pattern: an offset, and a stride along each axis. Then whoever
reads the result can work out where to read instead. Such a pattern is a `View`, and a `Tensor` is a
`Fn` with a view of what it makes. The view cheaply remaps that into a logical tensor: a transpose,
a slice or a broadcast of it. That is not free. It adds arithmetic to every read, and what is next
to each other in the tensor may be far apart in memory. But it takes no `remap` of its own.

A view of `index` is a table of regular places, which is how a remap gets them. In both of its
tables, a stride of 0 means the most. In `source` it is *sharing*: every step along the axis reads
the same value. In `target` it is *folding*: all that is along the axis goes to one place.

## What needs no rule

| To                                | Where each move starts | Where it ends                   |
|-----------------------------------|------------------------|---------------------------------|
| transpose, slice, broadcast       | a view                 | its own place: a view is enough |
| sum along an axis                 | its own place          | a view with a stride of 0 there |
| padding, spreading elements apart | its own place          | a view with an offset or gaps   |
| gather, lookup in a table         | where the data says    | its own place                   |
| scatter, histogram                | its own place          | where the data says             |

Products of matrices and the layers of a network are made of these, and sorts of these and `scan`,
as Lean functions in `Glean.Std`. Loops need no rule either, since Lean has them. A loop whose
length Lean knows builds each of its rounds into the program, and any other is the host's, around a
program of one round.

A program is the tensors that it returns, and what those read. Nothing in it has a name or a scope.
Two `Fn`s that are equal are one, wherever they were written.
-/

open scoped BigOperators

--
-- Perm
--

/-- A permutation of `n` axes: an order that has every axis, and so has each once. -/
structure Perm (n : Nat) where
  axes : Vector (Fin n) n
  complete : ∀ axis : Fin n, axis ∈ axes.toList

/-- Where `perm` puts `axis`. -/
private def Perm.place {n : Nat} (perm : Perm n) (axis : Fin n) : Fin n :=
  ⟨perm.axes.toList.idxOf axis, by
    simpa using List.idxOf_lt_length_of_mem (perm.complete axis)⟩

private theorem Perm.axes_place {n : Nat} (perm : Perm n) (axis : Fin n)
  : perm.axes[perm.place axis] = axis :=
  List.getElem_idxOf _

/-- `n` slots that have all `n` axes have each once. -/
private theorem Perm.place_axes {n : Nat} (perm : Perm n) (slot : Fin n)
  : perm.place perm.axes[slot] = slot :=
  have once : Function.Injective fun slot : Fin n => perm.axes[slot] :=
    Finite.injective_iff_surjective.mpr fun axis => ⟨_, perm.axes_place axis⟩
  once (perm.axes_place _)

/-- What undoes `perm`. -/
def Perm.inv {n : Nat} (perm : Perm n) : Perm n where
  axes := Vector.ofFn perm.place
  complete axis := by simpa using ⟨perm.axes[axis], perm.place_axes axis⟩

theorem Perm.axes_inv {n : Nat} (perm : Perm n) (axis : Fin n)
  : perm.axes[perm.inv.axes[axis]] = axis := by
  simpa [Perm.inv] using perm.axes_place axis

def Perm.swap {n : Nat} (i j : Fin n) : Perm n where
  axes := Vector.ofFn fun k => if k = i then j else if k = j then i else k
  complete axis := by
    simp only [Vector.toList_ofFn, List.mem_ofFn]
    exact ⟨if axis = i then j else if axis = j then i else axis, by grind⟩

#guard (Perm.swap (n := 3) ⟨0, by decide⟩ ⟨2, by decide⟩).axes.toArray.map (·.val) == #[2, 1, 0]
#guard (Perm.mk (n := 3) #v[1, 2, 0] (by decide)).inv.axes == #v[2, 0, 1]

--
-- Shape
--

abbrev Shape := Array Nat

def Shape.numel (shape : Shape) : Nat :=
  shape.foldl (· * ·) 1

/--
`shape` without `axis`. It is defined on the list of dimensions, as `insertAxis` is, so that the
shape of a literal reduces: `Shape.eraseAxis #[m, n] 0` is `#[n]` by `rfl`, with no cast.
-/
def Shape.eraseAxis (shape : Shape) (axis : Fin shape.size) : Shape :=
  (shape.toList.eraseIdx axis.val).toArray

theorem Shape.eraseAxis_eq (shape : Shape) (axis : Fin shape.size)
  : shape.eraseAxis axis = shape.eraseIdx axis.val := by
  apply Array.ext'
  simp [Shape.eraseAxis]

/-- The axis of `shape` that the axis `i` of it without `axis` is. -/
def Shape.skip (shape : Shape) (axis : Fin shape.size) (i : Fin (shape.eraseAxis axis).size)
  : Fin shape.size :=
  ⟨if i.val < axis.val then i.val else i.val + 1, by
    have := i.isLt
    simp only [Shape.eraseAxis_eq, Array.size_eraseIdx] at this
    split <;> omega⟩

theorem Shape.getElem_skip
    (shape : Shape)
    (axis : Fin shape.size)
    (i : Fin (shape.eraseAxis axis).size)
  : shape[shape.skip axis i] = (shape.eraseAxis axis)[i] := by
  simp only [Shape.skip, Shape.eraseAxis_eq, Fin.getElem_fin, Array.getElem_eraseIdx]
  split <;> simp_all

/-- The axis of `shape` without `axis` that the axis `i` of it is, which is another. -/
def Shape.unskip (shape : Shape) {axis i : Fin shape.size} (apart : i ≠ axis)
  : Fin (shape.eraseAxis axis).size :=
  ⟨if i.val < axis.val then i.val else i.val - 1, by
    have := i.isLt
    have : i.val ≠ axis.val := fun same => apart (Fin.ext same)
    simp only [Shape.eraseAxis_eq, Array.size_eraseIdx]
    split <;> omega⟩

theorem Shape.getElem_unskip (shape : Shape) {axis i : Fin shape.size} (apart : i ≠ axis)
  : (shape.eraseAxis axis)[shape.unskip apart] = shape[i] := by
  have : i.val ≠ axis.val := fun same => apart (Fin.ext same)
  simp only [Shape.unskip, Shape.eraseAxis_eq, Fin.getElem_fin, Array.getElem_eraseIdx]
  by_cases before : i.val < axis.val
  · simp [before]
  · have after : ¬i.val - 1 < axis.val := by omega
    have back : i.val - 1 + 1 = i.val := by omega
    simp [before, after, back]

def Shape.insertAxis
    (shape : Shape)
    (axis : Fin (shape.size + 1))
    (dim : Nat)
  : Shape :=
  (shape.toList.insertIdx axis.val dim).toArray

theorem Shape.insertAxis_eq (shape : Shape) (axis : Fin (shape.size + 1)) (dim : Nat)
  : shape.insertAxis axis dim = shape.insertIdx axis.val dim (Nat.le_of_lt_succ axis.isLt) := by
  apply Array.ext'
  simp [Shape.insertAxis]

def Shape.permute
    (shape : Shape)
    (perm : Perm shape.size)
  : Shape :=
  Array.ofFn fun i : Fin shape.size => shape[perm.axes[i]]

def Shape.swapAxes
    (shape : Shape)
    (i j : Fin shape.size)
  : Shape :=
  shape.permute (Perm.swap i j)

--
-- View
--

/--
A map of tensor element coordinates to flat buffer element indices.

```
index(coord) = view.offset + ∑ i, coord[i] * view.strides[i]
```

Do not assume every addressable element has a unique coordinate through a View: stride tricks
commonly map multiple coordinates to the same index.

Strides may be zero for broadcast dimensions or negative for reversed views.
-/
structure View (shape : Shape) where
  offset : Int
  strides : Vector Int shape.size

def View.address {shape : Shape} (v : View shape) (coord : Fin shape.size → Nat) : Int :=
  v.offset + ∑ i, coord i * v.strides[i]

/-- Whether every address that `v` reads is one of a C-contiguous `raw`-shaped tensor. -/
def View.InRange {shape : Shape} (v : View shape) (raw : Shape) : Prop :=
  ∀ coord : Fin shape.size → Nat, (∀ i, coord i < shape[i]) →
    0 ≤ v.address coord ∧ v.address coord < raw.numel

/-- The least address that `v` reads, where each axis with a negative stride is at its end. -/
def View.least {shape : Shape} (v : View shape) : Int :=
  v.offset + ∑ i : Fin shape.size, min 0 ((shape[i] - 1 : Nat) * v.strides[i])

/-- How far apart in a C-contiguous tensor the elements one step along each axis are. -/
def Shape.strides (shape : Shape) : Vector Nat shape.size :=
  Vector.ofFn fun i => Shape.numel (shape.extract (i.val + 1))

/-- A C-contiguous tensor, whose first element is at address 0. -/
def View.id (shape : Shape) : View shape where
  offset := 0
  strides := shape.strides.map Int.ofNat

private theorem address_lt_prod
    (dims : List Nat)
    (coord : Fin dims.length → Nat)
    (inside : ∀ i, coord i < dims[i])
  : ∑ i, coord i * (dims.drop (i.val + 1)).prod < dims.prod := by
  induction dims with
  | nil => simp
  | cons dim dims address_lt =>
    have rest := address_lt (fun i => coord i.succ) fun i => inside i.succ
    have first : coord 0 + 1 ≤ dim := inside 0
    simp only [List.length_cons, Fin.sum_univ_succ, List.prod_cons, Fin.val_zero, Fin.val_succ,
      List.drop_succ_cons, List.drop_zero] at rest ⊢
    have := Nat.mul_le_mul_right dims.prod first
    rw [Nat.add_mul] at this
    omega

theorem View.InRange.id (shape : Shape) : (View.id shape).InRange shape := by
  intro coord inside
  obtain ⟨dims⟩ := shape
  have lt := address_lt_prod dims coord inside
  have same : (View.id ⟨dims⟩).address coord
      = ((∑ i, coord i * (dims.drop (i.val + 1)).prod : Nat) : Int) := by
    simp [View.address, View.id, Shape.strides, Shape.numel, List.prod_eq_foldl,
      List.take_of_length_le]
  have numel : Shape.numel ⟨dims⟩ = dims.prod := by simp [Shape.numel, List.prod_eq_foldl]
  rw [same, numel]
  exact ⟨Int.natCast_nonneg _, Int.ofNat_lt.mpr lt⟩

/-- Whether `a` and `b` read alike: an axis of at most one element steps nowhere. -/
def View.same {shape : Shape} (a b : View shape) : Bool :=
  a.offset == b.offset &&
    (List.finRange shape.size).all fun i => shape[i] ≤ 1 || a.strides[i] == b.strides[i]

/-- Whether `v` reads a tensor that is C-contiguous from address 0 on. -/
def View.dense {shape : Shape} (v : View shape) : Bool :=
  v.same (View.id shape)

/-- What is inside a tensor is inside one with as many elements or more. -/
theorem View.InRange.of_le
    {raw larger shape : Shape}
    {v : View shape}
    (inRange : v.InRange raw)
    (le : raw.numel ≤ larger.numel)
  : v.InRange larger :=
  fun coord inside =>
    ⟨(inRange coord inside).1, Int.lt_of_lt_of_le (inRange coord inside).2 (Int.ofNat_le.mpr le)⟩

/-- How many coordinates an axis read along `source` has: those of that axis, or one, without. -/
private abbrev Shape.along (shape : Shape) (source : Option (Fin shape.size)) : Nat :=
  source.elim 1 (shape[·])

/--
A view of what `v` reads: it is at `start i + step i * k` along axis `i` of `v`, where `k` is its
coordinate along its axis `source i`, or 0 without one.
-/
private def View.through
    {shape inner : Shape}
    (v : View shape)
    (source : Fin shape.size → Option (Fin inner.size))
    (start : Fin shape.size → Nat)
    (step : Fin shape.size → Int)
  : View inner where
  offset := v.offset + ∑ i, start i * v.strides[i]
  strides := Vector.ofFn fun k => ∑ i, if source i = some k then step i * v.strides[i] else 0

private theorem View.InRange.through
    {raw shape inner : Shape}
    {v : View shape}
    (inRange : v.InRange raw)
    {source : Fin shape.size → Option (Fin inner.size)}
    {start : Fin shape.size → Nat}
    {step : Fin shape.size → Int}
    (inside : ∀ i, ∀ k < inner.along (source i),
      0 ≤ start i + step i * k ∧ start i + step i * k < shape[i])
  : (v.through source start step).InRange raw := by
  intro coord below
  -- Where the element at `coord` is along each axis of `v`.
  let outer (i : Fin shape.size) : Int := start i + step i * ((source i).elim 0 coord : Nat)
  have within (i : Fin shape.size) : 0 ≤ outer i ∧ outer i < shape[i] := by
    apply inside
    cases source i with
    | none => simp
    | some k => simpa using below k
  have same : (v.through source start step).address coord
      = v.address fun i => (outer i).toNat := by
    simp only [View.address, View.through, Int.toNat_of_nonneg (within _).1, outer,
      Fin.getElem_fin, Vector.getElem_ofFn, Fin.eta, Finset.mul_sum]
    rw [Finset.sum_comm, Int.add_assoc, ← Finset.sum_add_distrib]
    refine congrArg (v.offset + ·) (Finset.sum_congr rfl fun i _ => ?_)
    cases source i with
    | none => simp
    | some k => simp; ring
  rw [same]
  exact inRange _ fun i => by have := within i; omega

/-- `v` with its axis `i` as the axis `f i` of `renamed`, and the same all along any other. -/
def View.rename
    {shape renamed : Shape}
    (v : View shape)
    (f : Fin shape.size → Fin renamed.size)
  : View renamed :=
  v.through (fun i => some (f i)) (fun _ => 0) (fun _ => 1)

theorem View.InRange.rename
    {raw shape renamed : Shape}
    {v : View shape}
    (inRange : v.InRange raw)
    {f : Fin shape.size → Fin renamed.size}
    (same : ∀ i, renamed[f i] = shape[i])
  : (v.rename f).InRange raw :=
  inRange.through fun i k below => by
    have : k < shape[i] := by simpa [← same i] using below
    omega

/-- Which axis of `b` to rename each axis of `a` as to make `b` of it, if that is all it takes. -/
def View.renaming? {s t : Shape} (a : View s) (b : View t)
  : Option { axes : Fin s.size → Fin t.size // ∀ i, t[axes i] = s[i] } := do
  let axes ← (Vector.ofFn fun i : Fin s.size =>
    (List.finRange t.size).find? fun j =>
      t[j] == s[i] && (s[i] ≤ 1 || b.strides[j] == a.strides[i])).mapM (·)
  if same : ∀ i : Fin s.size, t[axes[i]] = s[i] then
    guard ((a.rename (renamed := t) (axes[·])).same b)
    pure ⟨(axes[·]), same⟩
  else none

/--
`count` of the `extent` elements along an axis, from `start` and `step` apart: toward the first
one, if `step` is negative.
-/
structure Slice (extent count : Nat) where
  start : Nat := 0
  step : Int := 1
  inRange : ∀ k < count, 0 ≤ start + step * k ∧ start + step * k < extent := by
    first | omega | (simp <;> omega)

def View.narrow
    {shape : Shape}
    (v : View shape)
    (counts : Vector Nat shape.size)
    (slices : (i : Fin shape.size) → Slice shape[i] counts[i])
  : View counts.toArray :=
  v.through (fun i => some ⟨i.val, by simp⟩) (fun i => (slices i).start) (fun i => (slices i).step)

theorem View.InRange.narrow
    {raw shape : Shape}
    {v : View shape}
    (inRange : v.InRange raw)
    (counts : Vector Nat shape.size)
    (slices : (i : Fin shape.size) → Slice shape[i] counts[i])
  : (v.narrow counts slices).InRange raw :=
  inRange.through fun i => by simpa using (slices i).inRange

/-- The elements of `v` at `index` of `axis`, without that axis. -/
def View.pick {shape : Shape} (v : View shape) (axis : Fin shape.size) (index : Nat)
  : View (shape.eraseAxis axis) :=
  v.through
    (fun i => if apart : i ≠ axis then some (shape.unskip apart) else none)
    (fun i => if i = axis then index else 0)
    (fun _ => 1)

theorem View.InRange.pick
    {raw shape : Shape}
    {v : View shape}
    (inRange : v.InRange raw)
    {axis : Fin shape.size}
    {index : Nat}
    (inside : index < shape[axis])
  : (v.pick axis index).InRange raw :=
  inRange.through fun i k below => by
    by_cases same : i = axis
    · subst same
      simp at below inside ⊢
      omega
    · have there := shape.getElem_unskip same
      simp [same] at below there ⊢
      omega

--
-- Float16
--

/-- IEEE 754 binary16 (5 exponent bits, 10 fraction bits). -/
abbrev Float16 := FloatLib.Floats.Binary16

def Float16.toBits (x : Float16) : UInt16 :=
  (FloatLib.Floats.ExecFloat.Binary.toNatBits x).toUInt16

def Float16.ofBits (bits : UInt16) : Float16 :=
  FloatLib.Floats.ExecFloat.Binary.ofNatBits bits.toNat

private def Float16.toFloat (x : Float16) : Float :=
  let bits := x.toBits.toNat
  let sign := if bits >>> 15 == 1 then -1.0 else 1.0
  let exponent := (bits >>> 10) % 32
  let fraction := (bits % 1024).toFloat
  if exponent == 31 then if fraction == 0 then sign / 0.0 else 0.0 / 0.0
  else if exponent == 0 then sign * Float.scaleB fraction (-24)
  else sign * Float.scaleB (fraction + 1024) (exponent - 25)

/-- The rational a finite `Float` is. -/
private def ratOfFloat (x : Float) : Rat :=
  let bits := x.toBits.toNat
  let exponent := (bits >>> 52) % 2048
  let fraction : Nat := bits % 2 ^ 52
  let mantissa : Rat := if exponent == 0 then fraction else fraction + 2 ^ 52
  let magnitude := mantissa * (2 : Rat) ^ ((max exponent 1 : Int) - 1075)
  if bits >>> 63 == 1 then -magnitude else magnitude

private def Float16.ofFloat (x : Float) : Float16 :=
  let negative := x.toBits >>> 63 == 1
  if x.isNaN then Float16.ofBits 0x7e00
  else if x.isInf then Float16.ofBits (if negative then 0xfc00 else 0x7c00)
  else if x == 0 then Float16.ofBits (if negative then 0x8000 else 0)
  else FloatLib.Floats.ExecFloat.Binary.ofRat (ratOfFloat x)

--
-- DType
--

inductive DType where
  | f32
  | f16
  | i32
  | u32
deriving DecidableEq, Repr

def DType.isFloat : DType → Bool
  | .f32 | .f16 => true
  | .i32 | .u32 => false

abbrev DType.Host : DType → Type
  | .f32 => Float32
  | .f16 => Float16
  | .i32 => Int32
  | .u32 => UInt32

/--
A `DType` can be written as its host type: `Tensor Float32 shape` is `Tensor .f32 shape`.
-/
instance : CoeDep Type Float32 DType := ⟨.f32⟩
instance : CoeDep Type Float16 DType := ⟨.f16⟩
instance : CoeDep Type Int32 DType := ⟨.i32⟩
instance : CoeDep Type UInt32 DType := ⟨.u32⟩

-- A host value fixes its dtype, so `Scalar.lit (0.5 : Float32)` needs no `(d := Float32)`.
unif_hint (d : DType) where d =?= DType.f32 ⊢ DType.Host d =?= Float32
unif_hint (d : DType) where d =?= DType.f16 ⊢ DType.Host d =?= Float16
unif_hint (d : DType) where d =?= DType.i32 ⊢ DType.Host d =?= Int32
unif_hint (d : DType) where d =?= DType.u32 ⊢ DType.Host d =?= UInt32

/-- The value as a `Float`, which holds every value of each dtype exactly. -/
def DType.toFloat : {d : DType} → d.Host → Float
  | .f32 => Float32.toFloat
  | .f16 => Float16.toFloat
  | .i32 => Int32.toFloat
  | .u32 => UInt32.toFloat

/--
The value nearest a `Float`, rounding to nearest-even for a float and toward zero for an integer,
which saturates and takes a NaN to zero.
-/
def DType.ofFloat : {d : DType} → Float → d.Host
  | .f32 => Float.toFloat32
  | .f16 => Float16.ofFloat
  | .i32 => Float.toInt32
  | .u32 => Float.toUInt32

/-- The bits a buffer stores for the value, in the low bits of the word. -/
def DType.toBits : {d : DType} → d.Host → UInt32
  | .f32 => Float32.toBits
  | .f16 => fun value => value.toBits.toUInt32
  | .i32 => Int32.toUInt32
  | .u32 => id

/-- The value whose bits are the low bits of the word. -/
def DType.ofBits : {d : DType} → UInt32 → d.Host
  | .f32 => Float32.ofBits
  | .f16 => fun bits => Float16.ofBits bits.toUInt16
  | .i32 => UInt32.toInt32
  | .u32 => id

/-- The elements of a `shape`-shaped tensor on the host, in row-major order. -/
abbrev Value (d : DType) (shape : Shape) :=
  Vector d.Host shape.numel

--
-- Types of tensors
--

/-- The type of one tensor. -/
structure Ty where
  tensor ::
  dtype : DType
  shape : Shape
deriving DecidableEq, Repr

--
-- Folds and functions of values
--

/--
What folds the values that come to one place, in whatever order they come. A device folds `f16`s as
`f32`s, and rounds what they come to once.
-/
inductive Fold where
  | add
  | mul
  | max
  | min
deriving BEq

/-- What `f` folds no values to: it leaves any other as it is. -/
def Fold.identity (f : Fold) (d : DType) : d.Host :=
  DType.ofFloat <| match f with
    | .add => 0
    | .mul => 1
    | .max => -1 / 0
    | .min => 1 / 0

/-- How a value of one dtype becomes one of another. -/
inductive Conversion where
  /-- The nearest value: `DType.ofFloat` of its `DType.toFloat`. -/
  | value
  /-- The value with the same bits: `DType.ofBits` of its `DType.toBits`. -/
  | bits
deriving BEq

/--
A function of one value of each dtype in a list, which makes one of another. One of no values is a
constant, or `index`, which knows only the place that it is at.
-/
inductive ScalarFn : List DType → DType → Type where
  | const {d : DType} (value : d.Host) : ScalarFn [] d
  /-- The place itself: how many elements come before it in row-major order. -/
  | index : ScalarFn [] .i32
  | neg {d : DType} : ScalarFn [d] d
  /--
  `exp` and `sqrt` are those of the value as an `f32`, rounded as `DType.ofFloat` does. A device
  computes them to within the last bits that WGSL lets them be off by.
  -/
  | exp {d : DType} : ScalarFn [d] d
  | sqrt {d : DType} : ScalarFn [d] d
  | add {d : DType} : ScalarFn [d, d] d
  | sub {d : DType} : ScalarFn [d, d] d
  | mul {d : DType} : ScalarFn [d, d] d
  | div {d : DType} : ScalarFn [d, d] d
  /-- `1` if the first is less than the second, and `0` if not: a mask. -/
  | lt {d : DType} : ScalarFn [d, d] .i32
  /-- The second if the first is nonzero, and the third if it is 0. -/
  | select {d : DType} : ScalarFn [.i32, d, d] d
  | convert {source : DType} (how : Conversion) (d : DType) : ScalarFn [source] d

--
-- Functions and tensors
--

mutual
  /--
  A function that makes one tensor, C-contiguous: its elements come from outside the program, from
  the same place of other tensors, from other places, or each from the one before it. Equal ones are
  one.
  -/
  inductive Fn : DType → Shape → Type where
    /-- What the caller gives, by its number. -/
    | param {d : DType} {shape : Shape} (number : Nat) : Fn d shape
    /-- At each place, `f` of the elements of `xs` there. -/
    | map {args : List DType} {d : DType} {shape : Shape}
        (f : ScalarFn args d)
        (xs : TensorsOfShape args shape)
      : Fn d shape
    /--
    For each place of `space`, the element of `x` at `source` goes to `target`, both of them places
    as `ScalarFn.index` has them. `f` folds those that go to one place, from its identity, which is
    what a place has where none do. A place outside its tensor, at either end, moves nothing.
    -/
    | remap {d : DType} {held space shape : Shape}
        (f : Fold)
        (x : Fn d held)
        (source target : Tensor .i32 space)
      : Fn d shape
    /--
    Along `axis`, each element from the one before it: `start` at the first, and `a * y + b` after
    an element `y`, of what `a` and `b` have where `y` is. `backward` goes from the last to the
    first. Nothing reads `a` and `b` at the place that the walk ends at. A device carries `f16`s as
    `f32`s, and rounds each element that it leaves once. It walks a long axis in parts, and floats
    then round as the parts do, which is not always as one walk would.
    -/
    | scan {d : DType} {shape : Shape}
        (a b : Tensor d shape)
        (axis : Fin shape.size)
        (backward : Bool)
        (start : d.Host)
      : Fn d shape

  /-- A `Fn` modulo a view: what `view` reads of what `fn` makes, with no remap to move it. -/
  inductive Tensor : DType → Shape → Type where
    | mk {d : DType} {raw shape : Shape}
        (fn : Fn d raw)
        (view : View shape)
        (inRange : view.InRange raw)
      : Tensor d shape

  /-- One tensor for each dtype of a list, all of one shape: what a map reads at each place. -/
  inductive TensorsOfShape : List DType → Shape → Type where
    | nil {shape : Shape} : TensorsOfShape [] shape
    | cons {d : DType} {args : List DType} {shape : Shape}
        (x : Tensor d shape)
        (rest : TensorsOfShape args shape)
      : TensorsOfShape (d :: args) shape
end

abbrev Scalar (d : DType) : Type :=
  Tensor d #[]

-- `Tensor` is a structure in all but name: mutual types take the same parameters, and its own vary.

def Tensor.raw {d : DType} {shape : Shape} : Tensor d shape → Shape
  | mk (raw := raw) .. => raw

def Tensor.fn {d : DType} {shape : Shape} : (t : Tensor d shape) → Fn d t.raw
  | ⟨fn, _, _⟩ => fn

def Tensor.view {d : DType} {shape : Shape} : Tensor d shape → View shape
  | ⟨_, view, _⟩ => view

theorem Tensor.inRange {d : DType} {shape : Shape} : (t : Tensor d shape) → t.view.InRange t.raw
  | ⟨_, _, inRange⟩ => inRange

/-- All that `fn` makes. -/
def Fn.whole {d : DType} {shape : Shape} (fn : Fn d shape) : Tensor d shape :=
  ⟨fn, .id shape, .id shape⟩

/-- A `Fn` of whatever dtype and shape. -/
structure AnyFn where
  {d : DType}
  {shape : Shape}
  fn : Fn d shape

instance {d : DType} {shape : Shape} : Inhabited (Fn d shape) := ⟨.param 0⟩
instance : Inhabited AnyFn := ⟨{ d := .f32, shape := #[], fn := default }⟩

private def TensorsOfShape.reads {args : List DType} {shape : Shape}
  : TensorsOfShape args shape → List AnyFn
  | .nil => []
  | .cons x rest => ⟨x.fn⟩ :: rest.reads

/-- What `fn` reads. -/
def Fn.reads {d : DType} {shape : Shape} : Fn d shape → List AnyFn
  | .param _ => []
  | .map _ xs => xs.reads
  | .remap _ x source target => [⟨x⟩, ⟨source.fn⟩, ⟨target.fn⟩]
  | .scan a b .. => [⟨a.fn⟩, ⟨b.fn⟩]

end Glean

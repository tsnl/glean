import FloatLib.Floats.Formats.BinaryInterchange.Configured.Instances
import FloatLib.Floats.Formats.BinaryInterchange.Configured.Plan.Instances
import FloatLib.Floats.Formats.BinaryInterchange.Configured.Rounding.Runtime

namespace Glean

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
Where each element of a `shape`-shaped tensor is in memory: the one at `coord` is at the address
`offset + ∑ i, coord i * strides[i]`. A negative stride reads an axis from its end.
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
  have size : (shape.eraseAxis axis).size = shape.size - 1 := by simp [Shape.eraseAxis_eq]
  v.through
    (fun i =>
      if before : i.val < axis.val then some ⟨i.val, by omega⟩
      else if after : axis.val < i.val then some ⟨i.val - 1, by omega⟩
      else none)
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
    by_cases before : i.val < axis.val
    · simp [before, Fin.ne_of_lt before, Shape.eraseAxis_eq, Array.getElem_eraseIdx] at below ⊢
      exact below
    · by_cases after : axis.val < i.val
      · simp [before, after, Fin.ne_of_gt after, Shape.eraseAxis_eq, Array.getElem_eraseIdx]
          at below ⊢
        grind
      · obtain rfl : i = axis := Fin.ext (by omega)
        simp at below inside ⊢
        omega

--
-- Scalars
--

class Datatype (α : Type) where
  zero : α
  one : α
  /-- The value as a `Float`, which holds every value of each dtype exactly. -/
  toFloat : α → Float
  /--
  The value nearest a `Float`, rounding to nearest-even for a float and toward zero for an
  integer, which saturates and takes a NaN to zero.
  -/
  ofFloat : Float → α
  /-- The bits a buffer stores for the value, in the low bits of the word. -/
  toBits : α → UInt32
  /-- The value whose bits are the low bits of the word. -/
  ofBits : UInt32 → α

instance : Datatype Float32 where
  zero := 0.0
  one := 1.0
  toFloat := Float32.toFloat
  ofFloat := Float.toFloat32
  toBits := Float32.toBits
  ofBits := Float32.ofBits

instance : Datatype Int32 where
  zero := 0
  one := 1
  toFloat := Int32.toFloat
  ofFloat := Float.toInt32
  toBits := Int32.toUInt32
  ofBits := UInt32.toInt32

instance : Datatype UInt32 where
  zero := 0
  one := 1
  toFloat := UInt32.toFloat
  ofFloat := Float.toUInt32
  toBits := id
  ofBits := id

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

instance : Datatype Float16 where
  zero := 0
  one := 1
  toFloat := Float16.toFloat
  ofFloat := Float16.ofFloat
  toBits x := x.toBits.toUInt32
  ofBits bits := Float16.ofBits bits.toUInt16

/-- The elements of a `shape`-shaped tensor on the host, in row-major order. -/
abbrev Value (α : Type) (shape : Shape) :=
  Vector α shape.numel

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

instance {d : DType} : Datatype d.Host :=
  match d with
  | .f32 => inferInstanceAs (Datatype Float32)
  | .f16 => inferInstanceAs (Datatype Float16)
  | .i32 => inferInstanceAs (Datatype Int32)
  | .u32 => inferInstanceAs (Datatype UInt32)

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

--
-- Primitives
--

structure Ty where
  tensor ::
  dtype : DType
  shape : Shape
deriving DecidableEq, Repr

/--
An operator on `k` values of one dtype. `exp` and `sqrt` are those of the value as an `f32`,
rounded as `Datatype.ofFloat` does, so each dtype has them. A device computes them as an `f32`
too, to within the last bits that WGSL lets its `exp` and `sqrt` be off by.
-/
inductive Op : Nat → Type where
  | neg : Op 1
  | exp : Op 1
  | sqrt : Op 1
  | add : Op 2
  | sub : Op 2
  | mul : Op 2
  | div : Op 2

inductive ReduceOp where
  | add
  | mul
  | max
  | min

/-- How a value of one dtype becomes one of another. -/
inductive Conversion where
  /-- The nearest value: `Datatype.ofFloat` of its `Datatype.toFloat`. -/
  | value
  /-- The value with the same bits: `Datatype.ofBits` of its `Datatype.toBits`. -/
  | bits
deriving BEq

/-- A first-order primitive operator indexed by its operand types and result type. -/
inductive Prim : List Ty → Ty → Type where
  | literal {d : DType} {shape : Shape} (value : Value d.Host shape)
    : Prim [] (.tensor d shape)
  | op {d : DType} {shape : Shape} {k : Nat} (operator : Op k)
    : Prim (List.replicate k (.tensor d shape)) (.tensor d shape)
  | reduce {d : DType} {shape : Shape} (operator : ReduceOp) (axis : Fin shape.size)
    : Prim [.tensor d shape] (.tensor d (shape.eraseAxis axis))
  /-- What `view` reads of the operand, which is C-contiguous and has the shape `raw`. -/
  | view {d : DType} {raw shape : Shape} (view : View shape) (inRange : view.InRange raw)
    : Prim [.tensor d raw] (.tensor d shape)
  /--
  The transpose of reading through `view`, which reads no element twice: each element is the
  operand's that the view reads there, or 0 where it reads none.
  -/
  | scatterAdd {d : DType} {raw shape : Shape} (view : View shape) (inRange : view.InRange raw)
    : Prim [.tensor d shape] (.tensor d raw)
  /-- `1` where the first operand is less than the second, and `0` elsewhere: a mask. -/
  | lt {d : DType} {shape : Shape}
    : Prim [.tensor d shape, .tensor d shape] (.tensor .i32 shape)
  /-- The first of the values where the mask is nonzero, and the second elsewhere. -/
  | select {d : DType} {shape : Shape}
    : Prim [.tensor .i32 shape, .tensor d shape, .tensor d shape] (.tensor d shape)
  | convert {d d' : DType} {shape : Shape} (how : Conversion)
    : Prim [.tensor d shape] (.tensor d' shape)
  /-- Each element is its own coordinate along `axis`. -/
  | coordinate {shape : Shape} (axis : Fin shape.size)
    : Prim [] (.tensor .i32 shape)
  /--
  Each element is the element of the first operand, in row-major order, at the index the second
  holds there, or 0 where that index is outside it.
  -/
  | gather {d : DType} {raw shape : Shape}
    : Prim [.tensor d raw, .tensor .i32 shape] (.tensor d shape)
  /--
  The transpose of `gather` at the second operand's indices: each element is the sum of the first
  operand's elements whose index is its own, in row-major order, so 0 where none is.
  -/
  | scatterAddAt {d : DType} {raw shape : Shape}
    : Prim [.tensor d shape, .tensor .i32 shape] (.tensor d raw)

--
-- Typed positions and lists
--

/-- Type-safe de Bruijn index witnessing that `x` appears in `xs`. -/
inductive Member {α : Type} : α → List α → Type where
  | head {x : α} {xs : List α} : Member x (x :: xs)
  | tail {x y : α} {xs : List α} : Member x xs → Member x (y :: xs)

def Member.position {α : Type} {x : α} {xs : List α} : Member x xs → Nat
  | .head => 0
  | .tail rest => rest.position + 1

/-- One `F x` for each entry `x` of `xs`. -/
inductive HList {α : Type} (F : α → Type) : List α → Type where
  | nil : HList F []
  | cons {x : α} {xs : List α} (head : F x) (tail : HList F xs) : HList F (x :: xs)

def HList.get
    {α : Type}
    {F : α → Type}
    {x : α}
  : {xs : List α} → HList F xs → Member x xs → F x
  | _, .cons head _, .head => head
  | _, .cons _ tail, .tail idx => tail.get idx

def HList.set
    {α : Type}
    {F : α → Type}
    {x : α}
  : {xs : List α} → HList F xs → Member x xs → F x → HList F xs
  | _, .cons _ tail, .head, value => .cons value tail
  | _, .cons head tail, .tail idx, value => .cons head (tail.set idx value)

def HList.append
    {α : Type}
    {F : α → Type}
  : {xs ys : List α} → HList F xs → HList F ys → HList F (xs ++ ys)
  | _, _, .nil, rest => rest
  | _, _, .cons head tail, rest => .cons head (tail.append rest)

def HList.uncons
    {α : Type}
    {F : α → Type}
    {x : α}
    {xs : List α}
  : HList F (x :: xs) → F x × HList F xs
  | .cons head tail => (head, tail)

def HList.split
    {α : Type}
    {F : α → Type}
  : {xs ys : List α} → HList F (xs ++ ys) → HList F xs × HList F ys
  | [], _, rest => (.nil, rest)
  | _ :: _, _, .cons head rest =>
    let (front, back) := rest.split
    (.cons head front, back)

def HList.map
    {α : Type}
    {F G : α → Type}
    (f : {x : α} → F x → G x)
  : {xs : List α} → HList F xs → HList G xs
  | _, .nil => .nil
  | _, .cons head tail => .cons (f head) (tail.map f)

def HList.mapM
    {M : Type → Type}
    [Monad M]
    {α : Type}
    {F G : α → Type}
    (f : {x : α} → F x → M (G x))
  : {xs : List α} → HList F xs → M (HList G xs)
  | _, .nil => pure .nil
  | _, .cons head tail => do pure (.cons (← f head) (← tail.mapM f))

def HList.members {α : Type} : (xs : List α) → HList (fun x => Member x xs) xs
  | [] => .nil
  | _ :: rest => .cons .head ((members rest).map .tail)

def HList.toList
    {α β : Type}
    {F : α → Type}
    (f : {x : α} → F x → β)
  : {xs : List α} → HList F xs → List β
  | _, .nil => []
  | _, .cons head tail => f head :: tail.toList f

--
-- Term
--

/-- One variable of `Γ` for each entry of `tys`. -/
abbrev Vars (Γ : List Ty) : List Ty → Type :=
  HList fun ty => Member ty Γ

/--
What a term may use: the `values` it reads, innermost first, and the `labels` it may recur to, one
for each loop it is in, innermost first, each holding the state types a `recur` must pass.
-/
structure Context where
  values : List Ty
  labels : List (List Ty)

/-- `c` with `tys` bound in front of its values. -/
abbrev Context.bind (c : Context) (tys : List Ty) : Context :=
  { c with values := tys ++ c.values }

/-- `c` inside a loop whose state is `state`: a new label, and the state bound in front. -/
abbrev Context.enter (c : Context) (state : List Ty) : Context :=
  { values := state ++ c.values, labels := state :: c.labels }

/--
Intrinsically typed, lexically scoped first-order IR in let-normal form: each `let_` binds a
saturated primitive applied to variables, and a term ends in an `exit` with its results, in a
`recur`, or in a `branch` between two terms that end it.

A term has several results although every primitive returns one tensor. There is no product
type: a list of values leaves a term together, as the arguments of a call to its continuation.

Continuations are second class, and `loop` is the only block. It runs `body` on `init`, and
`rest` sees the results of the first iteration that does not `recur`, which goes back to the
start of a loop the term is in, by its label, with a new state, in tail position. A loop whose
body never recurs to it runs once: a block that `rest` joins after. `branch` picks one of its two
terms by whether its one-element integer `cond` is nonzero. Nothing bounds the number of
iterations.

`recur` may name any enclosing loop, but `exit` leaves only the closest block, into its `rest`,
which passes the results on with an `exit` of its own. So every block has one way out, and
reverse mode can pull back through `rest` and then through the body. A result that left several
blocks at once would skip their `rest`s by a flag computed inside the body, out of reach of that
rule. A `recur` needs no such care: a term that recurs has no gradient.
-/
inductive Term : Context → List Ty → Type where
  | exit {c : Context} {tys : List Ty} (vars : Vars c.values tys) : Term c tys
  | let_ {c : Context} {args : List Ty} {res : Ty} {tys : List Ty}
      (p : Prim args res)
      (operands : Vars c.values args)
      (body : Term (c.bind [res]) tys)
    : Term c tys
  | branch {c : Context} {tys : List Ty}
      (cond : Member (.tensor .i32 #[]) c.values)
      (ifNonzero ifZero : Term c tys)
    : Term c tys
  | loop {c : Context} {state : List Ty} {outs : List Ty} {tys : List Ty}
      (init : Vars c.values state)
      (body : Term (c.enter state) outs)
      (rest : Term (c.bind outs) tys)
    : Term c tys
  | recur {c : Context} {state : List Ty} {tys : List Ty}
      (label : Member state c.labels)
      (args : Vars c.values state)
    : Term c tys

end Glean

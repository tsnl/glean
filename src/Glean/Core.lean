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
-- Types of tensors
--

/-- The type of one tensor. -/
structure Ty where
  tensor ::
  dtype : DType
  shape : Shape
deriving DecidableEq, Repr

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

def HList.zipWith
    {α : Type}
    {F G H : α → Type}
    (f : {x : α} → F x → G x → H x)
  : {xs : List α} → HList F xs → HList G xs → HList H xs
  | _, .nil, .nil => .nil
  | _, .cons a as, .cons b bs => .cons (f a b) (as.zipWith f bs)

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
-- Scopes
--

/--
The tensors that one binder brings into scope. Reverse mode retraces every step of a `loss`, and
nothing bounds how many steps a loop takes, so nothing in the scope of a loss loops.
-/
structure Frame where
  tys : List Ty
  loss : Bool := false

/--
What is in scope, innermost first: the state of each loop and the parameters of each loss around a
term, then the inputs of the program.
-/
abbrev Context := List Frame

/-- Whether a loop may be in this scope. -/
def Context.loops (Γ : Context) : Bool :=
  Γ.all (!·.loss)

/--
A tensor in scope, read through `view`: the one at `out` of those that `binder` brings, which has
the shape `raw`.
-/
inductive Var : Context → Ty → Type where
  | read {Γ : Context} {frame : Frame} {d : DType} {raw shape : Shape}
      (binder : Member frame Γ)
      (out : Member (.tensor d raw) frame.tys)
      (view : View shape)
      (inRange : view.InRange raw)
    : Var Γ (.tensor d shape)

--
-- Operations
--

/--
What an operator does to one value. `exp` and `sqrt` are those of the value as an `f32`, rounded as
`Datatype.ofFloat` does, so each dtype has them. A device computes them as an `f32` too, to within
the last bits that WGSL lets its `exp` and `sqrt` be off by.
-/
inductive Unary where
  | neg
  | exp
  | sqrt

/-- What an operator does to two values of one dtype. -/
inductive Binary where
  | add
  | sub
  | mul
  | div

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

-- A term holds ops of other scopes than its own, so the scope of an op is an index, no parameter.
set_option inductive.autoPromoteIndices false

/-- One operand for each type of a list. -/
inductive Operands (E : Context → Ty → Type) : Context → List Ty → Type where
  | nil {Γ : Context} : Operands E Γ []
  | cons {Γ : Context} {ty : Ty} {tys : List Ty} (head : E Γ ty) (tail : Operands E Γ tys)
    : Operands E Γ (ty :: tys)

def Operands.ofHList
    {E : Context → Ty → Type}
    {Γ : Context}
  : {tys : List Ty} → HList (E Γ) tys → Operands E Γ tys
  | _, .nil => .nil
  | _, .cons head tail => .cons head (ofHList tail)

def Operands.toHList
    {E : Context → Ty → Type}
    {Γ : Context}
  : {tys : List Ty} → Operands E Γ tys → HList (E Γ) tys
  | _, .nil => .nil
  | _, .cons head tail => .cons head tail.toHList

def Operands.mapM
    {M : Type → Type}
    [Monad M]
    {E E' : Context → Ty → Type}
    {Γ Δ : Context}
    (f : {ty : Ty} → E Γ ty → M (E' Δ ty))
  : {tys : List Ty} → Operands E Γ tys → M (Operands E' Δ tys)
  | _, .nil => pure .nil
  | _, .cons head tail => return .cons (← f head) (← tail.mapM f)

/--
An operation, which makes one or more tensors, each of them C-contiguous. Its operands are `E`, and
its arms and bodies are `B`.
-/
inductive Op (E : Context → Ty → Type) (B : Context → List Ty → Type)
  : Context → List Ty → Type where
  | literal {Γ : Context} {d : DType} {shape : Shape} (value : Value d.Host shape)
    : Op E B Γ [.tensor d shape]
  /-- Each element is its own coordinate along `axis`. -/
  | coordinate {Γ : Context} {shape : Shape} (axis : Fin shape.size)
    : Op E B Γ [.tensor .i32 shape]
  /-- The elements of `x`, which may be a view with gaps between them. -/
  | copy {Γ : Context} {d : DType} {shape : Shape} (x : E Γ (.tensor d shape))
    : Op E B Γ [.tensor d shape]
  | unary {Γ : Context} {d : DType} {shape : Shape} (f : Unary) (x : E Γ (.tensor d shape))
    : Op E B Γ [.tensor d shape]
  | binary {Γ : Context} {d : DType} {shape : Shape} (f : Binary) (x y : E Γ (.tensor d shape))
    : Op E B Γ [.tensor d shape]
  /-- `1` where `x` is less than `y`, and `0` elsewhere: a mask. -/
  | lt {Γ : Context} {d : DType} {shape : Shape} (x y : E Γ (.tensor d shape))
    : Op E B Γ [.tensor .i32 shape]
  /-- `ifNonzero` where `mask` is nonzero, and `ifZero` elsewhere. Both are computed. -/
  | select {Γ : Context} {d : DType} {shape : Shape}
      (mask : E Γ (.tensor .i32 shape))
      (ifNonzero ifZero : E Γ (.tensor d shape))
    : Op E B Γ [.tensor d shape]
  | convert {Γ : Context} {source : DType} {shape : Shape}
      (how : Conversion)
      (d : DType)
      (x : E Γ (.tensor source shape))
    : Op E B Γ [.tensor d shape]
  | reduce {Γ : Context} {d : DType} {shape : Shape}
      (f : ReduceOp)
      (axis : Fin shape.size)
      (x : E Γ (.tensor d shape))
    : Op E B Γ [.tensor d (shape.eraseAxis axis)]
  /--
  Each element is the element of `x`, in row-major order, at the index that `indices` holds there,
  or 0 where that index is outside it.
  -/
  | gather {Γ : Context} {d : DType} {raw shape : Shape}
      (x : E Γ (.tensor d raw))
      (indices : E Γ (.tensor .i32 shape))
    : Op E B Γ [.tensor d shape]
  /--
  The transpose of reading through `into`, which reads no element twice: each element is the one of
  `x` that the view reads there, or 0 where it reads none.
  -/
  | scatterAdd {Γ : Context} {d : DType} {raw shape : Shape}
      (into : View shape)
      (inRange : into.InRange raw)
      (x : E Γ (.tensor d shape))
    : Op E B Γ [.tensor d raw]
  /--
  The transpose of `gather` at `indices`: each element is the sum of the elements of `x` whose
  index is its own, in row-major order, so 0 where none is.
  -/
  | scatterAddAt {Γ : Context} {d : DType} {raw shape : Shape}
      (x : E Γ (.tensor d shape))
      (indices : E Γ (.tensor .i32 shape))
    : Op E B Γ [.tensor d raw]
  /--
  What `ifNonzero` makes if the one element of `flag` is nonzero, and what `ifZero` makes if not.
  The other arm is not computed.
  -/
  | branch {Γ : Context} {outs : List Ty}
      (flag : E Γ (.tensor .i32 #[]))
      (ifNonzero ifZero : B Γ outs)
    : Op E B Γ outs
  /--
  Runs `body` on `init`, and then on each state that it makes, for as long as the flag that it makes
  in front of the state is nonzero. It makes the last state. Nothing bounds how many times it runs.
  -/
  | loop {Γ : Context} {state : List Ty}
      (loops : Γ.loops)
      (init : Operands E Γ state)
      (body : B ({ tys := state } :: Γ) (.tensor .i32 #[] :: state))
    : Op E B Γ state

/-- `op` in the scope `Δ`: `operand` of each operand and `arm` of each arm, or `loop` of a loop. -/
def Op.mapM
    {M : Type → Type}
    [Monad M]
    {E E' : Context → Ty → Type}
    {B B' : Context → List Ty → Type}
    {Γ Δ : Context}
    {outs : List Ty}
    (operand : {ty : Ty} → E Γ ty → M (E' Δ ty))
    (arm : {outs : List Ty} → B Γ outs → M (B' Δ outs))
    (loop : {state : List Ty} → Γ.loops → Operands E Γ state →
      B ({ tys := state } :: Γ) (.tensor .i32 #[] :: state) → M (Op E' B' Δ state))
  : Op E B Γ outs → M (Op E' B' Δ outs)
  | .literal value => pure (.literal value)
  | .coordinate axis => pure (.coordinate axis)
  | .copy x => return .copy (← operand x)
  | .unary f x => return .unary f (← operand x)
  | .binary f x y => return .binary f (← operand x) (← operand y)
  | .lt x y => return .lt (← operand x) (← operand y)
  | .select mask x y => return .select (← operand mask) (← operand x) (← operand y)
  | .convert how d x => return .convert how d (← operand x)
  | .reduce f axis x => return .reduce f axis (← operand x)
  | .gather x indices => return .gather (← operand x) (← operand indices)
  | .scatterAdd into inRange x => return .scatterAdd into inRange (← operand x)
  | .scatterAddAt x indices => return .scatterAddAt (← operand x) (← operand indices)
  | .branch flag a b => return .branch (← operand flag) (← arm a) (← arm b)
  | .loop loops init body => loop loops init body

/-- The operands of `op`, but for what its arms or its body read. -/
def Op.operands
    {E : Context → Ty → Type}
    {B : Context → List Ty → Type}
    {Γ : Context}
    {outs : List Ty}
    (op : Op E B Γ outs)
  : List ((ty : Ty) × E Γ ty) :=
  let collect {ty : Ty} (x : E Γ ty) : StateM (List ((ty : Ty) × E Γ ty)) Unit :=
    modify (⟨ty, x⟩ :: ·)
  let visited := op.mapM (E' := fun _ _ => Unit) (B' := fun _ _ => Unit) (Δ := Γ) collect
    (fun _ => pure ()) (fun loops init _ => return .loop loops (← init.mapM collect) ())
  (visited.run []).2.reverse

--
-- Graphs
--

/-- A de Bruijn index: how many binders out `Δ` is from `Γ`. -/
inductive Index : Context → Context → Type where
  | zero {Γ : Context} : Index Γ Γ
  | succ {Δ Γ : Context} {frame : Frame} (index : Index Δ Γ) : Index Δ (frame :: Γ)

def Index.position {Δ : Context} : {Γ : Context} → Index Δ Γ → Nat
  | _, .zero => 0
  | _, .succ index => index.position + 1

/--
A tensor, as a program is composed: one in scope, or what `view` reads of the result `out` of `op`,
which is `index` binders out. Terms that hold the same op are a graph, which `Glean.Graph` finds.
-/
inductive Term : Context → Ty → Type where
  | var {Γ : Context} {ty : Ty} (x : Var Γ ty) : Term Γ ty
  | read {Δ Γ : Context} {outs : List Ty} {d : DType} {raw shape : Shape}
      (op : Op Term (Operands Term) Δ outs)
      (index : Index Δ Γ)
      (out : Member (.tensor d raw) outs)
      (view : View shape)
      (inRange : view.InRange raw)
    : Term Γ (.tensor d shape)

abbrev Terms : Context → List Ty → Type :=
  Operands Term

abbrev Vars : Context → List Ty → Type :=
  Operands Var

/--
The same graph with each op bound once, by a `let_` that names all it makes, in the block that
computes it. `Glean.Graph` makes one from terms.
-/
inductive Block : Context → List Ty → Type where
  | return {Γ : Context} {outs : List Ty} (results : Vars Γ outs) : Block Γ outs
  | let_ {Γ : Context} {made outs : List Ty}
      (op : Op Var Block Γ made)
      (rest : Block ({ tys := made } :: Γ) outs)
    : Block Γ outs
  /-- Names what `value` makes, which is computed when something in `rest` first reads it. -/
  | lazy {Γ : Context} {made outs : List Ty}
      (value : Block Γ made)
      (rest : Block ({ tys := made } :: Γ) outs)
    : Block Γ outs

end Glean

import FloatLib.Floats.Formats.BinaryInterchange.Configured.Instances
import FloatLib.Floats.Formats.BinaryInterchange.Configured.Plan.Instances
import FloatLib.Floats.Formats.BinaryInterchange.Configured.Rounding.Runtime

namespace Glean

--
-- Perm
--

/-- A permutation of `n` axes, and `inv`, which undoes it. -/
structure Perm (n : Nat) where
  axes : Vector (Fin n) n
  inv : Vector (Fin n) n
  inverts : ∀ i : Fin n, axes[inv[i]] = i

def Perm.swap {n : Nat} (i j : Fin n) : Perm n :=
  let axes := Vector.ofFn fun k => if k = i then j else if k = j then i else k
  { axes, inv := axes, inverts := by intro k; simp [axes]; grind }

#guard (Perm.swap (n := 3) ⟨0, by decide⟩ ⟨2, by decide⟩).axes.toArray.map (·.val) == #[2, 1, 0]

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
Where a view reads one axis of its buffer: at `offset + step * i`, where `i` is the view's
coordinate along its axis `source`, or at `offset` for every element of the view, without one.
-/
structure AxisRead (shape : Shape) where
  source : Option (Fin shape.size)
  offset : Nat := 0
  step : Nat := 1

/--
The view's axis that `read` steps along, if it does: with a step of 0 it reads at `offset` for
every coordinate, as it does without a source.
-/
def AxisRead.along {shape : Shape} (read : AxisRead shape) : Option (Fin shape.size) :=
  if read.step == 0 then none else read.source

/-- How many coordinates `read` has: those of the view's axis `source`, or one, without it. -/
private def AxisRead.count {shape : Shape} (read : AxisRead shape) : Nat :=
  match read.source with
  | none => 1
  | some axis => shape[axis]

/-- `read` is inside an axis of `extent` elements at each of its coordinates. -/
abbrev AxisRead.InRange {shape : Shape} (read : AxisRead shape) (extent : Nat) : Prop :=
  ∀ k < read.count, read.offset + read.step * k < extent

/--
For each axis of a `raw`-shaped buffer, where a `shape`-shaped view reads it, which is inside the
buffer at every element of the view.
-/
structure View (raw shape : Shape) where
  axes : Vector (AxisRead shape) raw.size
  inRange : ∀ j : Fin raw.size, (axes[j]).InRange raw[j]

def View.id (shape : Shape) : View shape shape where
  axes := Vector.ofFn fun i => { source := some i }
  inRange j := by simp [AxisRead.InRange, AxisRead.count]

/-- `m` as a view whose axis `f i` is the axis `i` of `m`, which `same` says has its extent. -/
private def View.rename
    {raw shape renamed : Shape}
    (m : View raw shape)
    (f : Fin shape.size → Fin renamed.size)
    (same : ∀ i, renamed[f i] = shape[i])
  : View raw renamed where
  axes := m.axes.map fun read => { read with source := read.source.map f }
  inRange j := by
    have inRange := m.inRange j
    simp only [AxisRead.InRange, AxisRead.count] at inRange ⊢
    cases source : (m.axes[j]).source <;> simp_all

def View.broadcast
    {raw shape : Shape}
    (m : View raw shape)
    (leading : Shape)
  : View raw (leading ++ shape) :=
  m.rename (fun i => ⟨leading.size + i.val, by simp⟩) (by simp)

/-- `m` with an axis after its own for each of `trailing`, read as one element along it. -/
def View.broadcastTrailing
    {raw shape : Shape}
    (m : View raw shape)
    (trailing : Shape)
  : View raw (shape ++ trailing) :=
  m.rename (fun i => ⟨i.val, by simp; omega⟩) (by simp)

def View.insertBroadcast
    {raw shape : Shape}
    (m : View raw shape)
    (axis : Fin (shape.size + 1))
    (dim : Nat)
  : View raw (shape.insertAxis axis dim) :=
  m.rename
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

def View.permute
    {raw shape : Shape}
    (m : View raw shape)
    (perm : Perm shape.size)
  : View raw (shape.permute perm) :=
  m.rename (fun i => ⟨(perm.inv[i]).val, by simp [Shape.permute]⟩)
    (by
      intro i
      have inverts := perm.inverts i
      simp only [Fin.getElem_fin] at inverts
      simp [Shape.permute, inverts])

/-- `counts[i]` elements of each axis `i`, from `starts[i]` and `steps[i]` apart. -/
def View.narrow
    (shape : Shape)
    (starts counts steps : Vector Nat shape.size)
    (inRange : ∀ i : Fin shape.size, ∀ k < counts[i], starts[i] + steps[i] * k < shape[i])
  : View shape counts.toArray where
  axes := Vector.ofFn fun i =>
    { source := some ⟨i.val, by simp⟩, offset := starts[i], step := steps[i] }
  inRange j := by simpa [AxisRead.InRange, AxisRead.count] using inRange j

/-- The elements at `index` of `axis`, without that axis. -/
def View.pick
    (shape : Shape)
    (axis : Fin shape.size)
    (index : Nat)
    (inRange : index < shape[axis])
  : View shape (shape.eraseAxis axis) where
  axes := Vector.ofFn fun i =>
    have size : (shape.eraseAxis axis).size = shape.size - 1 := by simp [Shape.eraseAxis_eq]
    if before : i.val < axis.val then { source := some ⟨i.val, by omega⟩ }
    else if after : axis.val < i.val then { source := some ⟨i.val - 1, by omega⟩ }
    else { source := none, offset := index }
  inRange j := by
    simp only [AxisRead.InRange, AxisRead.count, Fin.getElem_fin, Vector.getElem_ofFn]
    by_cases before : j.val < axis.val
    · simp [before, Shape.eraseAxis_eq, Array.getElem_eraseIdx]
    · by_cases after : axis.val < j.val
      · simp [before, after, Shape.eraseAxis_eq, Array.getElem_eraseIdx]
        grind
      · have same : j = axis := Fin.ext (by omega)
        simpa [same] using inRange

--
-- Scalars
--

class Datatype (α : Type) where
  zero : α
  one : α
  neg : α → α
  add : α → α → α
  sub : α → α → α
  mul : α → α → α
  div : α → α → α
  lt : α → α → Bool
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

/-- `f` of a value as a `Float`, as the nearest value of its own type. -/
def Datatype.viaFloat {α : Type} [Datatype α] (f : Float → Float) (a : α) : α :=
  ofFloat (f (toFloat a))

instance : Datatype Float32 where
  zero := 0.0
  one := 1.0
  neg a := -a
  add a b := a + b
  sub a b := a - b
  mul a b := a * b
  div a b := a / b
  lt a b := decide (a < b)
  toFloat := Float32.toFloat
  ofFloat := Float.toFloat32
  toBits := Float32.toBits
  ofBits := Float32.ofBits

instance : Datatype Int32 where
  zero := 0
  one := 1
  neg a := -a
  add a b := a + b
  sub a b := a - b
  mul a b := a * b
  div a b := a / b
  lt a b := decide (a < b)
  toFloat := Int32.toFloat
  ofFloat := Float.toInt32
  toBits := Int32.toUInt32
  ofBits := UInt32.toInt32

instance : Datatype UInt32 where
  zero := 0
  one := 1
  neg a := 0 - a
  add a b := a + b
  sub a b := a - b
  mul a b := a * b
  div a b := a / b
  lt a b := decide (a < b)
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
  neg a := -a
  add a b := a + b
  sub a b := a - b
  mul a b := a * b
  div a b := a / b
  lt a b := decide (a < b)
  toFloat := Float16.toFloat
  ofFloat := Float16.ofFloat
  toBits x := x.toBits.toUInt32
  ofBits bits := Float16.ofBits bits.toUInt16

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

/-- A `DType` can be written as its host type: `Tensor Float32 shape` is `Tensor .f32 shape`. -/
instance : CoeDep Type Float32 DType := ⟨.f32⟩
instance : CoeDep Type Float16 DType := ⟨.f16⟩
instance : CoeDep Type Int32 DType := ⟨.i32⟩
instance : CoeDep Type UInt32 DType := ⟨.u32⟩

/-- The values of a tensor of dtype `d` and shape `shape`. -/
abbrev Data (d : DType) (shape : Shape) : Type :=
  Value d.Host shape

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
An operator on `k` values of one dtype. `exp` and `sqrt` are those of the value as a `Float`,
rounded as `Datatype.ofFloat` does, so each dtype has them.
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
  | view {d : DType} {raw shape : Shape} (axes : View raw shape)
    : Prim [.tensor d raw] (.tensor d shape)
  /--
  The transpose of the view through `axes`: each element is the sum of the operand's elements that
  the view reads there, so 0 where it reads none.
  -/
  | scatterAdd {d : DType} {raw shape : Shape} (axes : View raw shape)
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

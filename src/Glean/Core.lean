import FloatLib.Floats.Formats.BinaryInterchange.Configured.Instances
import FloatLib.Floats.Formats.BinaryInterchange.Configured.Plan.Instances

namespace Glean

--
-- Perm
--

/-- A permutation of `n` axes. -/
abbrev Perm (n : Nat) := Vector (Fin n) n

def Perm.swap {n : Nat} (i j : Fin n) : Perm n :=
  Vector.ofFn fun k => if k == i then j else if k == j then i else k

def Perm.apply
    {α : Type}
    {n : Nat}
    (perm : Perm n)
    (v : Vector α n)
  : Vector α n :=
  Vector.ofFn fun i => v[perm[i]]

/-- Inverse permutation mapping each old axis index to its new position. -/
def Perm.inv {n : Nat} (perm : Perm n) : Perm n :=
  Vector.ofFn fun oldAxis =>
    ((List.finRange n).find? fun newAxis => perm[newAxis] == oldAxis).getD oldAxis

#guard ((Perm.swap (n := 3) ⟨0, by decide⟩ ⟨2, by decide⟩).apply
  ⟨#[10, 20, 30], rfl⟩).toArray == #[30, 20, 10]

#guard ((Perm.inv (n := 3)
  ⟨#[⟨1, by decide⟩, ⟨2, by decide⟩, ⟨0, by decide⟩], rfl⟩).toArray.map (·.val)) == #[2, 0, 1]

--
-- Shape
--

abbrev Shape := Array Nat

def Shape.numel (shape : Shape) : Nat :=
  shape.foldl (· * ·) 1

def Shape.tailNumel (shape : Shape) (k : Nat) : Nat :=
  shape.foldl (· * ·) 1 k

def Shape.eraseAxis (shape : Shape) (axis : Fin shape.size) : Shape :=
  shape.eraseIdx axis.val

def Shape.insertAxis
    (shape : Shape)
    (axis : Fin (shape.size + 1))
    (dim : Nat)
  : Shape :=
  shape.insertIdx axis.val dim (Nat.le_of_lt_succ axis.isLt)

def Shape.permute
    (shape : Shape)
    (perm : Perm shape.size)
  : Shape :=
  Array.ofFn fun i : Fin shape.size => shape[perm[i]]

def Shape.swapAxes
    (shape : Shape)
    (i j : Fin shape.size)
  : Shape :=
  shape.permute (Perm.swap i j)

--
-- AxisMap
--

/-- For each axis of a `raw`-shaped buffer, the axis of `shape` supplying its coordinate. -/
structure AxisMap (raw shape : Shape) where
  axes : Vector (Fin shape.size) raw.size

def AxisMap.id (shape : Shape) : AxisMap shape shape where
  axes := Vector.ofFn fun i => i

def AxisMap.broadcast
    {raw shape : Shape}
    (m : AxisMap raw shape)
    (leading : Shape)
  : AxisMap raw (leading ++ shape) where
  axes := m.axes.map fun i => ⟨leading.size + i.val, by simp⟩

def AxisMap.insertBroadcast
    {raw shape : Shape}
    (m : AxisMap raw shape)
    (axis : Fin (shape.size + 1))
    (dim : Nat)
  : AxisMap raw (shape.insertAxis axis dim) where
  axes := m.axes.map fun i =>
    if i.val < axis.val then
      ⟨i.val, by simp [Shape.insertAxis]⟩
    else
      ⟨i.val + 1, by simp [Shape.insertAxis]⟩

def AxisMap.permute
    {raw shape : Shape}
    (m : AxisMap raw shape)
    (perm : Perm shape.size)
  : AxisMap raw (shape.permute perm) where
  axes :=
    let inv := perm.inv
    m.axes.map fun i => ⟨(inv[i]).val, by simp [Shape.permute]⟩

def AxisMap.compose
    {raw mid out : Shape}
    (outer : AxisMap mid out)
    (inner : AxisMap raw mid)
  : AxisMap raw out where
  axes := inner.axes.map fun k => outer.axes[k]

def AxisMap.isIdentity {raw shape : Shape} (m : AxisMap raw shape) : Bool :=
  raw == shape && (List.finRange raw.size).all fun j => (m.axes[j]).val == j.val

def AxisMap.beq {r1 s1 r2 s2 : Shape} (a : AxisMap r1 s1) (b : AxisMap r2 s2) : Bool :=
  r1 == r2 && s1 == s2 && a.axes.toArray.map (·.val) == b.axes.toArray.map (·.val)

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
  /-- Whether a loop whose condition is this value goes on: so for a NaN, and not for `-0`. -/
  nonzero : α → Bool

instance : Datatype Float32 where
  zero := 0.0
  one := 1.0
  neg a := -a
  add a b := a + b
  sub a b := a - b
  mul a b := a * b
  div a b := a / b
  lt a b := decide (a < b)
  nonzero a := a != 0

instance : Datatype Int32 where
  zero := 0
  one := 1
  neg a := -a
  add a b := a + b
  sub a b := a - b
  mul a b := a * b
  div a b := a / b
  lt a b := decide (a < b)
  nonzero a := a != 0

instance : Datatype UInt32 where
  zero := 0
  one := 1
  neg a := 0 - a
  add a b := a + b
  sub a b := a - b
  mul a b := a * b
  div a b := a / b
  lt a b := decide (a < b)
  nonzero a := a != 0

/-- IEEE 754 binary16 (5 exponent bits, 10 fraction bits). -/
abbrev Float16 := FloatLib.Floats.Binary16

def Float16.toBits (x : Float16) : UInt16 :=
  (FloatLib.Floats.ExecFloat.Binary.toNatBits x).toUInt16

def Float16.ofBits (bits : UInt16) : Float16 :=
  FloatLib.Floats.ExecFloat.Binary.ofNatBits bits.toNat

instance : Datatype Float16 where
  zero := 0
  one := 1
  neg a := -a
  add a b := a + b
  sub a b := a - b
  mul a b := a * b
  div a b := a / b
  lt a b := decide (a < b)
  nonzero a := a.toBits &&& 0x7fff != 0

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

/-- A `DType` can be written as its host type: `Tensor σ Float32 shape` is `Tensor σ .f32 shape`. -/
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

inductive Op : Nat → Type where
  | neg : Op 1
  | abs : Op 1
  | relu : Op 1
  | step : Op 1
  | sign : Op 1
  | add : Op 2
  | sub : Op 2
  | mul : Op 2
  | div : Op 2
  /-- One where the first operand is less than the second, and zero elsewhere. -/
  | lt : Op 2

inductive ReduceOp where
  | add
  | mul
  | max
  | min

/-- A first-order primitive operator indexed by its operand types and result type. -/
inductive Prim : List Ty → Ty → Type where
  | literal {d : DType} {shape : Shape} (value : Value d.Host shape)
    : Prim [] (.tensor d shape)
  | op {d : DType} {shape : Shape} {k : Nat} (operator : Op k)
    : Prim (List.replicate k (.tensor d shape)) (.tensor d shape)
  | reduce {d : DType} {shape : Shape} (operator : ReduceOp) (axis : Fin shape.size)
    : Prim [.tensor d shape] (.tensor d (shape.eraseAxis axis))
  | view {d : DType} {raw shape : Shape} (axes : AxisMap raw shape)
    : Prim [.tensor d raw] (.tensor d shape)

--
-- Typed positions and lists
--

/-- Type-safe de Bruijn index witnessing that `x` appears in `xs`. -/
inductive Member {α : Type} : α → List α → Type where
  | head {x : α} {xs : List α} : Member x (x :: xs)
  | tail {x y : α} {xs : List α} : Member x xs → Member x (y :: xs)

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
Whether running a term is sure to end. A `total` term has no `loop`, so it runs each of its
bindings once and ends. Nothing bounds how long an `unbounded` term runs, and it may never end.
-/
inductive Totality where
  | total
  | unbounded

/--
Intrinsically typed, lexically scoped first-order IR in let-normal form: each `let_` binds a
saturated primitive applied to variables, and the body ends in its results.

A term has several results although every primitive returns one tensor. There is no product
type, and the outputs of a staged function share its bindings, so they leave together at the tail.

`loop` is Elgot iteration, with the sum that says whether to go on written as a flag beside the
state: `init` and `body` each give a state and, at its head, a one-element tensor. While that flag
is nonzero, `body` of the state gives the next flag and state, and `rest` sees the state the flag
stopped at. Nothing bounds the number of iterations, so a term with a `loop` is `unbounded`, and
what needs a term to end takes a `total` one. No term is a function: the only jump is back to the
loop a term is already in.
-/
inductive Term : Totality → List Ty → List Ty → Type where
  | results {t : Totality} {Γ : List Ty} {tys : List Ty} (vars : Vars Γ tys) : Term t Γ tys
  | let_ {t : Totality} {Γ : List Ty} {args : List Ty} {res : Ty} {tys : List Ty}
      (p : Prim args res)
      (operands : Vars Γ args)
      (body : Term t (res :: Γ) tys)
    : Term t Γ tys
  | loop {Γ : List Ty} {state : List Ty} {d : DType} {tys : List Ty}
      (init : Vars Γ (.tensor d #[] :: state))
      (body : Term .unbounded (state ++ Γ) (.tensor d #[] :: state))
      (rest : Term .unbounded (state ++ Γ) tys)
    : Term .unbounded Γ tys

end Glean

import Glean.Tensor.Perm

namespace Glean.Tensor.Basic

open Glean.Tensor.Perm

--
-- Shape
--

abbrev Shape := Array Nat

def Shape.numel (shape : Shape) : Nat :=
  shape.foldl (· * ·) 1

def Shape.eraseAxis (shape : Shape) (axis : Fin shape.size) : Shape :=
  shape.eraseIdx axis.val

def Shape.insertAxis
    (shape : Shape)
    (axis : Fin (shape.size + 1))
    (dim : Nat)
  : Shape :=
  shape.insertIdx axis.val dim (Nat.le_of_lt_succ axis.isLt)

def Shape.tailNumel (shape : Shape) (k : Nat) : Nat :=
  shape.foldl (· * ·) 1 k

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
-- Index
--

/-- A valid multi-dimensional coordinate into `shape`. -/
abbrev Index (shape : Shape) :=
  (i : Fin shape.size) → Fin shape[i]

def Index.permute
    {shape : Shape}
    (idx : Index shape)
    (perm : Perm shape.size)
  : Index (shape.permute perm) :=
  fun i =>
    let j : Fin shape.size := ⟨i.val, by simpa [Shape.permute] using i.isLt⟩
    let coord := idx perm[j]
    ⟨coord.val, by
      change coord.val < (shape.permute perm)[i.val]
      simp [Shape.permute]
      exact coord.isLt⟩

def Index.swapAxes
    {shape : Shape}
    (idx : Index shape)
    (i j : Fin shape.size)
  : Index (shape.swapAxes i j) :=
  idx.permute (Perm.swap i j)

--
-- Accessor
--

/-- Strided memory layout reading a `shape`-shaped logical view from a flat buffer. -/
structure Accessor (shape : Shape) where
  offset : Nat
  pitch : Vector Nat shape.size

def Accessor.linearIndex
    {shape : Shape}
    (acc : Accessor shape)
    (idx : Index shape)
  : Nat :=
  Fin.foldl shape.size (fun sum i => sum + (idx i).val * acc.pitch[i]) acc.offset

/-- Every valid coordinate maps inside a flat buffer of length `bufSize`. -/
def Accessor.InBounds {shape : Shape} (acc : Accessor shape) (bufSize : Nat) : Prop :=
  ∀ idx : Index shape, acc.linearIndex idx < bufSize

def Accessor.contiguous (shape : Shape) : Accessor shape where
  offset := 0
  pitch := Vector.ofFn fun i => shape.tailNumel (i.val + 1)

def Accessor.broadcast
    {shape : Shape}
    (acc : Accessor shape)
    (leading : Shape)
  : Accessor (leading ++ shape) where
  offset := acc.offset
  pitch := Vector.ofFn fun i =>
    if h : i.val < leading.size then
      0
    else
      acc.pitch[i.val - leading.size]'(by
        have := i.isLt
        simp only [Array.size_append] at this
        omega)

def Accessor.insertBroadcast
    {shape : Shape}
    (acc : Accessor shape)
    (axis : Fin (shape.size + 1))
    (dim : Nat)
  : Accessor (shape.insertAxis axis dim) where
  offset := acc.offset
  pitch :=
    (acc.pitch.insertIdx axis.val 0 (Nat.le_of_lt_succ axis.isLt)).cast
      (by simp [Shape.insertAxis])

def Accessor.permute
    {shape : Shape}
    (acc : Accessor shape)
    (perm : Perm shape.size)
  : Accessor (shape.permute perm) where
  offset := acc.offset
  pitch := (perm.apply acc.pitch).cast (by simp [Shape.permute])

def Accessor.swapAxes
    {shape : Shape}
    (acc : Accessor shape)
    (i j : Fin shape.size)
  : Accessor (shape.swapAxes i j) :=
  acc.permute (Perm.swap i j)

def Accessor.sliceAxis
    {shape : Shape}
    (acc : Accessor shape)
    (axis : Fin shape.size)
    (start len : Nat)
  : Accessor (shape.set axis len) where
  offset := acc.offset + start * acc.pitch[axis]
  pitch := acc.pitch.cast (by simp)

--
-- Datatype and Value
--

class Datatype (α : Type) where
  byteSize : Nat
  zero : α
  one : α
  neg : α → α
  add : α → α → α
  sub : α → α → α
  mul : α → α → α
  div : α → α → α
  lt : α → α → Bool

instance : Datatype Float32 where
  byteSize := 4
  zero := 0.0
  one := 1.0
  neg a := -a
  add a b := a + b
  sub a b := a - b
  mul a b := a * b
  div a b := a / b
  lt a b := decide (a < b)

instance : Datatype Int where
  byteSize := 8
  zero := 0
  one := 1
  neg a := -a
  add a b := a + b
  sub a b := a - b
  mul a b := a * b
  div a b := a / b
  lt a b := decide (a < b)

abbrev Value (DType : Type) [Datatype DType] (shape : Shape) :=
  Vector DType shape.numel

--
-- Operators
--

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

inductive ReduceOp where
  | add
  | mul
  | max
  | min

--
-- Node and Tensor
--

mutual
  /-- A compute node that writes a dense, C-contiguous buffer of shape `shape`. -/
  inductive Node (DType : Type) [Datatype DType] : Shape → Type where
    | literal {shape : Shape} (value : Value DType shape) : Node DType shape
    | input {shape : Shape} (id : Nat) : Node DType shape
    | elementwise
        {shape : Shape}
        {k : Nat}
        (operator : Op k)
        (inputs : Fin k → Tensor DType shape)
      : Node DType shape
    | reduce
        {inputShape : Shape}
        (input : Tensor DType inputShape)
        (operator : ReduceOp)
        (axis : Fin inputShape.size)
      : Node DType (inputShape.eraseAxis axis)

  /-- Zero-copy logical view over a C-contiguous `Node` buffer. -/
  inductive Tensor (DType : Type) [Datatype DType] : Shape → Type where
    | mk
        {rawShape viewShape : Shape}
        (node : Node DType rawShape)
        (accessor : Accessor viewShape)
      : Tensor DType viewShape
end

def Tensor.ofNode
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (node : Node DType shape)
  : Tensor DType shape :=
  .mk node (.contiguous shape)

def Tensor.literal
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (value : Value DType shape)
  : Tensor DType shape :=
  .ofNode (.literal value)

def Tensor.input
    {DType : Type}
    [Datatype DType]
    (shape : Shape)
    (id : Nat)
  : Tensor DType shape :=
  .ofNode (.input id)

def Tensor.broadcast
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (t : Tensor DType shape)
    (leading : Shape)
  : Tensor DType (leading ++ shape) :=
  match t with
  | .mk node acc => .mk node (acc.broadcast leading)

def Tensor.insertBroadcast
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (t : Tensor DType shape)
    (axis : Fin (shape.size + 1))
    (dim : Nat)
  : Tensor DType (shape.insertAxis axis dim) :=
  match t with
  | .mk node acc => .mk node (acc.insertBroadcast axis dim)

def Tensor.permute
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (t : Tensor DType shape)
    (perm : Perm shape.size)
  : Tensor DType (shape.permute perm) :=
  match t with
  | .mk node acc => .mk node (acc.permute perm)

def Tensor.swapAxes
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (t : Tensor DType shape)
    (i j : Fin shape.size)
  : Tensor DType (shape.swapAxes i j) :=
  t.permute (Perm.swap i j)

def Tensor.sliceAxis
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (t : Tensor DType shape)
    (axis : Fin shape.size)
    (start len : Nat)
  : Tensor DType (shape.set axis len) :=
  match t with
  | .mk node acc => .mk node (acc.sliceAxis axis start len)

--
-- Elementwise builders
--

def Tensor.unary
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (op : Op 1)
    (x : Tensor DType shape)
  : Tensor DType shape :=
  .ofNode <| .elementwise op fun
    | ⟨0, _⟩ => x

def Tensor.binary
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (op : Op 2)
    (a b : Tensor DType shape)
  : Tensor DType shape :=
  .ofNode <| .elementwise op fun
    | ⟨0, _⟩ => a
    | ⟨1, _⟩ => b

instance {DType : Type} [Datatype DType] {shape : Shape} : Neg (Tensor DType shape) :=
  ⟨.unary .neg⟩

instance {DType : Type} [Datatype DType] {shape : Shape} : Add (Tensor DType shape) :=
  ⟨.binary .add⟩

instance {DType : Type} [Datatype DType] {shape : Shape} : Sub (Tensor DType shape) :=
  ⟨.binary .sub⟩

instance {DType : Type} [Datatype DType] {shape : Shape} : Mul (Tensor DType shape) :=
  ⟨.binary .mul⟩

instance {DType : Type} [Datatype DType] {shape : Shape} : Div (Tensor DType shape) :=
  ⟨.binary .div⟩

/-- `value` at every coordinate of `shape`: one scalar, broadcast without a copy. -/
def Tensor.fill
    {DType : Type}
    [Datatype DType]
    (shape : Shape)
    (value : DType)
  : Tensor DType shape :=
  let scalar : Tensor DType #[] := .literal ⟨#[value], rfl⟩
  (Array.append_empty : shape ++ #[] = shape) ▸ scalar.broadcast shape

def Tensor.sum
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (t : Tensor DType shape)
  : Tensor DType #[] :=
  if h : 0 < shape.size then
    (Tensor.ofNode (.reduce t .add ⟨0, h⟩)).sum
  else
    Array.eq_empty_of_size_eq_zero (Nat.eq_zero_of_not_pos h) ▸ t
termination_by shape.size
decreasing_by simp [Shape.eraseAxis]; omega

end Glean.Tensor.Basic

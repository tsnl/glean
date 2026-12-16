import Std

namespace Glean

abbrev Shape := Array Nat

def Shape.numel (shape : Shape) : Nat :=
  shape.foldl (· * ·) 1

def Shape.eraseAxis (shape : Shape) (axis : Fin shape.size) : Shape :=
  shape.eraseIdx axis.val

def Shape.tailNumel (shape : Shape) (k : Nat) : Nat :=
  (shape.toList.drop k).foldl (· * ·) 1

def Shape.permute
    (shape : Shape)
    (perm : Vector (Fin shape.size) shape.size)
  : Shape :=
  Array.ofFn fun i : Fin shape.size => shape[perm[i]]

/-- A valid multi-dimensional coordinate into `shape`. -/
abbrev Index (shape : Shape) :=
  (i : Fin shape.size) → Fin shape[i]

/-- Strided memory layout reading a `shape`-shaped logical view from a flat buffer. -/
structure Accessor (shape : Shape) where
  offset : Nat
  pitch : Vector Nat shape.size

def Accessor.linearIndex
    {shape : Shape}
    (acc : Accessor shape)
    (idx : Index shape)
  : Nat :=
  acc.offset + ((List.finRange shape.size).map fun i => (idx i).val * acc.pitch[i]).sum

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

def Accessor.permute
    {shape : Shape}
    (acc : Accessor shape)
    (perm : Vector (Fin shape.size) shape.size)
  : Accessor (shape.permute perm) where
  offset := acc.offset
  pitch := Vector.ofFn fun i =>
    let j : Fin shape.size := ⟨i.val, by simpa [Shape.permute] using i.isLt⟩
    acc.pitch[perm[j]]

def Accessor.sliceAxis
    {shape : Shape}
    (acc : Accessor shape)
    (axis : Fin shape.size)
    (start len : Nat)
  : Accessor (shape.set axis len) where
  offset := acc.offset + start * acc.pitch[axis]
  pitch := acc.pitch.cast (by simp)

class Datatype (α : Type) where
  byteSize : Nat
  zero : α

abbrev Value (DType : Type) (shape : Shape) [Datatype DType] :=
  Vector DType shape.numel

inductive Op : Nat → Type where
  | neg : Op 1
  | abs : Op 1
  | add : Op 2
  | sub : Op 2
  | mul : Op 2
  | div : Op 2

inductive ReduceOp where
  | add
  | mul
  | max
  | min

mutual
  /-- A compute node that writes a dense, C-contiguous buffer of shape `shape`. -/
  inductive Node (DType : Type) [Datatype DType] : Shape → Type where
    | literal {shape : Shape} (value : Value DType shape) : Node DType shape
    | elementwise
        {shape : Shape}
        {k : Nat}
        (operator : Op k)
        (inputs : Fin k → View DType shape)
      : Node DType shape
    | reduce
        {inputShape : Shape}
        (input : View DType inputShape)
        (operator : ReduceOp)
        (axis : Fin inputShape.size)
      : Node DType (inputShape.eraseAxis axis)

  /-- Zero-copy logical view over a C-contiguous `Node` buffer. -/
  inductive View (DType : Type) [Datatype DType] : Shape → Type where
    | mk
        {rawShape viewShape : Shape}
        (node : Node DType rawShape)
        (accessor : Accessor viewShape)
      : View DType viewShape
end

def View.ofNode
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (node : Node DType shape)
  : View DType shape :=
  .mk node (.contiguous shape)

def View.broadcast
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (v : View DType shape)
    (leading : Shape)
  : View DType (leading ++ shape) :=
  match v with
  | .mk node acc => .mk node (acc.broadcast leading)

def View.permute
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (v : View DType shape)
    (perm : Vector (Fin shape.size) shape.size)
  : View DType (shape.permute perm) :=
  match v with
  | .mk node acc => .mk node (acc.permute perm)

def View.swapAxes
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (v : View DType shape)
    (i j : Fin shape.size)
  : View DType (shape.permute (Vector.ofFn fun k =>
      if k == i then j else if k == j then i else k)) :=
  v.permute (Vector.ofFn fun k => if k == i then j else if k == j then i else k)

def View.sliceAxis
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (v : View DType shape)
    (axis : Fin shape.size)
    (start len : Nat)
  : View DType (shape.set axis len) :=
  match v with
  | .mk node acc => .mk node (acc.sliceAxis axis start len)

end Glean

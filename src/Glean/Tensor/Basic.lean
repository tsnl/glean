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
  zero : α
  one : α
  neg : α → α
  add : α → α → α
  sub : α → α → α
  mul : α → α → α
  div : α → α → α
  lt : α → α → Bool

instance : Datatype Float32 where
  zero := 0.0
  one := 1.0
  neg a := -a
  add a b := a + b
  sub a b := a - b
  mul a b := a * b
  div a b := a / b
  lt a b := decide (a < b)

instance : Datatype Int where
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
-- Tensor, Node, and Graph
--

abbrev NodeId := Nat

/-- A zero-copy view, through `accessor`, of the dense buffer that node `id` writes. -/
structure Tensor (DType : Type) (shape : Shape) where
  {raw : Shape}
  id : NodeId
  accessor : Accessor shape

/-- A compute node that writes a dense, C-contiguous buffer. Its operands view earlier nodes. -/
inductive Node (In : Shape → Type) (DType : Type) [Datatype DType] : Shape → Type where
  | literal {shape : Shape} (value : Value DType shape) : Node In DType shape
  | input {shape : Shape} (name : In shape) : Node In DType shape
  | elementwise
      {shape : Shape}
      {k : Nat}
      (operator : Op k)
      (inputs : Fin k → Tensor DType shape)
    : Node In DType shape
  | reduce
      {inputShape : Shape}
      (input : Tensor DType inputShape)
      (operator : ReduceOp)
      (axis : Fin inputShape.size)
    : Node In DType (inputShape.eraseAxis axis)

/-- Nodes in the order they were built, so every operand views an earlier node. -/
structure Graph (In : Shape → Type) (DType : Type) [Datatype DType] where
  nodes : Array ((shape : Shape) × Node In DType shape)

--
-- Views
--

/-- The whole buffer of node `id`. -/
def Tensor.ofId {DType : Type} {shape : Shape} (id : NodeId) : Tensor DType shape :=
  { raw := shape, id, accessor := .contiguous shape }

def Tensor.broadcast
    {DType : Type}
    {shape : Shape}
    (t : Tensor DType shape)
    (leading : Shape)
  : Tensor DType (leading ++ shape) :=
  { raw := t.raw, id := t.id, accessor := t.accessor.broadcast leading }

def Tensor.insertBroadcast
    {DType : Type}
    {shape : Shape}
    (t : Tensor DType shape)
    (axis : Fin (shape.size + 1))
    (dim : Nat)
  : Tensor DType (shape.insertAxis axis dim) :=
  { raw := t.raw, id := t.id, accessor := t.accessor.insertBroadcast axis dim }

def Tensor.permute
    {DType : Type}
    {shape : Shape}
    (t : Tensor DType shape)
    (perm : Perm shape.size)
  : Tensor DType (shape.permute perm) :=
  { raw := t.raw, id := t.id, accessor := t.accessor.permute perm }

def Tensor.swapAxes
    {DType : Type}
    {shape : Shape}
    (t : Tensor DType shape)
    (i j : Fin shape.size)
  : Tensor DType (shape.swapAxes i j) :=
  t.permute (Perm.swap i j)

def Tensor.sliceAxis
    {DType : Type}
    {shape : Shape}
    (t : Tensor DType shape)
    (axis : Fin shape.size)
    (start len : Nat)
  : Tensor DType (shape.set axis len) :=
  { raw := t.raw, id := t.id, accessor := t.accessor.sliceAxis axis start len }

--
-- Building graphs
--

/-- Appends nodes to a graph; a pass that can fail throws in `Except String`. -/
abbrev Build (In : Shape → Type) (DType : Type) [Datatype DType] :=
  StateT (Graph In DType) (Except String)

def emit
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (node : Node In DType shape)
  : Build In DType (Tensor DType shape) :=
  modifyGet fun graph => (.ofId graph.nodes.size, { nodes := graph.nodes.push ⟨shape, node⟩ })

def Tensor.unary
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (op : Op 1)
    (x : Tensor DType shape)
  : Build In DType (Tensor DType shape) :=
  emit <| .elementwise op fun
    | ⟨0, _⟩ => x

def Tensor.binary
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (op : Op 2)
    (a b : Tensor DType shape)
  : Build In DType (Tensor DType shape) :=
  emit <| .elementwise op fun
    | ⟨0, _⟩ => a
    | ⟨1, _⟩ => b

def Tensor.neg
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (x : Tensor DType shape)
  : Build In DType (Tensor DType shape) :=
  x.unary .neg

def Tensor.add
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (a b : Tensor DType shape)
  : Build In DType (Tensor DType shape) :=
  a.binary .add b

def Tensor.sub
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (a b : Tensor DType shape)
  : Build In DType (Tensor DType shape) :=
  a.binary .sub b

def Tensor.mul
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (a b : Tensor DType shape)
  : Build In DType (Tensor DType shape) :=
  a.binary .mul b

def Tensor.div
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (a b : Tensor DType shape)
  : Build In DType (Tensor DType shape) :=
  a.binary .div b

def Tensor.reduce
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (t : Tensor DType shape)
    (op : ReduceOp)
    (axis : Fin shape.size)
  : Build In DType (Tensor DType (shape.eraseAxis axis)) :=
  emit (.reduce t op axis)

/-- `value` at every coordinate of `shape`: one scalar, broadcast without a copy. -/
def Tensor.fill
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    (shape : Shape)
    (value : DType)
  : Build In DType (Tensor DType shape) := do
  let scalar : Tensor DType #[] ← emit (.literal ⟨#[value], rfl⟩)
  pure ((Array.append_empty : shape ++ #[] = shape) ▸ scalar.broadcast shape)

def Tensor.sum
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (t : Tensor DType shape)
  : Build In DType (Tensor DType #[]) :=
  if h : 0 < shape.size then do
    let reduced ← t.reduce .add ⟨0, h⟩
    reduced.sum
  else
    pure (Array.eq_empty_of_size_eq_zero (Nat.eq_zero_of_not_pos h) ▸ t)
termination_by shape.size
decreasing_by simp [Shape.eraseAxis]; omega

end Glean.Tensor.Basic

import Glean.Tensor.Perm

namespace Glean.Tensor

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

instance : Datatype Int32 where
  zero := 0
  one := 1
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

abbrev Value (DType : Type) (shape : Shape) :=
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
-- Symbolic tensor graph
--

abbrev NodeId := Nat

/-- A zero-copy view, through `accessor`, of graph node `id`'s contiguous buffer. -/
structure Tensor (In : Shape → Type) (DType : Type) (shape : Shape) where
  raw : Shape
  id : NodeId
  accessor : Accessor shape

def Tensor.ofNode
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (id : NodeId)
  : Tensor In DType shape :=
  { raw := shape, id, accessor := .contiguous shape }

def Tensor.broadcast
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (t : Tensor In DType shape)
    (leading : Shape)
  : Tensor In DType (leading ++ shape) :=
  { raw := t.raw, id := t.id, accessor := t.accessor.broadcast leading }

def Tensor.insertBroadcast
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (t : Tensor In DType shape)
    (axis : Fin (shape.size + 1))
    (dim : Nat)
  : Tensor In DType (shape.insertAxis axis dim) :=
  { raw := t.raw, id := t.id, accessor := t.accessor.insertBroadcast axis dim }

def Tensor.permute
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (t : Tensor In DType shape)
    (perm : Perm shape.size)
  : Tensor In DType (shape.permute perm) :=
  { raw := t.raw, id := t.id, accessor := t.accessor.permute perm }

def Tensor.swapAxes
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (t : Tensor In DType shape)
    (i j : Fin shape.size)
  : Tensor In DType (shape.swapAxes i j) :=
  t.permute (Perm.swap i j)

/-- One primitive tensor operation whose operands view earlier graph nodes. -/
inductive Prim (In : Shape → Type) (DType : Type) : Shape → Type where
  | literal {shape : Shape} (value : Value DType shape) : Prim In DType shape
  | elementwise
      {shape : Shape}
      {k : Nat}
      (operator : Op k)
      (inputs : Fin k → Tensor In DType shape)
    : Prim In DType shape
  | reduce
      {inputShape : Shape}
      (input : Tensor In DType inputShape)
      (operator : ReduceOp)
      (axis : Fin inputShape.size)
    : Prim In DType (inputShape.eraseAxis axis)

def Prim.operandIds
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
  : Prim In DType shape → List NodeId
  | .literal _ => []
  | .elementwise _ inputs => List.ofFn fun i => (inputs i).id
  | .reduce input _ _ => [input.id]

/-- A graph input, or a primitive whose operands view earlier nodes. -/
inductive Node (In : Shape → Type) (DType : Type) : Shape → Type where
  | input {shape : Shape} (name : In shape) : Node In DType shape
  | prim {shape : Shape} (p : Prim In DType shape) : Node In DType shape

/-- Nodes in the order they were built, so every operand views an earlier node. -/
structure Graph (In : Shape → Type) (DType : Type) where
  nodes : Array ((shape : Shape) × Node In DType shape)

/-- Appends nodes to a graph; passes that can fail throw in `Except String`. -/
abbrev Build (In : Shape → Type) (DType : Type) :=
  StateT (Graph In DType) (Except String)

def Graph.emit
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (node : Node In DType shape)
  : Build In DType (Tensor In DType shape) :=
  modifyGet fun graph =>
    (.ofNode graph.nodes.size, { nodes := graph.nodes.push ⟨shape, node⟩ })

def Graph.input
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (name : In shape)
  : Build In DType (Tensor In DType shape) :=
  Graph.emit (.input name)

--
-- Node-indexed tables
--

/-- Sparse per-node storage keyed by `NodeId`, with runtime shape check on read. -/
abbrev NodeMap (F : Shape → Type) :=
  Array (Option ((shape : Shape) × F shape))

def NodeMap.empty {F : Shape → Type} (size : Nat) : NodeMap F :=
  Array.replicate size none

def NodeMap.read?
    {F : Shape → Type}
    {shape : Shape}
    (map : NodeMap F)
    (id : NodeId)
  : Except String (Option (F shape)) :=
  match map[id]? with
  | some (some ⟨entryShape, value⟩) =>
    if h : entryShape = shape then .ok (some (h ▸ value))
    else .error s!"node {id} has shape {entryShape}, not {shape}"
  | _ => .ok none

def NodeMap.set
    {F : Shape → Type}
    {shape : Shape}
    (map : NodeMap F)
    (id : NodeId)
    (value : F shape)
  : NodeMap F :=
  map.set! id (some ⟨shape, value⟩)

end Glean.Tensor

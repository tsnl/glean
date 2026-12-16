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
-- Tensor
--

/-- A zero-copy view, through `accessor`, of a dense, C-contiguous buffer `storage`. -/
structure Tensor (S : Shape → Type) (shape : Shape) where
  {raw : Shape}
  storage : S raw
  accessor : Accessor shape

def Tensor.ofStorage {S : Shape → Type} {shape : Shape} (storage : S shape) : Tensor S shape :=
  { storage, accessor := .contiguous shape }

/-- The same view of a buffer held another way. -/
def Tensor.withStorage
    {S T : Shape → Type}
    {shape : Shape}
    (t : Tensor S shape)
    (storage : T t.raw)
  : Tensor T shape :=
  { storage, accessor := t.accessor }

--
-- Views
--

def Tensor.broadcast
    {S : Shape → Type}
    {shape : Shape}
    (t : Tensor S shape)
    (leading : Shape)
  : Tensor S (leading ++ shape) :=
  { storage := t.storage, accessor := t.accessor.broadcast leading }

def Tensor.insertBroadcast
    {S : Shape → Type}
    {shape : Shape}
    (t : Tensor S shape)
    (axis : Fin (shape.size + 1))
    (dim : Nat)
  : Tensor S (shape.insertAxis axis dim) :=
  { storage := t.storage, accessor := t.accessor.insertBroadcast axis dim }

def Tensor.permute
    {S : Shape → Type}
    {shape : Shape}
    (t : Tensor S shape)
    (perm : Perm shape.size)
  : Tensor S (shape.permute perm) :=
  { storage := t.storage, accessor := t.accessor.permute perm }

def Tensor.swapAxes
    {S : Shape → Type}
    {shape : Shape}
    (t : Tensor S shape)
    (i j : Fin shape.size)
  : Tensor S (shape.swapAxes i j) :=
  t.permute (Perm.swap i j)

def Tensor.sliceAxis
    {S : Shape → Type}
    {shape : Shape}
    (t : Tensor S shape)
    (axis : Fin shape.size)
    (start len : Nat)
  : Tensor S (shape.set axis len) :=
  { storage := t.storage, accessor := t.accessor.sliceAxis axis start len }

--
-- Reading a view
--

private theorem foldl_mul_zero (l : List Nat) : l.foldl (· * ·) 0 = 0 := by
  induction l with
  | nil => rfl
  | cons _ _ ih => simpa using ih

private theorem dim_pos_of_numel_pos
    (shape : Shape)
    (h : 0 < shape.numel)
    (i : Fin shape.size)
  : 0 < shape[i] := by
  apply Nat.pos_of_ne_zero
  intro hzero
  have hmem : 0 ∈ shape.toList := by
    rw [← hzero]
    exact Array.getElem_mem_toList i.isLt
  rcases List.append_of_mem hmem with ⟨l₁, l₂, hlist⟩
  have hnumel : shape.numel = 0 := by
    rw [Shape.numel, ← Array.foldl_toList, hlist, List.foldl_append, List.foldl_cons,
      Nat.mul_zero, foldl_mul_zero]
  omega

/-- Decode a C-contiguous flat index into a multi-dimensional coordinate. -/
private def decodeIndex (shape : Shape) (flat : Fin shape.numel) : Index shape :=
  fun i =>
    have hpos : 0 < shape[i] :=
      dim_pos_of_numel_pos shape (Nat.lt_of_le_of_lt (Nat.zero_le _) flat.isLt) i
    ⟨(flat.val / shape.tailNumel (i.val + 1)) % shape[i], Nat.mod_lt _ hpos⟩

/-- Materialize the view `t` in C-contiguous order. -/
def Tensor.value
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (t : Tensor (Value DType) shape)
  : Value DType shape :=
  have : Inhabited DType := ⟨Datatype.zero⟩
  Vector.ofFn fun flat => t.storage.toArray[t.accessor.linearIndex (decodeIndex shape flat)]!

--
-- Primitives
--

/-- One primitive tensor operation, its operands views of buffers held as `S`. -/
inductive Prim (DType : Type) (S : Shape → Type) : Shape → Type where
  | literal {shape : Shape} (value : Value DType shape) : Prim DType S shape
  | elementwise
      {shape : Shape}
      {k : Nat}
      (operator : Op k)
      (inputs : Fin k → Tensor S shape)
    : Prim DType S shape
  | reduce
      {inputShape : Shape}
      (input : Tensor S inputShape)
      (operator : ReduceOp)
      (axis : Fin inputShape.size)
    : Prim DType S (inputShape.eraseAxis axis)

def Prim.mapM
    {DType : Type}
    {S T : Shape → Type}
    {M : Type → Type}
    [Monad M]
    {shape : Shape}
    (f : {raw : Shape} → S raw → M (T raw))
  : Prim DType S shape → M (Prim DType T shape)
  | .literal value => pure (.literal value)
  | .elementwise operator inputs => do
    let mapped ← Vector.ofFnM fun i => do
      let t := inputs i
      pure (t.withStorage (← f t.storage))
    pure (.elementwise operator fun i => mapped[i])
  | .reduce input operator axis => do
    pure (.reduce (input.withStorage (← f input.storage)) operator axis)

def Prim.operands
    {DType : Type}
    {S : Shape → Type}
    {β : Type}
    {shape : Shape}
    (f : {raw : Shape} → S raw → β)
  : Prim DType S shape → List β
  | .literal _ => []
  | .elementwise _ inputs => List.ofFn fun i => f (inputs i).storage
  | .reduce input _ _ => [f input.storage]

end Glean.Tensor

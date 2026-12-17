import Glean.Tensor.Stage

namespace Glean.Tensor

--
-- Literals
--

def literal
    {d : DType}
    {shape : Shape}
    (value : Value d.Host shape)
  : Stage (Tensor d shape) :=
  Stage.prim (.literal value) ⟨#[], rfl⟩

def Scalar.lit {d : DType} (value : d.Host) : Stage (Scalar d) :=
  literal ⟨#[value], rfl⟩

--
-- Views
--

def Rep.view
    {d : DType}
    {raw shape : Shape}
    (axes : AxisMap raw shape)
    (t : Tensor d raw)
  : Stage (Tensor d shape) :=
  Stage.prim (.view axes) ⟨#[t.level], rfl⟩

def Rep.broadcast
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (leading : Shape)
  : Stage (Tensor d (leading ++ shape)) :=
  t.view ((AxisMap.id shape).broadcast leading)

def Rep.insertBroadcast
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (axis : Fin (shape.size + 1))
    (dim : Nat)
  : Stage (Tensor d (shape.insertAxis axis dim)) :=
  t.view ((AxisMap.id shape).insertBroadcast axis dim)

def Rep.permute
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (perm : Perm shape.size)
  : Stage (Tensor d (shape.permute perm)) :=
  t.view ((AxisMap.id shape).permute perm)

def Rep.swapAxes
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (i j : Fin shape.size)
  : Stage (Tensor d (shape.swapAxes i j)) :=
  t.permute (Perm.swap i j)

--
-- Elementwise arithmetic
--

def Rep.unary
    {d : DType}
    [NumericDType d]
    {shape : Shape}
    (op : Op 1)
    (x : Tensor d shape)
  : Stage (Tensor d shape) :=
  Stage.prim (.op (d := d) (shape := shape) op) ⟨#[x.level], rfl⟩

def Rep.binary
    {d : DType}
    [NumericDType d]
    {shape : Shape}
    (op : Op 2)
    (a b : Tensor d shape)
  : Stage (Tensor d shape) :=
  Stage.prim (.op (d := d) (shape := shape) op) ⟨#[a.level, b.level], rfl⟩

def Rep.neg
    {d : DType}
    [NumericDType d]
    {shape : Shape}
    (x : Tensor d shape)
  : Stage (Tensor d shape) :=
  x.unary .neg

def Rep.relu
    {d : DType}
    [NumericDType d]
    {shape : Shape}
    (x : Tensor d shape)
  : Stage (Tensor d shape) :=
  x.unary .relu

instance
    {d : DType}
    [NumericDType d]
    {shape : Shape}
  : HAdd (Tensor d shape) (Tensor d shape) (Stage (Tensor d shape)) :=
  ⟨Rep.binary .add⟩

instance
    {d : DType}
    [NumericDType d]
    {shape : Shape}
  : HSub (Tensor d shape) (Tensor d shape) (Stage (Tensor d shape)) :=
  ⟨Rep.binary .sub⟩

instance
    {d : DType}
    [NumericDType d]
    {shape : Shape}
  : HMul (Tensor d shape) (Tensor d shape) (Stage (Tensor d shape)) :=
  ⟨Rep.binary .mul⟩

instance
    {d : DType}
    [NumericDType d]
    {shape : Shape}
  : HDiv (Tensor d shape) (Tensor d shape) (Stage (Tensor d shape)) :=
  ⟨Rep.binary .div⟩

--
-- Reductions and fills
--

def Rep.reduce
    {d : DType}
    [NumericDType d]
    {shape : Shape}
    (t : Tensor d shape)
    (op : ReduceOp)
    (axis : Fin shape.size)
  : Stage (Tensor d (shape.eraseAxis axis)) :=
  Stage.prim (.reduce (d := d) (shape := shape) op axis) ⟨#[t.level], rfl⟩

/-- `value` at every coordinate of `shape`: one scalar, broadcast without a copy. -/
def fill
    {d : DType}
    (shape : Shape)
    (value : d.Host)
  : Stage (Tensor d shape) := do
  let scalar : Tensor d #[] ← Scalar.lit value
  let bcast ← scalar.broadcast shape
  pure ((Array.append_empty : shape ++ #[] = shape) ▸ bcast)

/-- A scalar times a tensor. -/
instance
    {d : DType}
    [NumericDType d]
    {shape : Shape}
  : HMul d.Host (Tensor d shape) (Stage (Tensor d shape)) :=
  ⟨fun scalar t => do (← fill shape scalar) * t⟩

def Rep.sum
    {d : DType}
    [NumericDType d]
    {shape : Shape}
    (t : Tensor d shape)
  : Stage (Tensor d #[]) :=
  if h : 0 < shape.size then do
    let reduced ← t.reduce .add ⟨0, h⟩
    reduced.sum
  else
    pure (Array.eq_empty_of_size_eq_zero (Nat.eq_zero_of_not_pos h) ▸ t)
termination_by shape.size
decreasing_by simp [Shape.eraseAxis]; omega

end Glean.Tensor

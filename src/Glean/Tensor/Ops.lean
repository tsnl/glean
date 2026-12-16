import Glean.Tensor.Basic

namespace Glean.Tensor

--
-- Operations
--

private def Tensor.prim
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (p : Prim In DType shape)
  : Build In DType (Tensor In DType shape) :=
  Graph.emit (.prim p)

def Tensor.literal
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (value : Value DType shape)
  : Build In DType (Tensor In DType shape) :=
  Tensor.prim (.literal value)

def Tensor.unary
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (op : Op 1)
    (x : Tensor In DType shape)
  : Build In DType (Tensor In DType shape) :=
  Tensor.prim <| .elementwise op fun
    | ⟨0, _⟩ => x

private def Tensor.binary
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (op : Op 2)
    (a b : Tensor In DType shape)
  : Build In DType (Tensor In DType shape) :=
  Tensor.prim <| .elementwise op fun
    | ⟨0, _⟩ => a
    | ⟨1, _⟩ => b

def Tensor.neg
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (x : Tensor In DType shape)
  : Build In DType (Tensor In DType shape) :=
  x.unary .neg

def Tensor.relu
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (x : Tensor In DType shape)
  : Build In DType (Tensor In DType shape) :=
  x.unary .relu

instance
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
  : HAdd (Tensor In DType shape) (Tensor In DType shape) (Build In DType (Tensor In DType shape)) :=
  ⟨Tensor.binary .add⟩

instance
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
  : HSub (Tensor In DType shape) (Tensor In DType shape) (Build In DType (Tensor In DType shape)) :=
  ⟨Tensor.binary .sub⟩

instance
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
  : HMul (Tensor In DType shape) (Tensor In DType shape) (Build In DType (Tensor In DType shape)) :=
  ⟨Tensor.binary .mul⟩

instance
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
  : HDiv (Tensor In DType shape) (Tensor In DType shape) (Build In DType (Tensor In DType shape)) :=
  ⟨Tensor.binary .div⟩

def Tensor.reduce
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (t : Tensor In DType shape)
    (op : ReduceOp)
    (axis : Fin shape.size)
  : Build In DType (Tensor In DType (shape.eraseAxis axis)) :=
  Tensor.prim (.reduce t op axis)

/-- `value` at every coordinate of `shape`: one scalar, broadcast without a copy. -/
def Tensor.fill
    {In : Shape → Type}
    {DType : Type}
    (shape : Shape)
    (value : DType)
  : Build In DType (Tensor In DType shape) := do
  let scalar : Tensor In DType #[] ← Tensor.literal ⟨#[value], rfl⟩
  pure ((Array.append_empty : shape ++ #[] = shape) ▸ scalar.broadcast shape)

/-- A scalar times a tensor. -/
instance
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
  : HMul DType (Tensor In DType shape) (Build In DType (Tensor In DType shape)) :=
  ⟨fun scalar t => do (← Tensor.fill shape scalar) * t⟩

def Tensor.sum
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (t : Tensor In DType shape)
  : Build In DType (Tensor In DType #[]) :=
  if h : 0 < shape.size then do
    let reduced ← t.reduce .add ⟨0, h⟩
    reduced.sum
  else
    pure (Array.eq_empty_of_size_eq_zero (Nat.eq_zero_of_not_pos h) ▸ t)
termination_by shape.size
decreasing_by simp [Shape.eraseAxis]; omega

end Glean.Tensor

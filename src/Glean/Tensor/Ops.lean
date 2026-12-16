import Glean.Tensor.Backend

namespace Glean.Tensor

--
-- Operations
--

def Tensor.prim
    {S : Shape → Type}
    {DType : Type}
    {M : Type → Type}
    [Backend S DType M]
    {shape : Shape}
    (p : Prim DType S shape)
  : Backend.Run S (Tensor S shape) :=
  Tensor.ofStorage <$> Backend.prim p

def Tensor.literal
    {S : Shape → Type}
    {DType : Type}
    {M : Type → Type}
    [Backend S DType M]
    {shape : Shape}
    (value : Value DType shape)
  : Backend.Run S (Tensor S shape) :=
  Tensor.prim (.literal value)

def Tensor.unary
    {S : Shape → Type}
    {DType : Type}
    {M : Type → Type}
    [Backend S DType M]
    {shape : Shape}
    (op : Op 1)
    (x : Tensor S shape)
  : Backend.Run S (Tensor S shape) :=
  Tensor.prim <| .elementwise op fun
    | ⟨0, _⟩ => x

def Tensor.binary
    {S : Shape → Type}
    {DType : Type}
    {M : Type → Type}
    [Backend S DType M]
    {shape : Shape}
    (op : Op 2)
    (a b : Tensor S shape)
  : Backend.Run S (Tensor S shape) :=
  Tensor.prim <| .elementwise op fun
    | ⟨0, _⟩ => a
    | ⟨1, _⟩ => b

def Tensor.neg
    {S : Shape → Type}
    {DType : Type}
    {M : Type → Type}
    [Backend S DType M]
    {shape : Shape}
    (x : Tensor S shape)
  : Backend.Run S (Tensor S shape) :=
  x.unary .neg

def Tensor.relu
    {S : Shape → Type}
    {DType : Type}
    {M : Type → Type}
    [Backend S DType M]
    {shape : Shape}
    (x : Tensor S shape)
  : Backend.Run S (Tensor S shape) :=
  x.unary .relu

instance
    {S : Shape → Type}
    {DType : Type}
    {M : Type → Type}
    [Backend S DType M]
    {shape : Shape}
  : HAdd (Tensor S shape) (Tensor S shape) (Backend.Run S (Tensor S shape)) :=
  ⟨Tensor.binary .add⟩

instance
    {S : Shape → Type}
    {DType : Type}
    {M : Type → Type}
    [Backend S DType M]
    {shape : Shape}
  : HSub (Tensor S shape) (Tensor S shape) (Backend.Run S (Tensor S shape)) :=
  ⟨Tensor.binary .sub⟩

instance
    {S : Shape → Type}
    {DType : Type}
    {M : Type → Type}
    [Backend S DType M]
    {shape : Shape}
  : HMul (Tensor S shape) (Tensor S shape) (Backend.Run S (Tensor S shape)) :=
  ⟨Tensor.binary .mul⟩

instance
    {S : Shape → Type}
    {DType : Type}
    {M : Type → Type}
    [Backend S DType M]
    {shape : Shape}
  : HDiv (Tensor S shape) (Tensor S shape) (Backend.Run S (Tensor S shape)) :=
  ⟨Tensor.binary .div⟩

def Tensor.reduce
    {S : Shape → Type}
    {DType : Type}
    {M : Type → Type}
    [Backend S DType M]
    {shape : Shape}
    (t : Tensor S shape)
    (op : ReduceOp)
    (axis : Fin shape.size)
  : Backend.Run S (Tensor S (shape.eraseAxis axis)) :=
  Tensor.prim (.reduce t op axis)

/-- `value` at every coordinate of `shape`: one scalar, broadcast without a copy. -/
def Tensor.fill
    {S : Shape → Type}
    {DType : Type}
    {M : Type → Type}
    [Backend S DType M]
    (shape : Shape)
    (value : DType)
  : Backend.Run S (Tensor S shape) := do
  let scalar : Tensor S #[] ← Tensor.literal ⟨#[value], rfl⟩
  pure ((Array.append_empty : shape ++ #[] = shape) ▸ scalar.broadcast shape)

/-- A scalar times a tensor. -/
instance
    {S : Shape → Type}
    {DType : Type}
    {M : Type → Type}
    [Backend S DType M]
    {shape : Shape}
  : HMul DType (Tensor S shape) (Backend.Run S (Tensor S shape)) :=
  ⟨fun scalar t => do (← Tensor.fill shape scalar) * t⟩

def Tensor.sum
    {S : Shape → Type}
    {DType : Type}
    {M : Type → Type}
    [Backend S DType M]
    {shape : Shape}
    (t : Tensor S shape)
  : Backend.Run S (Tensor S #[]) :=
  if h : 0 < shape.size then do
    let reduced ← t.reduce .add ⟨0, h⟩
    reduced.sum
  else
    pure (Array.eq_empty_of_size_eq_zero (Nat.eq_zero_of_not_pos h) ▸ t)
termination_by shape.size
decreasing_by simp [Shape.eraseAxis]; omega

end Glean.Tensor

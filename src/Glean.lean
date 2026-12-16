import Std

namespace Glean

abbrev Shape :=
  Array Nat

def Shape.numel (shape : Shape) : Nat :=
  shape.foldl (· * ·) 1

def Shape.eraseAxis (shape : Shape) (axis : Fin shape.size) : Shape :=
  shape.eraseIdx axis.val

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

inductive Node (DType : Type) [Datatype DType] : Shape → Type where
  | literal {shape : Shape} (value : Value DType shape) : Node DType shape
  | elementwise
      {shape : Shape}
      {k : Nat}
      (operator : Op k)
      (inputs : Fin k → Node DType shape)
    : Node DType shape
  | reduce
      {inputShape : Shape}
      (input : Node DType inputShape)
      (operator : ReduceOp)
      (axis : Fin inputShape.size)
    : Node DType (inputShape.eraseAxis axis)

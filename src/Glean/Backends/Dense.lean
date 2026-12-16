import Glean.Tensor.Backend

namespace Glean.Backends

open Glean.Tensor

--
-- Scalar evaluation
--

private def evalOp
    {DType : Type}
    [Datatype DType]
    {k : Nat}
  : Op k → (Fin k → DType) → DType
  | .neg, args => Datatype.neg (args 0)
  | .abs, args =>
    let x := args 0
    if Datatype.lt x Datatype.zero then Datatype.neg x else x
  | .relu, args =>
    let x := args 0
    if Datatype.lt Datatype.zero x then x else Datatype.zero
  | .step, args =>
    if Datatype.lt Datatype.zero (args 0) then Datatype.one else Datatype.zero
  | .sign, args =>
    let x := args 0
    if Datatype.lt Datatype.zero x then Datatype.one
    else if Datatype.lt x Datatype.zero then Datatype.neg Datatype.one
    else Datatype.zero
  | .add, args => Datatype.add (args 0) (args 1)
  | .sub, args => Datatype.sub (args 0) (args 1)
  | .mul, args => Datatype.mul (args 0) (args 1)
  | .div, args => Datatype.div (args 0) (args 1)

private def evalReduceOp
    {DType : Type}
    [Datatype DType]
    (op : ReduceOp)
    (a b : DType)
  : DType :=
  match op with
  | .add => Datatype.add a b
  | .mul => Datatype.mul a b
  | .max => if Datatype.lt a b then b else a
  | .min => if Datatype.lt a b then a else b

private def emptyReduction {DType : Type} [Datatype DType] : ReduceOp → Except String DType
  | .add => .ok Datatype.zero
  | .mul => .ok Datatype.one
  | .max => .error "cannot reduce max over size-0 axis"
  | .min => .error "cannot reduce min over size-0 axis"

--
-- Dense backend
--

private def reduceValue
    {DType : Type}
    [Datatype DType]
    {inputShape : Shape}
    (src : Value DType inputShape)
    (operator : ReduceOp)
    (axis : Fin inputShape.size)
  : Except String (Value DType (inputShape.eraseAxis axis)) :=
  let dim := inputShape[axis]
  let inner := inputShape.tailNumel (axis.val + 1)
  let read (outFlat r : Nat) : DType :=
    have : Inhabited DType := ⟨Datatype.zero⟩
    src.toArray[(outFlat / inner * dim + r) * inner + outFlat % inner]!
  Vector.ofFnM fun outFlat =>
    if dim = 0 then
      emptyReduction operator
    else
      pure <| (List.range' 1 (dim - 1)).foldl
        (fun acc r => evalReduceOp operator acc (read outFlat r)) (read outFlat 0)

/-- Eager evaluation on the CPU: each primitive computes its buffer when it is called. -/
instance {DType : Type} [Datatype DType] : Backend (Value DType) DType (Except String) where
  State := Unit
  prim
    | .literal value => pure value
    | .elementwise operator inputs =>
      let operands := Vector.ofFn fun i => (inputs i).value
      pure <| Vector.ofFn fun flat => evalOp operator fun i => operands[i][flat]
    | .reduce input operator axis => reduceValue input.value operator axis

end Glean.Backends

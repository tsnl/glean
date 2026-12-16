import Glean.Tensor.Backend

namespace Glean.Tensor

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
-- Index decoding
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

--
-- Dense backend
--

/-- Materialize the view `t` in C-contiguous order. -/
def Tensor.value
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (t : Tensor (Value DType) shape)
  : Value DType shape :=
  have : Inhabited DType := ⟨Datatype.zero⟩
  Vector.ofFn fun flat => t.storage.toArray[t.accessor.linearIndex (decodeIndex shape flat)]!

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
instance {DType : Type} [Datatype DType] : Backend (Value DType) DType where
  Run := Except String
  prim
    | .literal value => pure value
    | .elementwise operator inputs =>
      let operands := Vector.ofFn fun i => (inputs i).value
      pure <| Vector.ofFn fun flat => evalOp operator fun i => operands[i][flat]
    | .reduce input operator axis => reduceValue input.value operator axis

--
-- Checks
--

private def dense
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (values : Array DType)
    (h : values.size = shape.numel := by rfl)
  : Tensor (Value DType) shape :=
  .ofStorage ⟨values, h⟩

private def toArray
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (result : Except String (Tensor (Value DType) shape))
  : Option (Array DType) :=
  (·.value.toArray) <$> result.toOption

private def reluBias : Except String (Tensor (Value Int) #[2, 2]) := do
  let x : Tensor (Value Int) #[2, 2] := dense #[1, -3, 2, 0]
  let b : Tensor (Value Int) #[2, 2] := (dense #[-1, 2] : Tensor (Value Int) #[2]).broadcast #[2]
  (← x + b).relu

private def swapped : Except String (Tensor (Value Int) (Shape.swapAxes #[2, 2] 0 1)) := do
  pure ((← reluBias).swapAxes 0 1)

#guard toArray reluBias == some #[0, 0, 1, 2]
#guard toArray swapped == some #[0, 1, 0, 2]
#guard toArray ((dense #[] : Tensor (Value Int) #[0]).reduce .max ⟨0, by simp⟩) == none

end Glean.Tensor

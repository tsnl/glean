import Glean.Tensor.Basic

namespace Glean.Tensor.Eval

open Glean.Tensor.Basic

--
-- Environment and scalar evaluation
--

/-- Runtime input buffers keyed by input `id`. -/
abbrev Env (DType : Type) := Std.HashMap Nat (Array DType)

def evalOp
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

def evalReduceOp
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
-- CPU evaluator
--

mutual
  /-- Evaluate a `Node` to its dense, C-contiguous `Value`. -/
  def evalNode
      {DType : Type}
      [Datatype DType]
      (env : Env DType)
      {shape : Shape}
    : Node DType shape → Except String (Value DType shape)
    | .literal value => .ok value
    | .input id =>
      match env.get? id with
      | none => .error s!"missing input id {id}"
      | some arr =>
        if h : arr.size = shape.numel then
          .ok ⟨arr, h⟩
        else
          .error s!"input id {id}: expected {shape.numel} elements, got {arr.size}"
    | .elementwise operator inputs => do
      let vals ← Vector.ofFnM fun i => eval env (inputs i)
      .ok <| Vector.ofFn fun flat => evalOp operator fun i => vals[i][flat]
    | .reduce (inputShape := inputShape) input operator axis => do
      let src ← eval env input
      let dim := inputShape[axis]
      let inner := inputShape.tailNumel (axis.val + 1)
      let read (outFlat r : Nat) : Except String DType :=
        let srcFlat := (outFlat / inner * dim + r) * inner + outFlat % inner
        if h : srcFlat < src.size then
          .ok src[srcFlat]
        else
          .error s!"reduce source index {srcFlat} out of bounds ({src.size})"
      Vector.ofFnM fun outFlat =>
        if dim = 0 then
          emptyReduction operator
        else do
          let first ← read outFlat 0
          (List.range' 1 (dim - 1)).foldlM
            (fun acc r => evalReduceOp operator acc <$> read outFlat r) first

  /-- Evaluate a `Tensor` by materializing its strided `Accessor` in C-contiguous order. -/
  def eval
      {DType : Type}
      [Datatype DType]
      (env : Env DType)
      {shape : Shape}
    : Tensor DType shape → Except String (Value DType shape)
    | .mk node acc => do
      let raw ← evalNode env node
      Vector.ofFnM fun (flat : Fin shape.numel) =>
        let srcFlat := acc.linearIndex (decodeIndex shape flat)
        if h : srcFlat < raw.size then
          .ok raw[srcFlat]
        else
          .error s!"accessor index {srcFlat} out of bounds ({raw.size})"
end

--
-- Checks
--

private def evalArray
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (env : Env DType)
    (t : Tensor DType shape)
  : Option (Array DType) :=
  (eval env t).toOption.map (·.toArray)

private def checkReluBias : Tensor Int #[2, 2] :=
  let x : Tensor Int #[2, 2] := .input #[2, 2] 0
  let b : Tensor Int #[2] := .input #[2] 1
  let sum : Tensor Int #[2, 2] := .ofNode <| .elementwise .add fun
    | ⟨0, _⟩ => x
    | ⟨1, _⟩ => b.broadcast #[2]
  .ofNode <| .elementwise .relu fun
    | ⟨0, _⟩ => sum

private def checkEnv : Env Int :=
  Std.HashMap.ofList [(0, #[1, -3, 2, 0]), (1, #[-1, 2])]

#guard evalArray checkEnv checkReluBias == some #[0, 0, 1, 2]
#guard evalArray checkEnv (checkReluBias.swapAxes ⟨0, by simp⟩ ⟨1, by simp⟩) ==
  some #[0, 1, 0, 2]
#guard evalArray Std.HashMap.emptyWithCapacity checkReluBias == none

end Glean.Tensor.Eval

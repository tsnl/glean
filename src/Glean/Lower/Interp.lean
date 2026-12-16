import Glean.Lower.Program

namespace Glean.Lower.Interp

open Glean.Tensor Glean.Lower

--
-- Index decoding and view materialization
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

private def decodeIndex
    (shape : Shape)
    (strides : Vector Nat shape.size)
    (flat : Fin shape.numel)
  : Index shape :=
  fun i =>
    have hpos : 0 < shape[i] :=
      dim_pos_of_numel_pos shape (Nat.lt_of_le_of_lt (Nat.zero_le _) flat.isLt) i
    ⟨(flat.val / strides[i]) % shape[i], Nat.mod_lt _ hpos⟩

private def materializeView
    {DType : Type}
    [Datatype DType]
    (shape : Shape)
    (strides : Vector Nat shape.size)
    (acc : Accessor shape)
    (src : Array DType)
  : Value DType shape :=
  have : Inhabited DType := ⟨Datatype.zero⟩
  Vector.ofFn fun flat => src[acc.linearIndex (decodeIndex shape strides flat)]!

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
-- CPU interpreter
--

private abbrev Buffers (DType : Type) :=
  Array ((shape : Shape) × Value DType shape)

private def readRaw
    {DType : Type}
    (buffers : Buffers DType)
    (id : BufferId)
  : Except String (Array DType) :=
  match buffers[id]? with
  | some ⟨_, buf⟩ => .ok buf.toArray
  | none => .error s!"buffer {id} out of range"

private def evalElementwise
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    {k : Nat}
    (buffers : Buffers DType)
    (operator : Op k)
    (inputs : Fin k → View shape)
    (numel : Nat)
    (hNumel : numel = shape.numel)
    (strides : Vector Nat shape.size)
  : Except String (Value DType shape) := do
  have : Inhabited DType := ⟨Datatype.zero⟩
  let srcs ← Vector.ofFnM fun i => readRaw buffers (inputs i).buffer
  let allContiguous := (List.finRange k).all fun i => (inputs i).contiguous
  if allContiguous then
    pure <| (Vector.ofFn (n := numel) fun flat =>
      evalOp operator fun i => srcs[i][flat.val]!).cast hNumel
  else
    pure <| (Vector.ofFn (n := numel) fun flat =>
      let coord := decodeIndex shape strides (flat.cast hNumel)
      evalOp operator fun i =>
        let view := inputs i
        let idx := if view.contiguous then flat.val else view.accessor.linearIndex coord
        srcs[i][idx]!).cast hNumel

private def evalReduce
    {DType : Type}
    [Datatype DType]
    {inputShape : Shape}
    (buffers : Buffers DType)
    (input : View inputShape)
    (operator : ReduceOp)
    (axis : Fin inputShape.size)
    (inputStrides : Vector Nat inputShape.size)
    (axisDim innerStride outNumel : Nat)
    (hNumel : outNumel = (inputShape.eraseAxis axis).numel)
  : Except String (Value DType (inputShape.eraseAxis axis)) := do
  have : Inhabited DType := ⟨Datatype.zero⟩
  let src ← readRaw buffers input.buffer
  let flatSrc :=
    if input.contiguous then src
    else (materializeView inputShape inputStrides input.accessor src).toArray
  let read (outFlat r : Nat) : DType :=
    flatSrc[(outFlat / innerStride * axisDim + r) * innerStride + outFlat % innerStride]!
  let values ← Vector.ofFnM (n := outNumel) fun outFlat =>
    if axisDim = 0 then
      emptyReduction operator
    else
      pure <| Fin.foldl (axisDim - 1)
        (fun acc r => evalReduceOp operator acc (read outFlat.val (r.val + 1)))
        (read outFlat.val 0)
  pure (values.cast hNumel)

private def readOutput
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (buffers : Buffers DType)
    (view : View shape)
  : Except String (Value DType shape) :=
  match buffers[view.buffer]? with
  | some ⟨rawShape, buf⟩ =>
    if h : rawShape = shape then
      if view.contiguous then .ok (h ▸ buf)
      else .ok (materializeView shape (Accessor.contiguous shape).pitch view.accessor buf.toArray)
    else
      .ok (materializeView shape (Accessor.contiguous shape).pitch view.accessor buf.toArray)
  | none => .error s!"output buffer {view.buffer} out of range"

private def evalStepOp
    {DType : Type}
    [Datatype DType]
    {I : (Shape → Type) → Type}
    [Pytree I]
    {shape : Shape}
    (inputs : I (Value DType))
    (buffers : Buffers DType)
  : LowerOp (Pytree.Pos I) DType shape →
    (numel : Nat) →
    numel = shape.numel →
    Vector Nat shape.size →
    Except String (Value DType shape)
  | .input name, _, _, _ =>
    pure (Pytree.get inputs name)
  | .literal value, _, _, _ =>
    pure value
  | .elementwise operator operands, numel, numel_eq, strides =>
    evalElementwise buffers operator operands numel numel_eq strides
  | .reduce input operator axis inputStrides axisDim innerStride, numel, numel_eq, _ =>
    evalReduce buffers input operator axis inputStrides axisDim innerStride numel numel_eq

/-- Execute a lowered `Program` eagerly on the CPU for the given input buffers. -/
def run
    {DType : Type}
    [Datatype DType]
    {I O : (Shape → Type) → Type}
    [Pytree I]
    [Pytree O]
    (program : Program DType I O)
    (inputs : I (Value DType))
  : Except String (O (Value DType)) := do
  let buffers ← program.steps.foldlM (init := #[]) fun buffers step => do
    let value ← evalStepOp inputs buffers step.op step.numel step.numel_eq step.strides
    pure (buffers.push ⟨step.shape, value⟩)
  Pytree.mapM (fun _ view => readOutput buffers view) program.outputs

end Glean.Lower.Interp

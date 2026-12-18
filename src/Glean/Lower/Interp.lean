import Glean.Lower.IR

namespace Glean.Lower.Interp

--
-- Shape arithmetic and index decoding
--

private theorem foldl_mul_zero (l : List Nat) : l.foldl (· * ·) 0 = 0 := by
  induction l with
  | nil => rfl
  | cons _ _ ih => simpa using ih

private theorem foldl_mul_init (l : List Nat) (a : Nat) :
    l.foldl (· * ·) a = a * l.foldl (· * ·) 1 := by
  induction l generalizing a with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, Nat.one_mul]
    rw [ih (a * x), ih x, Nat.mul_assoc]

theorem numel_eraseAxis_mul (shape : Shape) (axis : Fin shape.size) :
    (shape.eraseAxis axis).numel * shape[axis] = shape.numel := by
  have hmem : shape.toList =
      shape.toList.take axis.val ++ shape[axis] :: shape.toList.drop (axis.val + 1) := by
    have hlt : axis.val < shape.toList.length := by simp
    have h1 := (List.take_append_drop axis.val shape.toList).symm
    have h2 : shape.toList.drop axis.val =
        shape.toList[axis.val]'hlt :: shape.toList.drop (axis.val + 1) :=
      List.drop_eq_getElem_cons hlt
    simpa [h2] using h1
  have herase : (shape.eraseAxis axis).toList =
      shape.toList.take axis.val ++ shape.toList.drop (axis.val + 1) := by
    simp [Shape.eraseAxis, Array.toList_eraseIdx, List.eraseIdx_eq_take_drop_succ]
  have hfold : ∀ (a b : List Nat) (x : Nat),
      (a ++ b).foldl (· * ·) 1 * x = (a ++ x :: b).foldl (· * ·) 1 := by
    intro a b x
    simp only [List.foldl_append, List.foldl_cons]
    rw [foldl_mul_init b _, foldl_mul_init b (_ * _), Nat.mul_right_comm]
  calc
    (shape.eraseAxis axis).numel * shape[axis]
        = ((shape.eraseAxis axis).toList).foldl (· * ·) 1 * shape[axis] := by
          simp [Shape.numel, ← Array.foldl_toList]
    _ = (shape.toList.take axis.val ++ shape.toList.drop (axis.val + 1)).foldl (· * ·) 1 *
          shape[axis] := by rw [herase]
    _ = (shape.toList.take axis.val ++ shape[axis] :: shape.toList.drop (axis.val + 1)).foldl
          (· * ·) 1 := hfold _ _ _
    _ = shape.toList.foldl (· * ·) 1 := by rw [← hmem]
    _ = shape.numel := by simp [Shape.numel, ← Array.foldl_toList]

theorem dim_pos_of_numel_pos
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

def decodeIndex
    (shape : Shape)
    (hPos : 0 < shape.numel)
    (strides : Vector Nat shape.size)
    (flat : Nat)
  : Index shape :=
  fun i =>
    have hdim : 0 < shape[i] := dim_pos_of_numel_pos shape hPos i
    ⟨(flat / strides[i]) % shape[i], Nat.mod_lt _ hdim⟩

def materializeView
    {DType : Type}
    [Datatype DType]
    (shape : Shape)
    (strides : Vector Nat shape.size)
    (acc : Accessor shape)
    (src : Array DType)
  : Value DType shape :=
  have : Inhabited DType := ⟨Datatype.zero⟩
  Vector.ofFn fun flat =>
    have hPos : 0 < shape.numel := Nat.lt_of_le_of_lt (Nat.zero_le _) flat.isLt
    src[acc.linearIndex (decodeIndex shape hPos strides flat.val)]!

--
-- Scalar evaluation
--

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
  | .lt, args => if Datatype.lt (args 0) (args 1) then Datatype.one else Datatype.zero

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

def emptyReduction {DType : Type} [Datatype DType] : ReduceOp → Except String DType
  | .add => .ok Datatype.zero
  | .mul => .ok Datatype.one
  | .max => .error "cannot reduce max over size-0 axis"
  | .min => .error "cannot reduce min over size-0 axis"

--
-- CPU interpreter
--

abbrev Buffers (DType : Type) :=
  Array ((shape : Shape) × Value DType shape)

def checkBuffers
    {DType : Type}
    (buffers : Buffers DType)
    (ids : Array BufferId)
  : Except String Unit :=
  ids.foldlM (init := ()) fun () id =>
    if id >= buffers.size then throw s!"buffer {id} out of range" else pure ()

def evalScalarOp
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (rawBufs : Array (Array DType))
    (flat : Nat)
    (coord? : Option (Index shape))
    (reducedVal : DType)
    (locals : Array DType)
  : ScalarOp DType shape → DType
  | .load view =>
    have : Inhabited DType := ⟨Datatype.zero⟩
    let src := rawBufs[view.buffer]!
    let idx := match coord? with
      | some coord => if view.contiguous then flat else view.accessor.linearIndex coord
      | none => flat
    src[idx]!
  | .const value => value
  | .reduced => reducedVal
  | .op operator args =>
    have : Inhabited DType := ⟨Datatype.zero⟩
    evalOp operator fun i => locals[args i]!

def evalExprLocals
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (rawBufs : Array (Array DType))
    (expr : Expr DType shape)
    (flat : Nat)
    (coord? : Option (Index shape))
    (reducedVal : DType)
  : Array DType :=
  expr.foldl (init := #[]) fun locals inst =>
    locals.push (evalScalarOp rawBufs flat coord? reducedVal locals inst)

def evalExpr
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (rawBufs : Array (Array DType))
    (expr : Expr DType shape)
    (flat : Nat)
    (coord? : Option (Index shape))
    (reducedVal : DType)
  : DType :=
  have : Inhabited DType := ⟨Datatype.zero⟩
  (evalExprLocals rawBufs expr flat coord? reducedVal).back!

def evalElementwise
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (buffers : Buffers DType)
    (expr : Expr DType shape)
    (numel : Nat)
    (hNumel : numel = shape.numel)
    (strides : Vector Nat shape.size)
  : Except String (Value DType shape) := do
  checkBuffers buffers expr.loadBuffers
  if hZero : numel = 0 then
    pure ((Vector.ofFn (n := 0) fun i => nomatch i).cast (hZero ▸ hNumel))
  else
    have hPos : 0 < shape.numel := by omega
    let rawBufs := buffers.map (·.2.toArray)
    let allContig := expr.allContiguous
    pure <| (Vector.ofFn (n := numel) fun flat =>
      let coord? := if allContig then none else some (decodeIndex shape hPos strides flat.val)
      evalExpr rawBufs expr flat.val coord? Datatype.zero).cast hNumel

def evalReduce
    {DType : Type}
    [Datatype DType]
    {inputShape : Shape}
    (buffers : Buffers DType)
    (body : Expr DType inputShape)
    (operator : ReduceOp)
    (axis : Fin inputShape.size)
    (inputStrides : Vector Nat inputShape.size)
    (axisDim innerStride outNumel : Nat)
    (hNumel : outNumel = (inputShape.eraseAxis axis).numel)
    (outStrides : Vector Nat (inputShape.eraseAxis axis).size)
    (epilogue : Expr DType (inputShape.eraseAxis axis))
  : Except String (Value DType (inputShape.eraseAxis axis)) := do
  checkBuffers buffers body.loadBuffers
  checkBuffers buffers epilogue.loadBuffers
  if hZero : outNumel = 0 then
    pure ((Vector.ofFn (n := 0) fun i => nomatch i).cast (hZero ▸ hNumel))
  else
    let outShape := inputShape.eraseAxis axis
    have hOutPos : 0 < outShape.numel := by simp only [outShape]; omega
    let rawBufs := buffers.map (·.2.toArray)
    let bodyContig := body.allContiguous
    let epiContig := epilogue.allContiguous
    let evalAt (outFlat : Nat) (acc : DType) : DType :=
      let coord? :=
        if epiContig then none else some (decodeIndex outShape hOutPos outStrides outFlat)
      evalExpr rawBufs epilogue outFlat coord? acc
    if hAxisZero : axisDim = 0 then
      let acc ← emptyReduction operator
      pure <| (Vector.ofFn (n := outNumel) fun outFlat => evalAt outFlat.val acc).cast hNumel
    else if hInPos : 0 < inputShape.numel then
      let evalBody (outFlat r : Nat) : DType :=
        let inFlat := (outFlat / innerStride * axisDim + r) * innerStride + outFlat % innerStride
        let coord? :=
          if bodyContig then none else some (decodeIndex inputShape hInPos inputStrides inFlat)
        evalExpr rawBufs body inFlat coord? Datatype.zero
      pure <| (Vector.ofFn (n := outNumel) fun outFlat =>
        let acc := Fin.foldl (axisDim - 1)
          (fun acc r => evalReduceOp operator acc (evalBody outFlat.val (r.val + 1)))
          (evalBody outFlat.val 0)
        evalAt outFlat.val acc).cast hNumel
    else
      throw "internal: non-empty reduction over empty input shape"

def readOutput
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

/-- The value `op` computes, if it computes one: a jump assigns a block's parameter. -/
def evalStepOp
    {DType : Type}
    [Datatype DType]
    {I : (Shape → Type) → Type}
    [PyTree I]
    {shape : Shape}
    (inputs : I (Value DType))
    (buffers : Buffers DType)
  : LowerOp (PyTree.Pos I) DType shape →
    (numel : Nat) →
    numel = shape.numel →
    Vector Nat shape.size →
    Except String (Option (Value DType shape))
  | .input name, _, _, _ =>
    pure (some (PyTree.get inputs name))
  | .literal value, _, _, _ =>
    pure (some value)
  | .param, _, _, _ =>
    pure none
  | .elementwise expr, numel, numel_eq, strides =>
    some <$> evalElementwise buffers expr numel numel_eq strides
  | .reduce body operator axis inputStrides axisDim innerStride epilogue,
      numel, numel_eq, strides =>
    some <$> evalReduce buffers body operator axis inputStrides axisDim innerStride
      numel numel_eq strides epilogue

--
-- Blocks
--

/-- What the buffer of a step holds before the step runs. -/
private def unset {DType : Type} : (shape : Shape) × Value DType shape :=
  ⟨#[0], ⟨#[], rfl⟩⟩

/-- Run the steps of one block, whose parameters the jump that led to it assigned. -/
private def evalSteps
    {DType : Type}
    [Datatype DType]
    {I : (Shape → Type) → Type}
    [PyTree I]
    (inputs : I (Value DType))
    (steps : Array (Step (PyTree.Pos I) DType × BufferId))
    (buffers : Buffers DType)
  : Except String (Buffers DType) :=
  steps.foldlM (init := buffers) fun buffers (step, id) => do
    match ← evalStepOp inputs buffers step.op step.numel step.numel_eq step.strides with
    | some value => pure (buffers.set! id ⟨step.shape, value⟩)
    | none => pure buffers

/--
The block that `exit` leads to from `block`, if any, and the buffers once a jump has assigned
that block's parameters.
-/
private def takeExit
    {DType : Type}
    [Datatype DType]
    (blocks : Array Block)
    (buffers : Buffers DType)
    (block : Nat)
  : Exit → Except String (Option Nat × Buffers DType)
  | .jump target args =>
    let start := blockStart blocks target
    let assigned := args.zipIdx.foldl (init := buffers) fun assigned (arg, param) =>
      assigned.set! (start + param) (buffers.getD arg unset)
    pure (some target, assigned)
  | .jumpIfZero cond target =>
    match (buffers.getD cond unset).2.toArray[0]? with
    | some flag => pure (some (if Datatype.nonzero flag then block + 1 else target), buffers)
    | none => throw s!"buffer {cond} holds no loop condition"
  | .done => pure (none, buffers)

/--
Run `program` from the start of `block` until a block is done. A loop that never stops makes this
undefined, hence the least fixpoint.
-/
private def runFrom
    {DType : Type}
    [Datatype DType]
    {I O : (Shape → Type) → Type}
    [PyTree I]
    (program : Program DType I O)
    (inputs : I (Value DType))
    (block : Nat)
    (buffers : Buffers DType)
  : Except String (Buffers DType) :=
  match evalSteps inputs (program.blockSteps block) buffers with
  | .error message => .error message
  | .ok buffers =>
    let exit := (program.blocks[block]?.map (·.exit)).getD .done
    match takeExit program.blocks buffers block exit with
    | .error message => .error message
    | .ok (none, buffers) => .ok buffers
    | .ok (some next, buffers) => runFrom program inputs next buffers
partial_fixpoint

/-- Execute a lowered `Program` eagerly on the CPU for the given input buffers. -/
def run
    {DType : Type}
    [Datatype DType]
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program DType I O)
    (inputs : I (Value DType))
  : Except String (O (Value DType)) := do
  let buffers ← runFrom program inputs 0 (Array.replicate program.steps.size unset)
  PyTree.mapM (fun _ view => readOutput buffers view) program.outputs

end Glean.Lower.Interp

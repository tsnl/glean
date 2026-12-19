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
    {α : Type}
    [Datatype α]
    (shape : Shape)
    (strides : Vector Nat shape.size)
    (acc : Accessor shape)
    (src : Array α)
  : Value α shape :=
  have : Inhabited α := ⟨Datatype.zero⟩
  Vector.ofFn fun flat =>
    have hPos : 0 < shape.numel := Nat.lt_of_le_of_lt (Nat.zero_le _) flat.isLt
    src[acc.linearIndex (decodeIndex shape hPos strides flat.val)]!

--
-- Scalar evaluation
--

private def evalTypedOp
    {α : Type}
    [Datatype α]
    {k : Nat}
  : Op k → (Fin k → α) → α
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

/-- One element of some dtype, which a kernel's instruction computes. -/
abbrev Scalar := (d : DType) × d.Host

/-- `x` as a value of dtype `d`, which a well-typed kernel only asks of a value of that dtype. -/
private def Scalar.as (d : DType) (x : Scalar) : d.Host :=
  if h : x.1 = d then h ▸ x.2 else Datatype.zero

private def evalOp {k : Nat} (operator : Op k) (args : Fin k → Scalar) : Scalar :=
  let d := if h : 0 < k then (args ⟨0, h⟩).1 else .f32
  ⟨d, evalTypedOp operator fun i => (args i).as d⟩

private def evalReduceOp
    {α : Type}
    [Datatype α]
    (op : ReduceOp)
    (a b : α)
  : α :=
  match op with
  | .add => Datatype.add a b
  | .mul => Datatype.mul a b
  | .max => if Datatype.lt a b then b else a
  | .min => if Datatype.lt a b then a else b

private def emptyReduction {α : Type} [Datatype α] : ReduceOp → Except String α
  | .add => .ok Datatype.zero
  | .mul => .ok Datatype.one
  | .max => .error "cannot reduce max over size-0 axis"
  | .min => .error "cannot reduce min over size-0 axis"

--
-- CPU interpreter
--

/-- What each step's buffer holds, with its dtype and shape. -/
abbrev Buffers :=
  Array ((ty : Ty) × Data ty.dtype ty.shape)

private def checkBuffers
    (buffers : Buffers)
    (ids : Array BufferId)
  : Except String Unit :=
  ids.foldlM (init := ()) fun () id =>
    if id >= buffers.size then throw s!"buffer {id} out of range" else pure ()

private def load (buffers : Buffers) (buffer index : Nat) : Scalar :=
  match buffers[buffer]? with
  | some ⟨ty, values⟩ => ⟨ty.dtype, values.toArray.getD index Datatype.zero⟩
  | none => ⟨.f32, 0⟩

private def evalScalarOp
    {shape : Shape}
    (buffers : Buffers)
    (flat : Nat)
    (coord? : Option (Index shape))
    (reducedVal : Scalar)
    (locals : Array Scalar)
  : ScalarOp shape → Scalar
  | .load _ view =>
    let idx := match coord? with
      | some coord => if view.contiguous then flat else view.accessor.linearIndex coord
      | none => flat
    load buffers view.buffer idx
  | .const value => ⟨_, value⟩
  | .reduced _ => reducedVal
  | .op operator args => evalOp operator fun i => locals.getD (args i) ⟨.f32, 0⟩
  | .cast dtype arg =>
    let x := locals.getD arg ⟨.f32, 0⟩
    ⟨dtype, DType.cast x.1 dtype x.2⟩

private def evalExpr
    {shape : Shape}
    (buffers : Buffers)
    (expr : Expr shape)
    (flat : Nat)
    (coord? : Option (Index shape))
    (reducedVal : Scalar)
  : Scalar :=
  let locals := expr.foldl (init := #[]) fun locals inst =>
    locals.push (evalScalarOp buffers flat coord? reducedVal locals inst)
  locals.back?.getD ⟨.f32, 0⟩

private def evalElementwise
    {d : DType}
    {shape : Shape}
    (buffers : Buffers)
    (expr : Expr shape)
    (numel : Nat)
    (hNumel : numel = shape.numel)
    (strides : Vector Nat shape.size)
  : Except String (Data d shape) := do
  checkBuffers buffers expr.loadBuffers
  if hZero : numel = 0 then
    pure ((Vector.ofFn (n := 0) fun i => nomatch i).cast (hZero ▸ hNumel))
  else
    have hPos : 0 < shape.numel := by omega
    let allContig := expr.allContiguous
    pure <| (Vector.ofFn (n := numel) fun flat =>
      let coord? := if allContig then none else some (decodeIndex shape hPos strides flat.val)
      (evalExpr buffers expr flat.val coord? ⟨d, Datatype.zero⟩).as d).cast hNumel

private def evalReduce
    {d : DType}
    {inputShape : Shape}
    (buffers : Buffers)
    (body : Expr inputShape)
    (operator : ReduceOp)
    (axis : Fin inputShape.size)
    (inputStrides : Vector Nat inputShape.size)
    (axisDim innerStride outNumel : Nat)
    (hNumel : outNumel = (inputShape.eraseAxis axis).numel)
    (outStrides : Vector Nat (inputShape.eraseAxis axis).size)
    (epilogue : Expr (inputShape.eraseAxis axis))
  : Except String (Data d (inputShape.eraseAxis axis)) := do
  checkBuffers buffers body.loadBuffers
  checkBuffers buffers epilogue.loadBuffers
  if hZero : outNumel = 0 then
    pure ((Vector.ofFn (n := 0) fun i => nomatch i).cast (hZero ▸ hNumel))
  else
    let outShape := inputShape.eraseAxis axis
    have hOutPos : 0 < outShape.numel := by simp only [outShape]; omega
    -- The accumulator has the dtype of the body, which the epilogue may cast from.
    let accType := body.dtypes.back?.getD d
    let bodyContig := body.allContiguous
    let epiContig := epilogue.allContiguous
    let evalAt (outFlat : Nat) (acc : accType.Host) : d.Host :=
      let coord? :=
        if epiContig then none else some (decodeIndex outShape hOutPos outStrides outFlat)
      (evalExpr buffers epilogue outFlat coord? ⟨accType, acc⟩).as d
    if hAxisZero : axisDim = 0 then
      let acc ← emptyReduction operator
      pure <| (Vector.ofFn (n := outNumel) fun outFlat => evalAt outFlat.val acc).cast hNumel
    else if hInPos : 0 < inputShape.numel then
      let evalBody (outFlat r : Nat) : accType.Host :=
        let inFlat := (outFlat / innerStride * axisDim + r) * innerStride + outFlat % innerStride
        let coord? :=
          if bodyContig then none else some (decodeIndex inputShape hInPos inputStrides inFlat)
        (evalExpr buffers body inFlat coord? ⟨accType, Datatype.zero⟩).as accType
      pure <| (Vector.ofFn (n := outNumel) fun outFlat =>
        let acc := Fin.foldl (axisDim - 1)
          (fun acc r => evalReduceOp operator acc (evalBody outFlat.val (r.val + 1)))
          (evalBody outFlat.val 0)
        evalAt outFlat.val acc).cast hNumel
    else
      throw "internal: non-empty reduction over empty input shape"

private def readOutput
    {d : DType}
    {shape : Shape}
    (buffers : Buffers)
    (view : View shape)
  : Except String (Data d shape) :=
  match buffers[view.buffer]? with
  | some ⟨ty, buf⟩ =>
    if hd : ty.dtype = d then
      let buf : Data d ty.shape := hd ▸ buf
      if h : ty.shape = shape then
        if view.contiguous then .ok (h ▸ buf)
        else .ok (materializeView shape (Accessor.contiguous shape).pitch view.accessor buf.toArray)
      else
        .ok (materializeView shape (Accessor.contiguous shape).pitch view.accessor buf.toArray)
    else
      .error s!"output buffer {view.buffer} has dtype {repr ty.dtype}, not {repr d}"
  | none => .error s!"output buffer {view.buffer} out of range"

/-- The value `op` computes, if it computes one: a jump assigns a block's parameter. -/
private def evalStepOp
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    {d : DType}
    {shape : Shape}
    (inputs : I Data)
    (buffers : Buffers)
  : LowerOp (PyTree.Pos I) d shape →
    (numel : Nat) →
    numel = shape.numel →
    Vector Nat shape.size →
    Except String (Option (Data d shape))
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
private def unset : (ty : Ty) × Data ty.dtype ty.shape :=
  ⟨.tensor .f32 #[0], ⟨#[], rfl⟩⟩

/-- Run the steps of one block, whose parameters the jump that led to it assigned. -/
private def evalSteps
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (inputs : I Data)
    (steps : Array (Step (PyTree.Pos I) × BufferId))
    (buffers : Buffers)
  : Except String Buffers :=
  steps.foldlM (init := buffers) fun buffers (step, id) => do
    match ← evalStepOp inputs buffers step.op step.numel step.numel_eq step.strides with
    | some value => pure (buffers.set! id ⟨.tensor step.dtype step.shape, value⟩)
    | none => pure buffers

/--
The block that `exit` leads to from `block`, if any, and the buffers once a jump has assigned
that block's parameters.
-/
private def takeExit
    (blocks : Array Block)
    (buffers : Buffers)
    (block : Nat)
  : Exit → Except String (Option Nat × Buffers)
  | .jump target args =>
    let start := blockStart blocks target
    let assigned := args.zipIdx.foldl (init := buffers) fun assigned (arg, param) =>
      assigned.set! (start + param) (buffers.getD arg unset)
    pure (some (target), assigned)
  | .jumpIfZero cond target =>
    match buffers.getD cond unset with
    | ⟨⟨.i32, _⟩, values⟩ | ⟨⟨.u32, _⟩, values⟩ =>
      match values.toArray[0]? with
      | some flag => pure (some (if flag != 0 then block + 1 else target), buffers)
      | none => throw s!"buffer {cond} holds no condition"
    | _ => throw s!"buffer {cond} holds no integer condition"
  | .done => pure (none, buffers)

/--
Run `program` from the start of `block` until a block is done. A loop that never stops makes this
undefined, hence the least fixpoint.
-/
private def runFrom
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    (program : Program I O)
    (inputs : I Data)
    (block : Nat)
    (buffers : Buffers)
  : Except String Buffers :=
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
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
    (inputs : I Data)
  : Except String (O Data) := do
  let buffers ← runFrom program inputs 0 (Array.replicate program.steps.size unset)
  PyTree.mapM (fun _ _ view => readOutput buffers view) program.outputs

end Glean.Lower.Interp

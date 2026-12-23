import Glean.Lower.IR

namespace Glean.Lower.Interp

--
-- Shape arithmetic and index decoding
--

private theorem foldl_mul_zero (l : List Nat) : l.foldl (· * ·) 0 = 0 := by
  induction l with
  | nil => rfl
  | cons _ _ ih => simpa using ih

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

--
-- Scalar evaluation
--

/-- `f` of a value as an `f32`, as the nearest value of its own type. -/
private def viaFloat32 {α : Type} [Datatype α] (f : Float32 → Float32) (a : α) : α :=
  Datatype.ofFloat (f (Datatype.toFloat a).toFloat32).toFloat

private def evalTypedOp
    {α : Type}
    [Datatype α]
    {k : Nat}
  : Op k → (Fin k → α) → α
  | .neg, args => Datatype.neg (args 0)
  | .exp, args => viaFloat32 Float32.exp (args 0)
  | .sqrt, args => viaFloat32 Float32.sqrt (args 0)
  | .add, args => Datatype.add (args 0) (args 1)
  | .sub, args => Datatype.sub (args 0) (args 1)
  | .mul, args => Datatype.mul (args 0) (args 1)
  | .div, args => Datatype.div (args 0) (args 1)

/-- One element of some dtype, which a kernel's instruction computes. -/
abbrev Scalar := (d : DType) × d.Host

/-- `x` as a value of dtype `d`, which a well-typed kernel only asks of a value of that dtype. -/
private def Scalar.as (d : DType) (x : Scalar) : d.Host :=
  if h : x.1 = d then h ▸ x.2 else Datatype.zero

private def evalOp {k : Nat} (operator : Op k) (args : Fin k → Scalar) : Scalar :=
  let d := if h : 0 < k then (args ⟨0, h⟩).1 else .f32
  ⟨d, evalTypedOp operator fun i => (args i).as d⟩

private def convert (how : Conversion) (dtype : DType) (x : Scalar) : Scalar :=
  match how with
  | .value => ⟨dtype, Datatype.ofFloat (Datatype.toFloat x.2)⟩
  | .bits => ⟨dtype, Datatype.ofBits (Datatype.toBits x.2)⟩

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

--
-- CPU interpreter
--

/-- What each step's buffer holds, with its dtype and shape. -/
abbrev Buffers :=
  Array ((ty : Ty) × HostData ty.dtype ty.shape)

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

/-- Whether `view` is 0 at `coord` for reading outside its buffer there. -/
private def outside {shape : Shape} (view : BufferView shape) (coord : Index shape) : Bool :=
  match view.reach with
  | .everywhere => false
  | .below bounds => (List.finRange shape.size).any fun i => bounds[i] ≤ (coord i).val
  | .nowhere => true

/--
The flat index of the element of `source` that a view through `axes` reads at `coord`, if it
reads one there.
-/
private def scatterIndex
    {shape inner : Shape}
    (source : BufferView inner)
    (axes : View shape inner)
    (coord : Index shape)
  : Option Nat := do
  -- The coordinate of the source that axis `j` of the space says, where a step lands on it.
  let along (j : Fin shape.size) : Option Nat :=
    let read := axes.axes[j]
    let here := (coord j).val
    if here < read.offset || (here - read.offset) % read.step != 0 then none
    else some ((here - read.offset) / read.step)
  let reads := (List.finRange shape.size).all fun j =>
    match (axes.axes[j]).along with
    | none => (coord j).val == (axes.axes[j]).offset
    | some axis =>
      match along j, (scatterSupplier axes axis).bind along with
      | some here, some first => here == first && here < source.bound axis
      | _, _ => false
  if !reads then none
  (List.finRange inner.size).foldlM (init := source.offset) fun index axis => do
    pure (index + (← (← scatterSupplier axes axis) |> along) * source.pitch[axis])

private def evalScalarOp
    {shape : Shape}
    (buffers : Buffers)
    (flat : Nat)
    (coord? : Option (Index shape))
    (reducedVal : Scalar)
    (locals : Array Scalar)
  : ScalarOp shape → Scalar
  | .load dtype view =>
    match coord? with
    | some coord =>
      if view.contiguous then load buffers view.buffer flat
      else if outside view coord then ⟨dtype, Datatype.zero⟩
      else load buffers view.buffer (view.linearIndex coord)
    | none => load buffers view.buffer flat
  | .scatter dtype source axes =>
    match coord?.bind (scatterIndex source axes) with
    | some index => load buffers source.buffer index
    | none => ⟨dtype, Datatype.zero⟩
  | .gather dtype buffer numel index =>
    let index := (locals.getD index ⟨.i32, 0⟩).as .i32
    if 0 ≤ index && index.toNatClampNeg < numel then load buffers buffer index.toNatClampNeg
    else ⟨dtype, Datatype.zero⟩
  | .const value => ⟨_, value⟩
  | .coord axis =>
    match coord? with
    | some coord => ⟨.i32, (coord axis).val.toInt32⟩
    | none => ⟨.i32, 0⟩
  | .convert how dtype value => convert how dtype (locals.getD value ⟨.f32, 0⟩)
  | .reduced _ => reducedVal
  | .op operator args => evalOp operator fun i => locals.getD args[i] ⟨.f32, 0⟩
  | .lt a b =>
    let (a, b) := (locals.getD a ⟨.f32, 0⟩, locals.getD b ⟨.f32, 0⟩)
    ⟨.i32, if Datatype.lt a.2 (b.as a.1) then 1 else 0⟩
  | .select mask ifNonzero ifZero =>
    if (locals.getD mask ⟨.i32, 0⟩).as .i32 != 0 then locals.getD ifNonzero ⟨.f32, 0⟩
    else locals.getD ifZero ⟨.f32, 0⟩

/-- The locals of `expr` at element `flat`, whose index is `coord?` where a load needs it. -/
private def evalLocals
    {shape : Shape}
    (buffers : Buffers)
    (expr : Expr shape)
    (flat : Nat)
    (coord? : Option (Index shape))
    (reducedVal : Scalar)
  : Array Scalar :=
  expr.foldl (init := #[]) fun locals inst =>
    locals.push (evalScalarOp buffers flat coord? reducedVal locals inst)

/-- The locals of `expr` at each element of `shape`. -/
private def evalElementwise
    {shape : Shape}
    (buffers : Buffers)
    (expr : Expr shape)
    (reducedAt : Nat → Scalar)
  : Except String (Array (Array Scalar)) := do
  checkBuffers buffers expr.loadBuffers
  if hPos : 0 < shape.numel then
    let strides := strides shape
    let allContig := expr.allContiguous
    pure <| Array.ofFn (n := shape.numel) fun flat =>
      let coord? := if allContig then none else some (decodeIndex shape hPos strides flat.val)
      evalLocals buffers expr flat.val coord? (reducedAt flat.val)
  else
    pure #[]

/-- The locals of `epilogue` at each element of `inputShape` without `axis`. -/
private def evalReduce
    {inputShape : Shape}
    (buffers : Buffers)
    (body : Expr inputShape)
    (folded : LocalId)
    (operator : ReduceOp)
    (axis : Fin inputShape.size)
    (epilogue : Expr (inputShape.eraseAxis axis))
  : Except String (Array (Array Scalar)) := do
  checkBuffers buffers body.loadBuffers
  -- The accumulator has the dtype of the body, which the epilogue may compare into a mask.
  let accType := body.dtypes.getD folded .f32
  let axisDim := inputShape[axis]
  if hInPos : 0 < inputShape.numel then
    let inputStrides := strides inputShape
    let innerStride := inputStrides[axis]
    let bodyContig := body.allContiguous
    let evalBody (outFlat r : Nat) : accType.Host :=
      let inFlat := (outFlat / innerStride * axisDim + r) * innerStride + outFlat % innerStride
      let coord? :=
        if bodyContig then none else some (decodeIndex inputShape hInPos inputStrides inFlat)
      let locals := evalLocals buffers body inFlat coord? ⟨accType, Datatype.zero⟩
      (locals.getD folded ⟨.f32, 0⟩).as accType
    evalElementwise buffers epilogue fun outFlat =>
      ⟨accType, Fin.foldl (axisDim - 1)
        (fun acc r => evalReduceOp operator acc (evalBody outFlat (r.val + 1)))
        (evalBody outFlat 0)⟩
  else
    pure #[]

/-- `buffers` once each of `writes` holds its local of `rows`, the locals at each element. -/
private def store
    (types : Array Ty)
    (buffers : Buffers)
    (rows : Array (Array Scalar))
    (writes : Array Write)
  : Buffers :=
  writes.foldl (init := buffers) fun buffers write =>
    let ty := types.getD write.buffer (.tensor .f32 #[])
    let values : HostData ty.dtype ty.shape := Vector.ofFn fun i =>
      ((rows.getD i.val #[]).getD write.value ⟨.f32, 0⟩).as ty.dtype
    buffers.set! write.buffer ⟨ty, values⟩

/--
`buffers` once the buffer a scatter makes holds 0 and then, added to it in row-major order, the
local `value` of each of `rows` at the element its local `index` names.
-/
private def storeScatter
    (types : Array Ty)
    (buffers : Buffers)
    (rows : Array (Array Scalar))
    (value index : LocalId)
    (buffer : BufferId)
  : Buffers :=
  let ty := types.getD buffer (.tensor .f32 #[])
  let summed := rows.foldl (init := Array.replicate ty.shape.numel (Datatype.zero : ty.dtype.Host))
    fun summed locals =>
      let at_ := (locals.getD index ⟨.i32, 0⟩).as .i32
      let added := (locals.getD value ⟨.f32, 0⟩).as ty.dtype
      if 0 ≤ at_ then summed.modify at_.toNatClampNeg (Datatype.add · added) else summed
  buffers.set! buffer ⟨ty, Vector.ofFn fun i => summed.getD i.val Datatype.zero⟩

/-- What `view` reads of the values `src` of its buffer. -/
private def materializeView
    {α : Type}
    [Datatype α]
    {shape : Shape}
    (view : BufferView shape)
    (src : Array α)
  : Value α shape :=
  let strides := strides shape
  Vector.ofFn fun flat =>
    have hPos : 0 < shape.numel := Nat.lt_of_le_of_lt (Nat.zero_le _) flat.isLt
    let coord := decodeIndex shape hPos strides flat.val
    if outside view coord then Datatype.zero
    else src.getD (view.linearIndex coord) Datatype.zero

private def readOutput
    {d : DType}
    {shape : Shape}
    (buffers : Buffers)
    (view : BufferView shape)
  : Except String (HostData d shape) :=
  match buffers[view.buffer]? with
  | some ⟨ty, buf⟩ =>
    if hd : ty.dtype = d then
      let buf : HostData d ty.shape := hd ▸ buf
      if h : ty.shape = shape then
        if view.contiguous then .ok (h ▸ buf) else .ok (materializeView view buf.toArray)
      else
        .ok (materializeView view buf.toArray)
    else
      .error s!"output buffer {view.buffer} has dtype {repr ty.dtype}, not {repr d}"
  | none => .error s!"output buffer {view.buffer} out of range"

/-- `buffers` once `step` has made its buffers. -/
private def evalStep
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (inputs : I HostData)
    (types : Array Ty)
    (buffers : Buffers)
  : Step (PyTree.Pos I) → Except String Buffers
  | .input (d := d) (shape := shape) name buffer =>
    pure (buffers.set! buffer ⟨.tensor d shape, PyTree.get inputs name⟩)
  | .literal (d := d) (shape := shape) value buffer =>
    pure (buffers.set! buffer ⟨.tensor d shape, value⟩)
  | .elementwise expr writes => do
    pure (store types buffers (← evalElementwise buffers expr fun _ => ⟨.f32, 0⟩) writes)
  | .reduce body folded operator axis epilogue writes => do
    pure (store types buffers (← evalReduce buffers body folded operator axis epilogue) writes)
  | .scatter expr value index buffer _ => do
    let rows ← evalElementwise buffers expr fun _ => ⟨.f32, 0⟩
    pure (storeScatter types buffers rows value index buffer)

--
-- Blocks
--

/-- What the buffer of a step holds before the step runs. -/
private def unset : (ty : Ty) × HostData ty.dtype ty.shape :=
  ⟨.tensor .f32 #[0], ⟨#[], rfl⟩⟩

/-- Run the steps of one block, whose parameters the jump that led to it assigned. -/
private def evalSteps
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (inputs : I HostData)
    (types : Array Ty)
    (steps : Array (Step (PyTree.Pos I)))
    (buffers : Buffers)
  : Except String Buffers :=
  steps.foldlM (init := buffers) (evalStep inputs types)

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
    let assigned := (args.zip (paramsOf blocks target)).foldl (init := buffers)
      fun assigned (arg, param) => assigned.set! param (buffers.getD arg unset)
    pure (some target, assigned)
  | .jumpIfZero cond target =>
    match buffers.getD cond unset with
    | ⟨⟨.i32, _⟩, values⟩ =>
      match values.toArray[0]? with
      | some flag => pure (some (if flag != 0 then block + 1 else target), buffers)
      | none => throw s!"buffer {cond} holds no condition"
    | _ => throw s!"buffer {cond} holds no i32 condition"
  | .done => pure (none, buffers)

/--
Run `program` from the start of `block` until a block is done. A loop that never stops makes this
undefined, hence the least fixpoint.
-/
private def runFrom
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    (program : Program I O)
    (inputs : I HostData)
    (block : Nat)
    (buffers : Buffers)
  : Except String Buffers :=
  match evalSteps inputs program.buffers (program.blockSteps block) buffers with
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
    (inputs : I HostData)
  : Except String (O HostData) := do
  let buffers ← runFrom program inputs 0 (Array.replicate program.buffers.size unset)
  PyTree.mapM (fun _ _ view => readOutput buffers view) program.outputs

end Glean.Lower.Interp

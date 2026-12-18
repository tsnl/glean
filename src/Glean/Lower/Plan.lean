import Glean.Lower.WGSL

namespace Glean.Lower

--
-- Plan
--

structure Dispatch where
  kernel : Nat
  /-- The buffer at each `@binding` of group 0, in binding order. -/
  bindings : Array BufferId
  workgroups : Nat × Nat × Nat

structure BufferPlan where
  /-- A multiple of 4, as WebGPU requires of storage bindings and copies. -/
  bytes : Nat
  /-- Contents to upload once, for a buffer that holds a literal. -/
  init : Option ByteArray

/--
What Glean exports for a staged program, and what the runtime loads: WGSL kernels, the buffers they
bind and the order they run in. A program's caller supplies `inputs` and reads `outputs`.
-/
structure Plan where
  features : Array String
  buffers : Array BufferPlan
  kernels : Array String
  dispatches : Array Dispatch
  inputs : Array BufferId
  outputs : Array BufferId

def planVersion : Nat := 1

--
-- Building a plan from a program
--

private def bufferBytes {DType : Type} [WgslScalar DType] (numel : Nat) : Nat :=
  max 4 ((numel * WgslScalar.elemBytes DType + 3) / 4 * 4)

private def Plan.addBuffer (plan : Plan) (buffer : BufferPlan) : Plan × BufferId :=
  ({ plan with buffers := plan.buffers.push buffer }, plan.buffers.size)

/-- Run `kernel` into `output`, sharing the WGSL of an identical kernel already in the plan. -/
private def Plan.addDispatch (plan : Plan) (output : BufferId) (kernel : Kernel) : Plan :=
  let (kernels, index) := match plan.kernels.idxOf? kernel.wgsl with
    | some index => (plan.kernels, index)
    | none => (plan.kernels.push kernel.wgsl, plan.kernels.size)
  let dispatch :=
    { kernel := index, bindings := #[output] ++ kernel.inputs, workgroups := kernel.workgroups }
  { plan with kernels, dispatches := plan.dispatches.push dispatch }

private def literalInit
    {In : Shape → Type}
    {DType : Type}
    [WgslScalar DType]
    {shape : Shape}
  : LowerOp In DType shape → Option ByteArray
  | .literal value => some (WgslScalar.encode value.toArray)
  | _ => none

/-- Give each step its own buffer, so a step's id is its buffer's. -/
private def Plan.addStep
    {In : Shape → Type}
    {DType : Type}
    [WgslScalar DType]
    (plan : Plan)
    (step : Step In DType)
  : Except String Plan := do
  let (plan, id) := plan.addBuffer
    { bytes := bufferBytes (DType := DType) step.numel, init := literalInit step.op }
  let plan := match step.op with
    | .input _ => { plan with inputs := plan.inputs.push id }
    | _ => plan
  match ← Kernel.ofOp step.numel step.strides step.op with
  | some kernel => pure (plan.addDispatch id kernel)
  | none => pure plan

/-- A contiguous buffer holding `view`, copied out of its step's buffer when it is strided. -/
private def Plan.addOutput
    {DType : Type}
    [WgslScalar DType]
    {shape : Shape}
    (plan : Plan)
    (view : View shape)
  : Plan :=
  if view.contiguous && shape.numel > 0 then
    { plan with outputs := plan.outputs.push view.buffer }
  else
    let (plan, id) :=
      plan.addBuffer { bytes := bufferBytes (DType := DType) shape.numel, init := none }
    let plan :=
      if shape.numel == 0 then plan
      else plan.addDispatch id (Kernel.copyView (DType := DType) view)
    { plan with outputs := plan.outputs.push id }

def Plan.ofProgram
    {DType : Type}
    [WgslScalar DType]
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program DType I O)
  : Except String Plan := do
  let empty : Plan :=
    { features := if WgslScalar.f16 DType then #["shader-f16"] else #[]
      buffers := #[], kernels := #[], dispatches := #[], inputs := #[], outputs := #[] }
  let plan ← program.steps.foldlM Plan.addStep empty
  let outputs : List ((shape : Shape) × View shape) :=
    PyTree.toList (fun shape view => ⟨shape, view⟩) program.outputs
  pure (outputs.foldl (fun plan output => plan.addOutput (DType := DType) output.2) plan)

--
-- JSON
--

private def jsonString (s : String) : String :=
  let escape (c : Char) : String :=
    match c with
    | '"' => "\\\""
    | '\\' => "\\\\"
    | '\n' => "\\n"
    | c => if c.toNat < 0x20 then s!"\\u{(String.ofList (Nat.toDigits 16 c.toNat)).leftpad 4 '0'}"
      else c.toString
  "\"" ++ s.foldl (· ++ escape ·) "" ++ "\""

private def jsonArray (items : List String) : String :=
  "[" ++ ", ".intercalate items ++ "]"

private def jsonObject (fields : List (String × String)) : String :=
  "{" ++ ", ".intercalate (fields.map fun (key, value) => s!"{jsonString key}: {value}") ++ "}"

private def jsonNats (values : Array Nat) : String :=
  jsonArray (values.toList.map toString)

private def hexBytes (bytes : ByteArray) : String :=
  let digit (n : UInt8) := Nat.digitChar n.toNat
  bytes.foldl (init := "") fun hex b => (hex.push (digit (b >>> 4))).push (digit (b &&& 15))

private def BufferPlan.toJson (buffer : BufferPlan) : String :=
  jsonObject ([("size", toString buffer.bytes)] ++
    (buffer.init.map fun init => [("init", jsonString (hexBytes init))]).getD [])

private def Dispatch.toJson (dispatch : Dispatch) : String :=
  let (x, y, z) := dispatch.workgroups
  jsonObject
    [ ("kernel", toString dispatch.kernel)
    , ("bindings", jsonNats dispatch.bindings)
    , ("workgroups", jsonNats #[x, y, z]) ]

def Plan.toJson (plan : Plan) : String :=
  jsonObject
    [ ("version", toString planVersion)
    , ("features", jsonArray (plan.features.toList.map jsonString))
    , ("buffers", jsonArray (plan.buffers.toList.map BufferPlan.toJson))
    , ("kernels", jsonArray (plan.kernels.toList.map jsonString))
    , ("dispatches", jsonArray (plan.dispatches.toList.map Dispatch.toJson))
    , ("inputs", jsonNats plan.inputs)
    , ("outputs", jsonNats plan.outputs) ]

end Glean.Lower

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
  size : Nat
  /-- Contents to upload once, for a buffer that holds a literal. -/
  init : Option ByteArray

/--
What Glean exports for a staged program, and what the runtime loads: WGSL kernels, the buffers they
bind and the order they run in. A program's caller supplies `inputs` and reads `outputs`.
-/
structure Plan where
  buffers : Array BufferPlan := #[]
  kernels : Array String := #[]
  dispatches : Array Dispatch := #[]
  inputs : Array BufferId := #[]
  outputs : Array BufferId := #[]

--
-- Building a plan from a program
--

private def Plan.addDispatch (plan : Plan) (output : BufferId) (kernel : Kernel) : Plan :=
  let (kernels, index) := match plan.kernels.idxOf? kernel.wgsl with
    | some index => (plan.kernels, index)
    | none => (plan.kernels.push kernel.wgsl, plan.kernels.size)
  let dispatch :=
    { kernel := index, bindings := #[output] ++ kernel.inputs, workgroups := kernel.workgroups }
  { plan with kernels, dispatches := plan.dispatches.push dispatch }

/-- Give each step its own buffer, so a step's id is its buffer's. -/
private def Plan.addStep
    {In : Shape → Type}
    {DType : Type}
    [WgslScalar DType]
    (plan : Plan)
    (step : Step In DType)
  : Except String Plan := do
  let id := plan.buffers.size
  let (init, inputs) := match step.op with
    | .input _ => (none, plan.inputs.push id)
    | .literal value => (some (WgslScalar.encode value.toArray), plan.inputs)
    | _ => (none, plan.inputs)
  let buffer := { size := WgslScalar.bufferBytes DType step.numel, init }
  let plan := { plan with buffers := plan.buffers.push buffer, inputs }
  match ← Kernel.ofOp step.numel step.strides step.op with
  | some kernel => pure (plan.addDispatch id kernel)
  | none => pure plan

/-- A contiguous buffer holding `view`: its step's, or that of one more step copying it. -/
private def Plan.addOutput
    {DType : Type}
    [WgslScalar DType]
    {shape : Shape}
    (plan : Plan)
    (view : View shape)
  : Except String Plan := do
  if view.contiguous then
    pure { plan with outputs := plan.outputs.push view.buffer }
  else
    let copy : Step (fun _ => Empty) DType := mkStep (.elementwise #[.load view])
    let plan ← plan.addStep copy
    pure { plan with outputs := plan.outputs.push (plan.buffers.size - 1) }

def Plan.ofProgram
    {DType : Type}
    [WgslScalar DType]
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program DType I O)
  : Except String Plan := do
  let plan ← program.steps.foldlM Plan.addStep {}
  let outputs : List ((shape : Shape) × View shape) :=
    PyTree.toList (fun shape view => ⟨shape, view⟩) program.outputs
  outputs.foldlM (fun plan output => plan.addOutput (DType := DType) output.2) plan

--
-- JSON
--

private def planVersion : Nat := 1

private def hexBytes (bytes : ByteArray) : String :=
  let digit (n : UInt8) := Nat.digitChar n.toNat
  bytes.foldl (init := "") fun hex b => (hex.push (digit (b >>> 4))).push (digit (b &&& 15))

private def BufferPlan.toJson (buffer : BufferPlan) : Lean.Json :=
  .mkObj (("size", Lean.toJson buffer.size) :: Lean.Json.opt "init" (buffer.init.map hexBytes))

private def Dispatch.toJson (dispatch : Dispatch) : Lean.Json :=
  let (x, y, z) := dispatch.workgroups
  .mkObj
    [ ("kernel", Lean.toJson dispatch.kernel)
    , ("bindings", Lean.toJson dispatch.bindings)
    , ("workgroups", Lean.toJson #[x, y, z]) ]

def Plan.toJson (plan : Plan) : String :=
  Lean.Json.compress <| .mkObj
    [ ("version", Lean.toJson planVersion)
    , ("buffers", .arr (plan.buffers.map BufferPlan.toJson))
    , ("kernels", Lean.toJson plan.kernels)
    , ("dispatches", .arr (plan.dispatches.map Dispatch.toJson))
    , ("inputs", Lean.toJson plan.inputs)
    , ("outputs", Lean.toJson plan.outputs) ]

end Glean.Lower

import Glean.Lower.Plan

namespace Glean.Lower.WebGPU

--
-- The Rust runtime
--

private opaque DevicePointed : NonemptyType
/-- A WebGPU device the Rust runtime opened, with `shader-f16` where the adapter has it. -/
def Device : Type := DevicePointed.type
instance : Nonempty Device := DevicePointed.property

private opaque SessionPointed : NonemptyType
/-- A plan loaded on a device, with buffers of its own. -/
private def Session : Type := SessionPointed.type
private instance : Nonempty Session := SessionPointed.property

@[extern "glean_webgpu_device_create"]
opaque Device.create : IO Device

@[extern "glean_webgpu_device_name"]
opaque Device.name (device : @& Device) : IO String

@[extern "glean_webgpu_session_load"]
private opaque Device.load (device : @& Device) (planJson : @& String) : IO Session

@[extern "glean_webgpu_session_write"]
private opaque Session.write (session : @& Session) (input : USize) (bytes : @& ByteArray) : IO Unit

@[extern "glean_webgpu_session_run"]
private opaque Session.run (session : @& Session) : IO Unit

@[extern "glean_webgpu_session_read"]
private opaque Session.read (session : @& Session) (output : USize) : IO ByteArray

--
-- Executables
--

/-- A program loaded on a device, taking inputs in the order of the program's input steps. -/
structure Executable (I O : (DType → Shape → Type) → Type) [PyTree I] where
  private session : Session
  private inputs : Array ((d : DType) × (shape : Shape) × PyTree.Pos I d shape)

private def inputPositions
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    (program : Program I O)
  : Array ((d : DType) × (shape : Shape) × PyTree.Pos I d shape) :=
  program.steps.filterMap fun step =>
    match step.op with
    | .input pos => some ⟨step.dtype, step.shape, pos⟩
    | _ => none

/-- Lower `program` to a plan and load it on `device`. -/
def compile
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (device : Device)
    (program : Program I O)
  : IO (Executable I O) := do
  let plan ← IO.ofExcept (Plan.ofProgram program)
  let session ← device.load plan.toJson
  pure { session, inputs := inputPositions program }

/-- Upload `inputs`, run every dispatch, and read back the outputs. -/
def Executable.run
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (exec : Executable I O)
    (inputs : I Data)
  : IO (O Data) := do
  for (⟨d, _, pos⟩, index) in exec.inputs.zipIdx do
    exec.session.write index.toUSize (encodeData d (PyTree.get inputs pos).toArray)
  exec.session.run
  let readOutputs : StateT Nat IO (O Data) := PyTree.generateM fun d shape _ => do
    let index ← modifyGet fun index => (index, index + 1)
    let bytes ← exec.session.read index.toUSize
    pure (decodeData d shape.numel bytes)
  readOutputs.run' 0

end Glean.Lower.WebGPU

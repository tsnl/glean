import Glean.Lower.Plan

namespace Glean.Lower

namespace WebGPU

--
-- The Rust runtime
--

private opaque DevicePointed : NonemptyType
/-- A WebGPU device the Rust runtime opened, with `shader-f16` where the adapter has it. -/
def Device : Type := DevicePointed.type
instance : Nonempty Device := DevicePointed.property

private opaque BufferPointed : NonemptyType
/-- A buffer on a WebGPU device. To C and Rust it is a `GleanBuffer`, which other code can bind. -/
def Buffer : Type := BufferPointed.type
instance : Nonempty Buffer := BufferPointed.property

private opaque SessionPointed : NonemptyType
/-- A plan loaded on a device, with buffers of its own. -/
private def Session : Type := SessionPointed.type
private instance : Nonempty Session := SessionPointed.property

@[extern "glean_webgpu_device_create"]
opaque Device.create : IO Device

@[extern "glean_webgpu_device_name"]
opaque Device.name (device : @& Device) : IO String

@[extern "glean_webgpu_buffer_new"]
private opaque Device.upload (device : @& Device) (bytes : @& ByteArray) : IO Buffer

@[extern "glean_webgpu_buffer_read"]
private opaque Buffer.read (buffer : @& Buffer) : IO ByteArray

@[extern "glean_webgpu_session_load"]
private opaque Device.load (device : @& Device) (planJson : @& String) : IO Session

/-- Run the plan on the contents of `inputs`, and give each of its `outputs` a buffer of its own. -/
@[extern "glean_webgpu_session_run"]
private opaque Session.run
    (session : @& Session)
    (inputs : @& Array Buffer)
    (outputs : USize)
  : IO (Array Buffer)

end WebGPU

--
-- Data
--

/--
The numbers of a tensor outside any program: in the host's memory, or in a buffer on a WebGPU
device, where they stay from one run to the next until something reads them.

A run only reads its inputs and makes new outputs. Whoever else writes a buffer orders that with
the runs that read it.
-/
inductive Data (d : DType) (shape : Shape) where
  | host (values : HostData d shape)
  | webgpu (buffer : WebGPU.Buffer)

instance {d : DType} {shape : Shape} : Coe (HostData d shape) (Data d shape) := ⟨.host⟩

instance {P : (DType → Shape → Type) → Type} [PyTree P] : Coe (P HostData) (P Data) :=
  ⟨PyTree.map fun _ _ => .host⟩

/-- The numbers of `data`, brought to the host if they are not there. -/
def Data.read {d : DType} {shape : Shape} : Data d shape → IO (HostData d shape)
  | .host values => pure values
  | .webgpu buffer => do pure (decodeData d shape.numel (← buffer.read))

/-- `Data.read` of every leaf. -/
def PyTree.read {P : (DType → Shape → Type) → Type} [PyTree P] (tree : P Data)
  : IO (P HostData) :=
  PyTree.mapM (fun _ _ data => data.read) tree

namespace WebGPU

/-- The buffer that holds `data`, which is a new one for data on the host. -/
def Device.bufferOf {d : DType} {shape : Shape} (device : Device) : Data d shape → IO Buffer
  | .host values => device.upload (encodeData d values.toArray)
  | .webgpu buffer => pure buffer

--
-- Executables
--

/-- A program loaded on a device, taking inputs in the order of the program's input steps. -/
structure Executable (I O : (DType → Shape → Type) → Type) [PyTree I] where
  private device : Device
  private session : Session
  private inputs : Array ((d : DType) × (shape : Shape) × PyTree.Pos I d shape)

private def inputPositions
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    (program : Program I O)
  : Array ((d : DType) × (shape : Shape) × PyTree.Pos I d shape) :=
  program.steps.filterMap fun
    | .input (d := d) (shape := shape) pos _ => some ⟨d, shape, pos⟩
    | _ => none

/-- Lower `program` to a plan and load it on `device`. -/
def compile
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (device : Device)
    (program : Program I O)
  : IO (Executable I O) := do
  let plan := Plan.ofProgram program
  let session ← device.load plan.toJson
  pure { device, session, inputs := inputPositions program }

/-- Run every dispatch on `inputs`, those on the host uploaded first. The outputs stay there. -/
def Executable.run
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (exec : Executable I O)
    (inputs : I Data)
  : IO (O Data) := do
  let given ← exec.inputs.mapM fun ⟨_, _, pos⟩ => exec.device.bufferOf (PyTree.get inputs pos)
  let made ← exec.session.run given (PyTree.tys O).length.toUSize
  let takeOutputs : StateT Nat IO (O Data) := PyTree.generateM fun _ _ _ => do
    let index ← modifyGet fun index => (index, index + 1)
    let some buffer := made[index]? | throw (.userError s!"the run made no output {index}")
    pure (.webgpu buffer)
  takeOutputs.run' 0

end WebGPU

end Glean.Lower

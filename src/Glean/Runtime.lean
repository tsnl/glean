namespace Glean.Runtime

/-!
The Rust runtime in `runtime/`, bound to Lean: WebGPU devices, buffers of bytes on them, and plans,
which are the JSON that `Glean.Lower.Plan` exports. It knows nothing of tensors or programs.
-/

private opaque DevicePointed : NonemptyType
/-- A WebGPU device, with `shader-f16` where the adapter has it. -/
def Device : Type := DevicePointed.type
instance : Nonempty Device := DevicePointed.property

private opaque BufferPointed : NonemptyType
/-- Bytes on a device: a `DeviceBuffer` of the Rust runtime, a `GleanBuffer` to C. -/
def Buffer : Type := BufferPointed.type
instance : Nonempty Buffer := BufferPointed.property

private opaque SessionPointed : NonemptyType
/-- A plan loaded on a device, with buffers of its own. -/
def Session : Type := SessionPointed.type
instance : Nonempty Session := SessionPointed.property

@[extern "lean_glean_device_create"]
opaque Device.create : IO Device

@[extern "lean_glean_device_name"]
opaque Device.name (device : @& Device) : IO String

@[extern "lean_glean_buffer_new"]
opaque Device.uploadBytes (device : @& Device) (bytes : @& ByteArray) : IO Buffer

@[extern "lean_glean_buffer_read"]
opaque Buffer.readBytes (buffer : @& Buffer) : IO ByteArray

@[extern "lean_glean_session_load"]
opaque Device.load (device : @& Device) (planJson : @& String) : IO Session

/-- Run the plan on the contents of `inputs`, and give each of its `outputs` a buffer of its own. -/
@[extern "lean_glean_session_run"]
opaque Session.run
    (session : @& Session)
    (inputs : @& Array Buffer)
    (outputs : USize)
  : IO (Array Buffer)

end Glean.Runtime

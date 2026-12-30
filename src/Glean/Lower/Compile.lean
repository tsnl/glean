import Glean.Lower.Fuse
import Glean.Lower.Inline
import Glean.Lower.Plan
import Glean.Lower.Program
import Glean.Runtime

open Glean.Runtime (Device Session)

namespace Glean.Lower

--
-- Buffers
--

/--
A tensor's elements on a device, where a `Tensor` is a program's way to compute some. They stay
there from one run to the next, until something reads them.

A run only reads its inputs and makes new outputs. Whoever else writes a buffer orders that with
the runs that read it.
-/
structure Buffer (d : DType) (shape : Shape) where
  bytes : Runtime.Buffer

/-- The contents of the buffer that holds `values`: the bits of each, little-endian. -/
def encodeData (d : DType) (values : Array d.Host) : ByteArray :=
  let bytes := values.foldl (init := .empty) fun bytes value =>
    let bits := DType.toBits value
    (List.range d.elemBytes).foldl (fun bytes k => bytes.push (bits >>> (8 * k).toUInt32).toUInt8)
      bytes
  (List.range (d.bufferBytes values.size - bytes.size)).foldl (fun bytes _ => bytes.push 0) bytes

def decodeData (d : DType) (count : Nat) (bytes : ByteArray) : Vector d.Host count :=
  Vector.ofFn fun i =>
    DType.ofBits <| (List.range d.elemBytes).foldl (init := 0) fun bits k =>
      bits ||| (bytes.get! (i.val * d.elemBytes + k)).toUInt32 <<< (8 * k).toUInt32

def _root_.Glean.Runtime.Device.upload
    {d : DType}
    {shape : Shape}
    (device : Device)
    (values : Value d shape)
  : IO (Buffer d shape) := do
  pure ⟨← device.uploadBytes (encodeData d values.toArray)⟩

def Buffer.read {d : DType} {shape : Shape} (buffer : Buffer d shape)
  : IO (Value d shape) := do
  let bytes ← buffer.bytes.readBytes
  unless bytes.size == d.bufferBytes shape.numel do
    throw (.userError s!"a buffer of {bytes.size} bytes does not hold {repr d} of shape {shape}")
  pure (decodeData d shape.numel bytes)

--
-- Compiled functions
--

/-- Run `session`, whose outputs are the leaves of `O` in order. -/
private def runSession
    {O : (DType → Shape → Type) → Type}
    [PyTree O]
    (session : Session)
    (inputs : Array Runtime.Buffer)
  : IO (O Buffer) := do
  let made ← session.run inputs (PyTree.tys O).length.toUSize
  let takeOutputs : StateT Nat IO (O Buffer) := PyTree.generateM fun _ _ _ => do
    let index ← modifyGet fun index => (index, index + 1)
    let some bytes := made[index]? | throw (.userError s!"the run made no output {index}")
    pure ⟨bytes⟩
  takeOutputs.run' 0

/-- The program that computes `f` of its parameters, in as few kernels as fusing leaves. -/
def Program.stage
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (f : I Tensor → O Tensor)
  : Except String Program := do
  let lowered ← Program.lower f
  let inlined := lowered.inline
  pure inlined.fuse

/-- Stage `f` once and load it on `device`, where what each run gives stays. -/
def _root_.Glean.Runtime.Device.compile
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (device : Device)
    (f : I Tensor → O Tensor)
  : IO (I Buffer → IO (O Buffer)) := do
  let program ← IO.ofExcept (Program.stage f)
  let session ← device.load (Plan.ofProgram program).toJson
  pure fun inputs =>
    let given := PyTree.toList (fun _ _ (input : Buffer _ _) => input.bytes) inputs
    runSession session (program.inputs.filterMap fun (number, _) => given[number]?)

end Glean.Lower

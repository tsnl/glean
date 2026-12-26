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

def _root_.Glean.Runtime.Device.upload
    {d : DType}
    {shape : Shape}
    (device : Device)
    (values : Value d.Host shape)
  : IO (Buffer d shape) := do
  pure ⟨← device.uploadBytes (encodeData d values.toArray)⟩

def Buffer.read {d : DType} {shape : Shape} (buffer : Buffer d shape)
  : IO (Value d.Host shape) := do
  let bytes ← buffer.bytes.readBytes
  unless bytes.size == d.bufferBytes shape.numel do
    throw (.userError s!"a buffer of {bytes.size} bytes does not hold {repr d} of shape {shape}")
  pure (decodeData d shape.numel bytes)

--
-- Compiled functions
--

/-- The leaves of `inputs`, in the order of the program's input steps. -/
private def Program.inputBuffers
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    (program : Program I O)
    (inputs : I Buffer)
  : Array Runtime.Buffer :=
  program.steps.filterMap fun
    | .input pos _ => some (PyTree.get inputs pos).bytes
    | _ => none

/-- Run `session`, whose outputs are the leaves of `O` in traversal order. -/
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

/-- Stage `f` once and load it on `device`, where what each run gives stays. -/
def _root_.Glean.Runtime.Device.compile
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (device : Device)
    (f : I (Tensor (ProgramScope I)) → O (Tensor (ProgramScope I)))
  : IO (I Buffer → IO (O Buffer)) := do
  let program ← IO.ofExcept (Program.stage f)
  let plan := Plan.ofProgram program
  let session ← device.load plan.toJson
  pure fun inputs => runSession session (program.inputBuffers inputs)

end Glean.Lower

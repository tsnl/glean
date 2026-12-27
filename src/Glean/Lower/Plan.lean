import Lean.Data.Json
import Glean.Lower.Reuse
import Glean.Lower.WGSL

namespace Glean.Lower

--
-- Plan
--

/-- What a shader binds at the binding of its index: a buffer that it reads or one it writes. -/
inductive Attachment where
  | read (buffer : BufferId)
  | write (buffer : BufferId)

private def Attachment.buffer : Attachment → BufferId
  | .read buffer | .write buffer => buffer

/-- One run of the kernel `kernel`, with `attachments` bound in order. -/
structure Dispatch where
  kernel : Nat
  attachments : Array Attachment
  workgroups : Workgroups

/--
What Glean exports for a program, and what the runtime loads: the bytes of each of `buffers`, WGSL
`kernels`, and the `dispatches` that run them, in order. The caller fills the buffers of `inputs`,
which a run may overwrite, and reads those of `outputs`.
-/
structure Plan where
  buffers : Array Nat
  kernels : Array String := #[]
  dispatches : Array Dispatch := #[]
  inputs : Array BufferId
  outputs : Array BufferId

--
-- Building a plan from a program
--

private def Plan.dispatch (plan : Plan) (shader : Shader) (attachments : Array Attachment) : Plan :=
  let (kernels, kernel) := match plan.kernels.idxOf? shader.wgsl with
    | some kernel => (plan.kernels, kernel)
    | none => (plan.kernels.push shader.wgsl, plan.kernels.size)
  let { workgroups, .. } := shader
  { plan with kernels, dispatches := plan.dispatches.push { kernel, attachments, workgroups } }

/--
What `kernel` binds, and how it declares each: the buffers of the values that it keeps, and then of
those that it reads. One that it reads where it writes another is read through that one's binding,
which is declared for them both.
-/
private def attachmentsOf (program : Program) (bufferOf : ValueId → BufferId) (kernel : Kernel)
  : Array (Attachment × Binding) :=
  let written := kernel.writes.map fun { value, target, .. } =>
    let dtype := (program.types.getD value (.tensor .f32 #[])).dtype
    (Attachment.write (bufferOf value),
      { dtype, writable := true, atomic := !(target matches .here) : Binding })
  kernel.reads.foldl (init := written) fun attached (value, dtype) =>
    match attached.findIdx? (·.1.buffer == bufferOf value) with
    | some index => attached.modify index fun (attachment, binding) =>
      (attachment, { binding with dtype := Binding.dtypeOver binding.dtype dtype })
    | none => attached.push (.read (bufferOf value), { dtype, writable := false })

private def Plan.addKernel
    (program : Program)
    (bufferOf : ValueId → BufferId)
    (plan : Plan)
    (kernel : Kernel)
  : Plan :=
  let attached := attachmentsOf program bufferOf kernel
  let bindingOf (value : ValueId) :=
    (attached.findIdx? (·.1.buffer == bufferOf value)).getD 0
  let shaders := Shader.ofKernel (attached.map (·.2)) bindingOf kernel
  shaders.foldl (init := plan) fun plan (shader, bound) =>
    plan.dispatch shader (bound.filterMap (attached[·]?.map (·.1)))

def Plan.ofProgram (program : Program) : Plan :=
  let { ofValue, bytes } := program.storage
  let bufferOf (value : ValueId) : BufferId := (ofValue[value]?.join).getD 0
  program.kernels.foldl (Plan.addKernel program bufferOf) {
    buffers := bytes
    inputs := program.inputs.map (bufferOf ·.2)
    outputs := program.outputs.map bufferOf }

--
-- JSON
--

deriving instance Lean.ToJson for Workgroups, Attachment, Dispatch, Plan

def Plan.toJson (plan : Plan) : String :=
  (Lean.toJson plan).compress

end Glean.Lower

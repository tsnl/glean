import Lean.Data.Json
import Glean.Lower.Reuse
import Glean.Lower.WGSL

namespace Glean.Lower

--
-- Plan
--

/-- One run of the kernel `kernel`, which binds each of `buffers` at the binding of its index. -/
structure Dispatch where
  kernel : Nat
  buffers : Array BufferId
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

private def Plan.dispatch (plan : Plan) (shader : Shader) (buffers : Array BufferId) : Plan :=
  let (kernels, kernel) := match plan.kernels.idxOf? shader.wgsl with
    | some kernel => (plan.kernels, kernel)
    | none => (plan.kernels.push shader.wgsl, plan.kernels.size)
  let { workgroups, .. } := shader
  { plan with kernels, dispatches := plan.dispatches.push { kernel, buffers, workgroups } }

/--
What `kernel` binds, and how it declares each: the buffers of the values that it keeps, and then of
those that it reads. One that it reads where it writes another is read through that one's binding,
which is declared for them both.
-/
private def bindingsOf (program : Program) (bufferOf : ValueId → BufferId) (kernel : Kernel)
  : Array (BufferId × Binding) :=
  let dtypeOf (value : ValueId) := (program.types.getD value (.tensor .f32 #[])).dtype
  let written := kernel.writes.map fun { value, target, .. } =>
    let atomic := !(target matches .here)
    (bufferOf value, ({ dtype := dtypeOf value, writable := true, atomic } : Binding))
  kernel.reads.foldl (init := written) fun bound (value, _) =>
    match bound.findIdx? (·.1 == bufferOf value) with
    | some index => bound.modify index fun (buffer, binding) =>
      (buffer, { binding with dtype := Binding.dtypeOver binding.dtype (dtypeOf value) })
    | none => bound.push (bufferOf value, { dtype := dtypeOf value, writable := false })

private def Plan.addKernel
    (program : Program)
    (bufferOf : ValueId → BufferId)
    (plan : Plan)
    (kernel : Kernel)
  : Plan :=
  let bound := bindingsOf program bufferOf kernel
  let bindingOf (value : ValueId) := (bound.findIdx? (·.1 == bufferOf value)).getD 0
  let shaders := Shader.ofKernel (bound.map (·.2)) bindingOf kernel
  shaders.foldl (init := plan) fun plan (shader, bindings) =>
    plan.dispatch shader (bindings.filterMap (bound[·]?.map (·.1)))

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

deriving instance Lean.ToJson for Workgroups, Dispatch, Plan

def Plan.toJson (plan : Plan) : String :=
  (Lean.toJson plan).compress

end Glean.Lower

import Glean.Lower.Reuse
import Glean.Lower.WGSL

namespace Glean.Lower

--
-- Plan
--

/-- What an op reads: a buffer, or a constant, which nothing writes. -/
inductive Resource where
  | buffer (id : Nat)
  | constant (id : Nat)
deriving BEq

/-- What a kernel binds at the binding of its index: a resource it reads, or a buffer it writes. -/
inductive Attachment where
  | read (resource : Resource)
  | write (buffer : Nat)
deriving Inhabited

private def Attachment.resource : Attachment → Resource
  | .read resource => resource
  | .write buffer => .buffer buffer

/-- One thing for the runtime to do. It does a plan's ops in order, until it runs past the last. -/
inductive Op where
  /-- Run `kernel` with `attachments` bound in order. -/
  | dispatch (kernel : Nat) (attachments : Array Attachment) (workgroups : Workgroups)
  /-- Copy as many bytes of `src` as buffer `dst` has, which `src` has at least. -/
  | copy (src : Resource) (dst : Nat)
  /-- Go on from op `target`. -/
  | jump (target : Nat)
  /-- Go on from op `target` if the first word of `cond`, a 32-bit integer, is zero. -/
  | jumpIfZero (cond : Resource) (target : Nat)
  /-- Go on from op `target`. The ops between are a thunk, named by the first, and not run yet. -/
  | defer (target : Nat)
  /-- Run `thunk` to its `resume`, unless it has run since it was last deferred. -/
  | demand (thunk : Nat)
  /-- End a thunk, and go on after the `demand` that it runs for. -/
  | resume

structure BufferPlan where
  size : Nat

/--
What Glean exports for a staged program, and what the runtime loads: WGSL kernels, the constants
and buffers they bind, and the ops that run them. `constants` holds each literal's contents, which
the runtime uploads once with the kernels. A program's caller supplies `inputs`, which a run may
overwrite, and reads `outputs`.
-/
structure Plan where
  constants : Array ByteArray := #[]
  buffers : Array BufferPlan := #[]
  kernels : Array String := #[]
  ops : Array Op := #[]
  inputs : Array BufferId := #[]
  outputs : Array BufferId := #[]

--
-- Building a plan from a program
--

private def Plan.addOp (plan : Plan) (op : Op) : Plan :=
  { plan with ops := plan.ops.push op }

/-- Where each buffer is: a literal's constant, or the slot `slots` gives it. -/
private structure Places where
  slots : Slots
  constantOf : Array (Option Nat)

private def Places.slot (places : Places) (buffer : BufferId) : Nat :=
  places.slots.ofBuffer[buffer]!

private def Places.resource (places : Places) (buffer : BufferId) : Resource :=
  match places.constantOf[buffer]?.join with
  | some constant => .constant constant
  | none => .buffer (places.slot buffer)

/-- Dispatch `kernel` with `attachments`. -/
private def Plan.addDispatch (plan : Plan) (attachments : Array Attachment) (kernel : Kernel)
  : Plan :=
  let (kernels, index) := match plan.kernels.idxOf? kernel.wgsl with
    | some index => (plan.kernels, index)
    | none => (plan.kernels.push kernel.wgsl, plan.kernels.size)
  { plan with kernels }.addOp (.dispatch index attachments kernel.workgroups)

/--
What `step` binds, each with the dtype it is declared: the slots of the buffers it writes, then
what else it reads. A buffer it reads where it writes another is read through that one's
attachment, which is declared for them both.
-/
private def attachmentsOf
    {In : DType → Shape → Type}
    (places : Places)
    (types : Array Ty)
    (step : Step In)
  : Array (Attachment × DType) :=
  let written := step.made.map fun buffer =>
    (Attachment.write (places.slot buffer), (types.getD buffer (.tensor .f32 #[])).dtype)
  step.loads.foldl (init := written) fun attached (buffer, dtype) =>
    let resource := places.resource buffer
    match attached.findIdx? (·.1.resource == resource) with
    | some index => attached.modify index fun (attachment, written) =>
      (attachment, Binding.dtypeOver written dtype)
    | none => attached.push (.read resource, dtype)

/-- What `step` asks of the plan: an input from the host, or its kernels. -/
private def Plan.addStep
    {In : DType → Shape → Type}
    (places : Places)
    (types : Array Ty)
    (plan : Plan)
  : Step In → Plan
  | .input _ buffer => { plan with inputs := plan.inputs.push (places.slot buffer) }
  | .literal .. => plan
  | step =>
    let attached := attachmentsOf places types step
    let bindings := attached.map fun (attachment, dtype) => ⟨dtype, attachment matches .write _⟩
    let bindingOf (buffer : BufferId) :=
      (attached.findIdx? (·.1.resource == places.resource buffer)).getD 0
    let attachments := attached.map (·.1)
    (Kernel.ofStep bindings bindingOf step).foldl (init := plan) fun plan (kernel, bound) =>
      plan.addDispatch (bound.map (attachments[·]!)) kernel

/--
Copies that carry out `moves`, each a `(dst, src)` with a `dst` of its own, as if all at once: one
at a time, none overwriting a buffer still to be read. When every `dst` is still to be read, the
moves form a cycle, and one `dst` is saved in a new buffer first. `fuel` is two for each move.
-/
private def Plan.addMoves (plan : Plan) : Nat → List (Nat × Resource) → Plan
  | _, [] => plan
  | 0, _ => plan
  | fuel + 1, (first, src) :: rest =>
    let moves := (first, src) :: rest
    match moves.find? fun (dst, _) => moves.all fun (_, src) => src != .buffer dst with
    | some (dst, src) =>
      (plan.addOp (.copy src dst)).addMoves fuel (moves.filter (·.1 != dst))
    | none =>
      let saved := plan.buffers.size
      let buffer := { size := (plan.buffers[first]?.map (·.size)).getD 0 }
      let resaved (src : Resource) := if src == .buffer first then .buffer saved else src
      { plan with buffers := plan.buffers.push buffer }.addOp (.copy (.buffer first) saved)
        |>.addMoves fuel (moves.map fun (dst, src) => (dst, resaved src))

/-- The ops that leave `block`. Their targets name blocks until `Plan.ofProgram` has placed each. -/
private def Plan.addExit
    (places : Places)
    (blocks : Array Block)
    (plan : Plan)
    (block : Nat)
  : Exit → Plan
  | .jump target args =>
    let moves := (args.toList.zip (paramsOf blocks target).toList).filterMap fun (arg, param) =>
      let move := (places.slot param, places.resource arg)
      if .buffer move.1 == move.2 then none else some move
    let plan := plan.addMoves (2 * moves.length) moves
    if target == block + 1 then plan else plan.addOp (.jump target)
  | .jumpIfZero cond target =>
    plan.addOp (.jumpIfZero (places.resource cond) target)
  | .defer target => plan.addOp (.defer target)
  | .demand thunk => plan.addOp (.demand thunk)
  | .resume _ => plan.addOp .resume
  | .done => plan

/--
A contiguous buffer holding `view`: its step's, or one more that a kernel copies it into, as it
does a constant.
-/
private def Plan.addOutput
    {shape : Shape}
    (places : Places)
    (plan : Plan)
    (d : DType)
    (view : BufferView shape)
  : Plan :=
  if let (.buffer slot, true) := (places.resource view.buffer, view.view.dense) then
    { plan with outputs := plan.outputs.push slot }
  else
    let output := plan.buffers.size
    let buffer := { size := d.bufferBytes shape.numel }
    let plan :=
      { plan with buffers := plan.buffers.push buffer, outputs := plan.outputs.push output }
    match Kernel.copy d view with
    | some kernel =>
      plan.addDispatch #[.write output, .read (places.resource view.buffer)] kernel
    | none => plan

private def Op.retarget (opOfBlock : Array Nat) : Op → Op
  | .jump target => .jump opOfBlock[target]!
  | .jumpIfZero cond target => .jumpIfZero cond opOfBlock[target]!
  | .defer target => .defer opOfBlock[target]!
  | .demand thunk => .demand opOfBlock[thunk]!
  | op => op

def Plan.ofProgram
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
  : Plan :=
  let slots := program.slots
  let (constants, constantOf) := program.steps.foldl
    (init := (#[], Array.replicate program.buffers.size none)) fun (constants, constantOf) step =>
      match step with
      | .literal (d := d) value buffer =>
        let constant := encodeData d value.toArray
        (constants.push constant, constantOf.setIfInBounds buffer (some constants.size))
      | _ => (constants, constantOf)
  let places : Places := { slots, constantOf }
  let buffers := slots.bytes.map fun size => { size }
  let init : Plan × Array Nat := ({ constants, buffers }, #[])
  let (plan, opOfBlock) := program.blocks.zipIdx.foldl (init := init)
    fun (plan, opOfBlock) (block, index) =>
      let opOfBlock := opOfBlock.push plan.ops.size
      let plan := (program.blockSteps index).foldl (Plan.addStep places program.buffers) plan
      (plan.addExit places program.blocks index block.exit, opOfBlock)
  let plan := { plan with ops := plan.ops.map (·.retarget opOfBlock) }
  let outputs : List (DType × (shape : Shape) × BufferView shape) :=
    PyTree.toList (fun d shape view => (d, ⟨shape, view⟩)) program.outputs
  outputs.foldl (fun plan (d, output) => plan.addOutput places d output.2) plan

--
-- JSON
--

private instance : Lean.ToJson ByteArray where
  toJson bytes := Lean.toJson (bytes.data.map (·.toNat))

deriving instance Lean.ToJson for Workgroups, Resource, Attachment, Op, BufferPlan, Plan

def Plan.toJson (plan : Plan) : String :=
  (Lean.toJson plan).compress

end Glean.Lower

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

/-- One thing for the runtime to do. It does a plan's ops in order, until it runs past the last. -/
inductive Op where
  /-- Run `kernel` into the buffer `output`, at `@binding(0)`, reading `inputs` at the rest. -/
  | dispatch (kernel : Nat) (output : Nat) (inputs : Array Resource) (workgroups : Workgroups)
  | copy (src : Resource) (dst : Nat)
  /-- Go on from op `target`. -/
  | jump (target : Nat)
  /-- Go on from op `target` if the first word of `cond`, a 32-bit integer, is zero. -/
  | jumpIfZero (cond : Resource) (target : Nat)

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

/-- Where each step's value is: a literal's constant, or the buffer `slots` gives it. -/
private structure Places where
  slots : Slots
  constantOf : Array (Option Nat)

private def Places.resource (places : Places) (step : BufferId) : Resource :=
  match places.constantOf[step]?.join with
  | some constant => .constant constant
  | none => .buffer places.slots.ofStep[step]!

private def Places.slot (places : Places) (step : BufferId) : Nat :=
  places.slots.ofStep[step]!

/-- Dispatch `kernel` into buffer `output`. -/
private def Plan.addDispatch
    (plan : Plan)
    (places : Places)
    (output : Nat)
    (kernel : Kernel)
  : Plan :=
  let (kernels, index) := match plan.kernels.idxOf? kernel.wgsl with
    | some index => (plan.kernels, index)
    | none => (plan.kernels.push kernel.wgsl, plan.kernels.size)
  let inputs := kernel.inputs.map places.resource
  { plan with kernels }.addOp (.dispatch index output inputs kernel.workgroups)

/-- What `step` asks of the plan: an input from the host, or a kernel into its buffer. -/
private def Plan.addStep
    {In : DType → Shape → Type}
    (places : Places)
    (plan : Plan)
    (step : Step In)
    (id : BufferId)
  : Except String Plan := do
  let slot := places.slot id
  match step.op with
  | .input _ => pure { plan with inputs := plan.inputs.push slot }
  | .literal _ => pure plan
  | op =>
    let inPlace := op.loadBuffers.find? (places.resource · == .buffer slot)
    match ← Kernel.ofOp step.numel step.strides op inPlace with
    | some kernel => pure (plan.addDispatch places slot kernel)
    | none => pure plan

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
    let start := blockStart blocks target
    let moves := args.toList.zipIdx.filterMap fun (arg, param) =>
      let move := (places.slot (start + param), places.resource arg)
      if .buffer move.1 == move.2 then none else some move
    let plan := plan.addMoves (2 * moves.length) moves
    if target == block + 1 then plan else plan.addOp (.jump target)
  | .jumpIfZero cond target =>
    plan.addOp (.jumpIfZero (places.resource cond) target)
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
    (view : View shape)
  : Except String Plan := do
  if let (.buffer slot, true) := (places.resource view.buffer, view.contiguous) then
    pure { plan with outputs := plan.outputs.push slot }
  else
    let copy : Step (fun _ _ => Empty) := mkStep (d := d) (.elementwise #[.load d view])
    let output := plan.buffers.size
    let buffer := { size := d.bufferBytes copy.numel }
    let plan :=
      { plan with buffers := plan.buffers.push buffer, outputs := plan.outputs.push output }
    match ← Kernel.ofOp copy.numel copy.strides copy.op none with
    | some kernel => pure (plan.addDispatch places output kernel)
    | none => pure plan

private def Op.retarget (opOfBlock : Array Nat) : Op → Op
  | .jump target => .jump opOfBlock[target]!
  | .jumpIfZero cond target => .jumpIfZero cond opOfBlock[target]!
  | op => op

def Plan.ofProgram
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
  : Except String Plan := do
  let slots := program.slots
  let literals := program.steps.filterMap fun step =>
    match step.op with
    | .literal value => some (encodeData step.dtype value.toArray)
    | _ => none
  let constantOf := (program.steps.foldl (init := (#[], 0)) fun (constantOf, next) step =>
    match step.op with
    | .literal _ => (constantOf.push (some next), next + 1)
    | _ => (constantOf.push none, next)).1
  let places : Places := { slots, constantOf }
  let buffers := slots.bytes.map fun size => { size }
  let init : Plan × Array Nat := ({ constants := literals, buffers }, #[])
  let (plan, opOfBlock) ← program.blocks.zipIdx.foldlM (init := init)
    fun (plan, opOfBlock) (block, index) => do
      let opOfBlock := opOfBlock.push plan.ops.size
      let plan ← (program.blockSteps index).foldlM (init := plan) fun plan (step, id) =>
        plan.addStep places step id
      pure (plan.addExit places program.blocks index block.exit, opOfBlock)
  let plan := { plan with ops := plan.ops.map (·.retarget opOfBlock) }
  let outputs : List (DType × (shape : Shape) × View shape) :=
    PyTree.toList (fun d shape view => (d, ⟨shape, view⟩)) program.outputs
  outputs.foldlM (fun plan (d, output) => plan.addOutput places d output.2) plan

--
-- JSON
--

private def planVersion : Nat := 4

private instance : Lean.ToJson ByteArray where
  toJson bytes := Lean.toJson (bytes.data.map (·.toNat))

deriving instance Lean.ToJson for Workgroups, Resource, Op, BufferPlan, Plan

def Plan.toJson (plan : Plan) : String :=
  ((Lean.toJson plan).setObjVal! "version" (Lean.toJson planVersion)).compress

end Glean.Lower

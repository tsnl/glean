import Glean.Lower.Reuse
import Glean.Lower.WGSL

namespace Glean.Lower

--
-- Plan
--

/-- One thing for the runtime to do. It does a plan's ops in order, until it runs past the last. -/
inductive Op where
  /-- Run `kernel` over `bindings`, the buffer at each `@binding` of group 0 in binding order. -/
  | dispatch (kernel : Nat) (bindings : Array BufferId) (workgroups : Workgroups)
  | copy (src dst : BufferId)
  /-- Go on from op `target`. -/
  | jump (target : Nat)
  /-- Go on from op `target` if the first element of `cond` has none of the bits of `mask`. -/
  | jumpIfZero (cond : BufferId) (mask : Nat) (target : Nat)

structure BufferPlan where
  size : Nat
  /-- Contents to upload once, for a buffer that holds a literal. -/
  init : Option ByteArray := none

/--
What Glean exports for a staged program, and what the runtime loads: WGSL kernels, the buffers they
bind and the ops that run them. A program's caller supplies `inputs` and reads `outputs`; no op
writes a buffer the caller or `init` filled.
-/
structure Plan where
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

/-- Dispatch `kernel` into buffer `output`, where `slotOf` gives the buffer of each step. -/
private def Plan.addDispatch
    (plan : Plan)
    (slotOf : BufferId → BufferId)
    (output : BufferId)
    (kernel : Kernel)
  : Plan :=
  let (kernels, index) := match plan.kernels.idxOf? kernel.wgsl with
    | some index => (plan.kernels, index)
    | none => (plan.kernels.push kernel.wgsl, plan.kernels.size)
  let bindings := #[output] ++ kernel.inputs.map slotOf
  { plan with kernels }.addOp (.dispatch index bindings kernel.workgroups)

/-- What `step` asks of the plan: an upload from the host, or a kernel into its buffer. -/
private def Plan.addStep
    {In : Shape → Type}
    {DType : Type}
    [WgslScalar DType]
    (slots : Slots)
    (plan : Plan)
    (step : Step In DType)
    (id : BufferId)
  : Except String Plan := do
  let slotOf (b : BufferId) := slots.ofStep[b]!
  let slot := slotOf id
  match step.op with
  | .input _ => pure { plan with inputs := plan.inputs.push slot }
  | .literal value =>
    let init := some (WgslScalar.encode value.toArray)
    pure { plan with buffers := plan.buffers.modify slot ({ · with init }) }
  | op =>
    let inPlace := op.loadBuffers.find? (slotOf · == slot)
    match ← Kernel.ofOp step.numel step.strides op inPlace with
    | some kernel => pure (plan.addDispatch slotOf slot kernel)
    | none => pure plan

/--
Copies that carry out `moves`, each a `(dst, src)` with a `dst` of its own, as if all at once: one
at a time, none overwriting a buffer still to be read. When every `dst` is still to be read, the
moves form a cycle, and one `dst` is saved in a new buffer first. `fuel` is two for each move.
-/
private def Plan.addMoves (plan : Plan) : Nat → List (BufferId × BufferId) → Plan
  | _, [] => plan
  | 0, _ => plan
  | fuel + 1, (first, src) :: rest =>
    let moves := (first, src) :: rest
    match moves.find? fun (dst, _) => moves.all fun (_, src) => src != dst with
    | some (dst, src) =>
      (plan.addOp (.copy src dst)).addMoves fuel (moves.filter (·.1 != dst))
    | none =>
      let saved := plan.buffers.size
      let buffer := { size := (plan.buffers[first]?.map (·.size)).getD 0 }
      { plan with buffers := plan.buffers.push buffer }.addOp (.copy first saved)
        |>.addMoves fuel (moves.map fun (dst, src) => (dst, if src == first then saved else src))

/-- The ops that leave `block`. Their targets name blocks until `Plan.ofProgram` has placed each. -/
private def Plan.addExit
    {DType : Type}
    [WgslScalar DType]
    (slots : Slots)
    (blocks : Array Block)
    (plan : Plan)
    (block : Nat)
  : Exit → Plan
  | .jump target args =>
    let start := blockStart blocks target
    let moves := args.toList.zipIdx.filterMap fun (arg, param) =>
      let move := (slots.ofStep[start + param]!, slots.ofStep[arg]!)
      if move.1 == move.2 then none else some move
    let plan := plan.addMoves (2 * moves.length) moves
    if target == block + 1 then plan else plan.addOp (.jump target)
  | .branch cond ifNonzero ifZero =>
    let plan := plan.addOp (.jumpIfZero slots.ofStep[cond]! (WgslScalar.nonzeroMask DType) ifZero)
    if ifNonzero == block + 1 then plan else plan.addOp (.jump ifNonzero)

/-- A contiguous buffer holding `view`: its step's, or one more that a kernel copies it into. -/
private def Plan.addOutput
    {DType : Type}
    [WgslScalar DType]
    {shape : Shape}
    (slots : Slots)
    (plan : Plan)
    (view : View shape)
  : Except String Plan := do
  let slotOf (b : BufferId) := slots.ofStep[b]!
  if view.contiguous then
    pure { plan with outputs := plan.outputs.push (slotOf view.buffer) }
  else
    let copy : Step (fun _ => Empty) DType := mkStep (.elementwise #[.load view])
    let output := plan.buffers.size
    let buffer := { size := WgslScalar.bufferBytes DType copy.numel }
    let plan :=
      { plan with buffers := plan.buffers.push buffer, outputs := plan.outputs.push output }
    match ← Kernel.ofOp copy.numel copy.strides copy.op none with
    | some kernel => pure (plan.addDispatch slotOf output kernel)
    | none => pure plan

private def Op.retarget (opOfBlock : Array Nat) : Op → Op
  | .jump target => .jump opOfBlock[target]!
  | .jumpIfZero cond mask target => .jumpIfZero cond mask opOfBlock[target]!
  | op => op

def Plan.ofProgram
    {DType : Type}
    [WgslScalar DType]
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program DType I O)
  : Except String Plan := do
  let slots := program.slots
  let buffers := slots.numels.map fun numel => { size := WgslScalar.bufferBytes DType numel }
  let init : Plan × Array Nat := ({ buffers }, #[])
  let (plan, opOfBlock) ← (List.range (program.blocks.size + 1)).foldlM (init := init)
    fun (plan, opOfBlock) block => do
      let opOfBlock := opOfBlock.push plan.ops.size
      let plan ← (program.blockSteps block).foldlM (init := plan) fun plan (step, id) =>
        plan.addStep slots step id
      match program.blocks[block]? with
      | some found =>
        pure (plan.addExit (DType := DType) slots program.blocks block found.exit, opOfBlock)
      | none => pure (plan, opOfBlock)
  let plan := { plan with ops := plan.ops.map (·.retarget opOfBlock) }
  let outputs : List ((shape : Shape) × View shape) :=
    PyTree.toList (fun shape view => ⟨shape, view⟩) program.outputs
  outputs.foldlM (fun plan output => plan.addOutput (DType := DType) slots output.2) plan

--
-- JSON
--

private def planVersion : Nat := 2

private instance : Lean.ToJson ByteArray where
  toJson bytes := Lean.toJson (bytes.data.map (·.toNat))

deriving instance Lean.ToJson for Workgroups, Op, BufferPlan, Plan

def Plan.toJson (plan : Plan) : String :=
  ((Lean.toJson plan).setObjVal! "version" (Lean.toJson planVersion)).compress

end Glean.Lower

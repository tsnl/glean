import Glean.Lower.IR

namespace Glean.Lower

--
-- Liveness
--

private def mark (set : Array Bool) (b : BufferId) : Array Bool :=
  set.setIfInBounds b true

/-- The buffers live before `step`, which makes buffer `id`, given those live after it. -/
private def liveBefore
    {In : DType → Shape → Type}
    (id : BufferId)
    (step : Step In)
    (after : Array Bool)
  : Array Bool :=
  step.op.loadBuffers.foldl mark (after.setIfInBounds id false)

/--
The buffers live after the last step of a block: those its exit reads, and those the blocks it
can go to start with, which `liveIns` gives.
-/
private def Program.liveAtEnd
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
    (liveIns : Array (Array Bool))
    (index : Nat)
    (block : Block)
  : Array Bool :=
  let onward := (block.exit.targets index).foldl
    (init := Array.replicate program.steps.size false) fun live target =>
      live.zipWith (· || ·) (liveIns.getD target #[])
  (program.exitBuffers block.exit).foldl mark onward

/-- The buffers live as a block starts, before a jump to it assigns its parameters. -/
private def Program.liveIn
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
    (liveIns : Array (Array Bool))
    (index : Nat)
    (block : Block)
  : Array Bool :=
  (program.blockSteps index).foldr (init := program.liveAtEnd liveIns index block)
    fun (step, id) live => liveBefore id step live

/--
Sweep until nothing changes. A sweep that changes anything adds a buffer to some block, so `fuel`
need be no more than one sweep for each buffer of each block, and one to see nothing change.
-/
private def settle
    (sweep : Array (Array Bool) → Array (Array Bool))
  : Nat → Array (Array Bool) → Array (Array Bool)
  | 0, liveIns => liveIns
  | fuel + 1, liveIns =>
    let swept := sweep liveIns
    if swept == liveIns then liveIns else settle sweep fuel swept

/-- The buffers live as each block starts: the least fixpoint, which a loop's jump back needs. -/
private def Program.liveIns
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
  : Array (Array Bool) :=
  let sweep (liveIns : Array (Array Bool)) :=
    program.blocks.zipIdx.foldr (init := liveIns) fun (block, index) liveIns =>
      liveIns.setIfInBounds index (program.liveIn liveIns index block)
  let numSteps := program.steps.size
  settle sweep (program.blocks.size * numSteps + 1)
    (Array.replicate program.blocks.size (Array.replicate numSteps false))

--
-- Slots
--

/-- The buffer each step's value is in, and the bytes of each buffer. -/
structure Slots where
  ofStep : Array Nat
  bytes : Array Nat

private structure Assignment where
  /-- The slot of each step placed so far. -/
  slotOf : Array (Option Nat)
  bytes : Array Nat := #[]
  /-- Slots of literals, which a plan uploads once: nothing else is ever placed there. -/
  literal : Array Bool := #[]
  /-- Slots a block parameter is in: only a value that becomes the parameter may take one. -/
  home : Array Bool := #[]

private def Assignment.slot (a : Assignment) (b : BufferId) : Option Nat :=
  a.slotOf[b]?.join

private def Assignment.place (a : Assignment) (b : BufferId) (slot : Nat) : Assignment :=
  { a with slotOf := a.slotOf.setIfInBounds b (some slot) }

private def Assignment.placeNew
    (a : Assignment)
    (b : BufferId)
    (bytes : Nat)
    (literal home : Bool)
  : Assignment where
  slotOf := a.slotOf.setIfInBounds b (some a.bytes.size)
  bytes := a.bytes.push bytes
  literal := a.literal.push literal
  home := a.home.push home

/-- The slots that cannot be written while `live` is: those of its buffers, and literals'. -/
private def Assignment.taken (a : Assignment) (live : Array Bool) : Array Bool :=
  (live.zip a.slotOf).foldl (init := a.literal) fun taken (isLive, slot) =>
    match isLive, slot with
    | true, some slot => taken.setIfInBounds slot true
    | _, _ => taken

/-- The block parameter each buffer is assigned to by a jump, for a buffer that is. -/
private def hints (numSteps : Nat) (blocks : Array Block) : Array (Option BufferId) :=
  blocks.foldl (init := Array.replicate numSteps none) fun hints block =>
    match block.exit with
    | .jump target args =>
      let start := blockStart blocks target
      args.zipIdx.foldl (init := hints) fun hints (arg, param) =>
        if (hints.getD arg none).isSome then hints
        else hints.setIfInBounds arg (some (start + param))
    | _ => hints

private def Step.bytes {In : DType → Shape → Type} (step : Step In) : Nat :=
  step.dtype.bufferBytes step.numel

/--
Place the value of `step`, given the buffers live after it. In order of preference it goes where
the block parameter it is assigned to is, replaces an operand that dies here, or takes a slot
whose value is dead.
-/
private def Assignment.placeStep
    {In : DType → Shape → Type}
    (a : Assignment)
    (steps : Array (Step In))
    (hints : Array (Option BufferId))
    (id : BufferId)
    (step : Step In)
    (after : Array Bool)
  : Assignment :=
  match step.op with
  | .param => a
  | .input _ => a.placeNew id step.bytes false false
  | .literal _ => a.placeNew id step.bytes true false
  | op =>
    -- An operand the kernel reads anywhere but at the element it is writing outlasts the kernel,
    -- as does one of another dtype, which the kernel cannot read through its output.
    let readElsewhere := op.loadBuffers.filter fun b =>
      !op.updatesInPlace b || (steps[b]?.map (·.dtype)) != some step.dtype
    let outlasting := a.taken (after.setIfInBounds id false)
    let taken := (readElsewhere.filterMap a.slot).foldl mark outlasting
    let fits (slot : Nat) := !taken[slot]! && a.bytes[slot]! == step.bytes
    let hinted := ((hints.getD id none).bind a.slot).filter fits
    let inPlace := (op.loadBuffers.filterMap a.slot).find? fits
    let free := (List.range a.bytes.size).find? fun slot => fits slot && !a.home[slot]!
    match hinted <|> inPlace <|> free with
    | some slot => a.place id slot
    | none => a.placeNew id step.bytes false false

/--
Place the parameters of the block `exit` jumps to, unless an earlier jump to it has. A parameter
takes the slot of its argument when nothing reads the argument afterwards, so that the jump copies
nothing; any other jump to the block copies what differs.
-/
private def Assignment.placeParams
    {In : DType → Shape → Type}
    (a : Assignment)
    (steps : Array (Step In))
    (blocks : Array Block)
    (liveIns : Array (Array Bool))
  : Exit → Assignment
  | .jumpIfZero .. | .done => a
  | .jump target args =>
    let start := blockStart blocks target
    let params := (List.range args.size).map (start + ·)
    args.zipIdx.foldl (init := a) fun a (arg, index) =>
      let param := start + index
      if (a.slot param).isSome then a else
      -- The parameters placed so far are live in the block, as are the buffers it starts with.
      let taken := a.taken (params.foldl mark (liveIns.getD target #[]))
      match (a.slot arg).filter (!taken[·]!) with
      | some slot => { a.place param slot with home := a.home.setIfInBounds slot true }
      | none => a.placeNew param ((steps[param]?.map (·.bytes)).getD 4) false true

/--
A buffer for each step of `program`, shared by values that are never live at once.

Values are immutable, so a buffer is written again only once nothing reads what it held: by a
kernel that updates a dying operand of its dtype in place, or by a later value of the same size
in bytes. Liveness is the static count of references, which a loop's jump back keeps for all it
reads on its next iteration. An input is overwritten once it is dead, since the host writes each
before every run; a literal, uploaded once, never is.
-/
def Program.slots
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
  : Slots :=
  let liveIns := program.liveIns
  let hints := hints program.steps.size program.blocks
  let init : Assignment := { slotOf := Array.replicate program.steps.size none }
  let placed := program.blocks.zipIdx.foldl (init := init) fun a (block, index) =>
    let steps := program.blockSteps index
    let (_, afters) := steps.foldr (init := (program.liveAtEnd liveIns index block, []))
      fun (step, id) (live, afters) => (liveBefore id step live, live :: afters)
    let a := (steps.toList.zip afters).foldl (init := a) fun a ((step, id), after) =>
      a.placeStep program.steps hints id step after
    a.placeParams program.steps program.blocks liveIns block.exit
  { ofStep := placed.slotOf.map (·.getD 0), bytes := placed.bytes }

end Glean.Lower

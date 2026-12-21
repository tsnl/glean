import Glean.Lower.IR

namespace Glean.Lower

--
-- Liveness
--

private def mark (set : Array Bool) (b : BufferId) : Array Bool :=
  set.setIfInBounds b true

/-- The buffers live before `step`, given those live after it. -/
private def liveBefore {In : DType → Shape → Type} (step : Step In) (after : Array Bool)
  : Array Bool :=
  step.loadBuffers.foldl mark (step.made.foldl (·.setIfInBounds · false) after)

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
    (init := Array.replicate program.buffers.size false) fun live target =>
      live.zipWith (· || ·) (liveIns.getD target #[])
  (program.exitBuffers block.exit).foldl mark onward

/-- The buffers live as a jump to a block starts it, which assigns its parameters. -/
private def Program.liveIn
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
    (liveIns : Array (Array Bool))
    (index : Nat)
    (block : Block)
  : Array Bool :=
  let live := (program.blockSteps index).foldr liveBefore (program.liveAtEnd liveIns index block)
  block.params.foldl (·.setIfInBounds · false) live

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
  let numBuffers := program.buffers.size
  settle sweep (program.blocks.size * numBuffers + 1)
    (Array.replicate program.blocks.size (Array.replicate numBuffers false))

--
-- Slots
--

/-- The slot each buffer is in, but a literal's, and the bytes of each slot. -/
structure Slots where
  ofBuffer : Array Nat
  bytes : Array Nat

private structure Assignment where
  /-- The slot of each buffer placed so far. -/
  slotOf : Array (Option Nat)
  bytes : Array Nat := #[]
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
    (home : Bool)
  : Assignment where
  slotOf := a.slotOf.setIfInBounds b (some a.bytes.size)
  bytes := a.bytes.push bytes
  home := a.home.push home

/-- The slots that cannot be written while `live` is: those of its buffers. -/
private def Assignment.taken (a : Assignment) (live : Array Bool) : Array Bool :=
  (live.zip a.slotOf).foldl (init := Array.replicate a.bytes.size false) fun taken (isLive, slot) =>
    match isLive, slot with
    | true, some slot => taken.setIfInBounds slot true
    | _, _ => taken

/-- The block parameter each buffer is assigned to by a jump, for a buffer that is. -/
private def hints (numBuffers : Nat) (blocks : Array Block) : Array (Option BufferId) :=
  blocks.foldl (init := Array.replicate numBuffers none) fun hints block =>
    match block.exit with
    | .jump target args =>
      (args.zip (paramsOf blocks target)).foldl (init := hints) fun hints (arg, param) =>
        if (hints.getD arg none).isSome then hints
        else hints.setIfInBounds arg (some param)
    | _ => hints

private def bytesOf (types : Array Ty) (buffer : BufferId) : Nat :=
  let ty := types.getD buffer (.tensor .f32 #[])
  ty.dtype.bufferBytes ty.shape.numel

private def dtypeOf (types : Array Ty) (buffer : BufferId) : DType :=
  (types.getD buffer (.tensor .f32 #[])).dtype

/--
Place `buffer`, which `step` writes, given the buffers live after it. In order of preference it goes
where the block parameter it is assigned to is, replaces an operand that dies here, or takes a slot
whose value is dead.
-/
private def Assignment.placeWrite
    {In : DType → Shape → Type}
    (a : Assignment)
    (types : Array Ty)
    (hints : Array (Option BufferId))
    (step : Step In)
    (after : Array Bool)
    (buffer : BufferId)
  : Assignment :=
  -- An operand the kernel reads anywhere but at the element it is writing outlasts the kernel,
  -- as does one of another dtype, which the kernel cannot read through the buffer it writes.
  let readElsewhere := step.loadBuffers.filter fun b =>
    !step.updatesInPlace b || dtypeOf types b != dtypeOf types buffer
  -- The other buffers the step writes are live after it, so none shares a slot with another.
  let outlasting := a.taken (step.made.foldl mark after)
  let taken := (readElsewhere.filterMap a.slot).foldl mark outlasting
  let fits (slot : Nat) := !taken[slot]! && a.bytes[slot]! == bytesOf types buffer
  let hinted := ((hints.getD buffer none).bind a.slot).filter fits
  let inPlace := (step.loadBuffers.filterMap a.slot).find? fits
  let free := (List.range a.bytes.size).find? fun slot => fits slot && !a.home[slot]!
  match hinted <|> inPlace <|> free with
  | some slot => a.place buffer slot
  | none => a.placeNew buffer (bytesOf types buffer) false

/--
Place the buffers `step` makes, given the buffers live after it: first those a jump assigns to a
parameter that has a slot, so that no other buffer of the step takes that slot.
-/
private def Assignment.placeStep
    {In : DType → Shape → Type}
    (a : Assignment)
    (types : Array Ty)
    (hints : Array (Option BufferId))
    (step : Step In)
    (after : Array Bool)
  : Assignment :=
  match step with
  | .literal .. => a
  | .input _ buffer => a.placeNew buffer (bytesOf types buffer) false
  | step =>
    let (assigned, rest) := step.made.partition fun buffer =>
      ((hints.getD buffer none).bind a.slot).isSome
    (assigned ++ rest).foldl (init := a) fun a buffer =>
      a.placeWrite types hints step after buffer

/--
Place the parameters of the block `exit` jumps to, unless an earlier jump to it has. A parameter
takes the slot of its argument when nothing reads the argument afterwards, so that the jump copies
nothing; any other jump to the block copies what differs.
-/
private def Assignment.placeParams
    (a : Assignment)
    (types : Array Ty)
    (blocks : Array Block)
    (liveIns : Array (Array Bool))
  : Exit → Assignment
  | .jumpIfZero .. | .done => a
  | .jump target args =>
    let params := paramsOf blocks target
    (args.zip params).foldl (init := a) fun a (arg, param) =>
      if (a.slot param).isSome then a else
      -- The parameters placed so far are live in the block, as are the buffers it starts with.
      let taken := a.taken (params.foldl mark (liveIns.getD target #[]))
      match (a.slot arg).filter (!taken[·]!) with
      | some slot => { a.place param slot with home := a.home.setIfInBounds slot true }
      | none => a.placeNew param (bytesOf types param) true

/--
A slot for each buffer of `program`, shared by buffers that are never live at once.

Values are immutable, so a buffer is written again only once nothing reads what it held: by a
kernel that updates a dying operand of its dtype in place, or by a later value of the same size
in bytes. Liveness is the static count of references, which a loop's jump back keeps for all it
reads on its next iteration. An input is overwritten once it is dead, since the host writes each
before every run. A literal has no buffer: it is a constant of the plan, which nothing writes.
-/
def Program.slots
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
  : Slots :=
  let liveIns := program.liveIns
  let types := program.buffers
  let hints := hints types.size program.blocks
  let init : Assignment := { slotOf := Array.replicate types.size none }
  let placed := program.blocks.zipIdx.foldl (init := init) fun a (block, index) =>
    let steps := program.blockSteps index
    let (_, afters) := steps.foldr (init := (program.liveAtEnd liveIns index block, []))
      fun step (live, afters) => (liveBefore step live, live :: afters)
    let a := (steps.toList.zip afters).foldl (init := a) fun a (step, after) =>
      a.placeStep types hints step after
    a.placeParams types program.blocks liveIns block.exit
  { ofBuffer := placed.slotOf.map (·.getD 0), bytes := placed.bytes }

end Glean.Lower

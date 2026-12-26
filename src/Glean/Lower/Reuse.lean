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
For each block, where the innermost thunk that it is in ends, which no two do at one block: the
program itself ends after the last.
-/
private def thunkEnds (blocks : Array Block) : Array Nat :=
  let (_, ends) := blocks.zipIdx.foldl (init := ([blocks.size], #[]))
    fun (around, ends) (block, index) =>
      let around := around.dropWhile (· == index)
      let ends := ends.push (around.headD blocks.size)
      match block.exit with
      | .defer target => (target :: around, ends)
      | _ => (around, ends)
  ends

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
  let ends := thunkEnds program.blocks
  -- A thunk ends before any that demands it, so only a jump back is to a block not yet swept.
  let order := program.blocks.zipIdx.toList.mergeSort fun (_, a) (_, b) =>
    ends[a]! < ends[b]! || ends[a]! == ends[b]! && a ≥ b
  let sweep (liveIns : Array (Array Bool)) :=
    order.foldl (init := liveIns) fun liveIns (block, index) =>
      liveIns.setIfInBounds index (program.liveIn liveIns index block)
  let numBuffers := program.buffers.size
  settle sweep (program.blocks.size * numBuffers + 1)
    (Array.replicate program.blocks.size (Array.replicate numBuffers false))

--
-- Slots
--

/--
The slot each buffer is in, but a literal's, and the bytes of each slot: those of the largest
buffer in it. The slot of an input, of an output, of a block parameter and of what a jump assigns
to one is exactly as large as that buffer.
-/
structure Slots where
  ofBuffer : Array Nat
  bytes : Array Nat

private structure Assignment where
  /-- The slot of each buffer placed so far. -/
  slotOf : Array (Option Nat)
  /-- The thunk whose blocks are being placed, by its end. -/
  thunk : Nat := 0
  bytes : Array Nat := #[]
  /--
  The thunk that alone writes each slot. A thunk can run while anything placed after it is live, so
  it shares no slot with what is not in it.
  -/
  owner : Array Nat := #[]
  /-- Slots a block parameter is in: only a value that becomes the parameter may take one. -/
  home : Array Bool := #[]
  /-- Slots that are exactly the size of a buffer in them, and so never grow. -/
  exact : Array Bool := #[]

private def Assignment.slot (a : Assignment) (b : BufferId) : Option Nat :=
  a.slotOf[b]?.join

/-- Put `b`, of `bytes`, in `slot`, which grows to hold it. -/
private def Assignment.place
    (a : Assignment)
    (b : BufferId)
    (slot bytes : Nat)
    (exact : Bool)
  : Assignment :=
  { a with
    slotOf := a.slotOf.setIfInBounds b (some slot)
    bytes := a.bytes.modify slot (max bytes)
    exact := a.exact.modify slot (· || exact) }

private def Assignment.placeNew
    (a : Assignment)
    (b : BufferId)
    (bytes : Nat)
    (home exact : Bool)
  : Assignment where
  slotOf := a.slotOf.setIfInBounds b (some a.bytes.size)
  thunk := a.thunk
  bytes := a.bytes.push bytes
  owner := a.owner.push a.thunk
  home := a.home.push home
  exact := a.exact.push exact

/--
Whether `slot` can hold a buffer of `bytes`. One that needs a slot of exactly its size, as `exact`
says, fits only such a slot; any other fits where there is room, or where the slot can grow.
-/
private def Assignment.holds (a : Assignment) (slot bytes : Nat) (exact : Bool) : Bool :=
  a.owner[slot]! == a.thunk &&
    if exact then a.bytes[slot]! == bytes else bytes ≤ a.bytes[slot]! || !a.exact[slot]!

private def least (key : Nat → Nat) : List Nat → Option Nat
  | [] => none
  | first :: rest =>
    some (rest.foldl (fun best slot => if key slot < key best then slot else best) first)

/--
The slot of `slots` that a buffer of `bytes` wastes least in: the smallest with room for it, or
else the largest, which grows the least.
-/
private def Assignment.bestFit (a : Assignment) (slots : List Nat) (bytes : Nat) : Option Nat :=
  let (roomy, tight) := slots.partition (bytes ≤ a.bytes[·]!)
  least (a.bytes[·]!) roomy <|> least (bytes - a.bytes[·]!) tight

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

private def elemBytesOf (types : Array Ty) (buffer : BufferId) : Nat :=
  (types.getD buffer (.tensor .f32 #[])).dtype.elemBytes

/-- What placing a program's buffers reads of it, which no placement changes. -/
private structure Facts where
  types : Array Ty
  hints : Array (Option BufferId)
  /--
  The buffers that need a slot of exactly their size: an output, which the caller reads or
  supplies a buffer for, and what a jump assigns to a parameter, whose slot the parameter takes.
  -/
  exact : Array Bool

/--
Place `buffer`, which `step` writes, given the buffers live after it. In order of preference it goes
where the block parameter it is assigned to is, replaces an operand that dies here, or takes the
slot it wastes least in of those whose value is dead.
-/
private def Assignment.placeWrite
    {In : DType → Shape → Type}
    (a : Assignment)
    (facts : Facts)
    (step : Step In)
    (after : Array Bool)
    (buffer : BufferId)
  : Assignment :=
  let bytes := bytesOf facts.types buffer
  let exact := facts.exact.getD buffer false
  -- An operand the kernel reads anywhere but at the element it is writing outlasts the kernel,
  -- as does one whose elements are another size, which no binding reads and writes both of.
  let readElsewhere := step.loadBuffers.filter fun b =>
    !step.updatesInPlace b || elemBytesOf facts.types b != elemBytesOf facts.types buffer
  -- The other buffers the step writes are live after it, so none shares a slot with another.
  let outlasting := a.taken (step.made.foldl mark after)
  let taken := (readElsewhere.filterMap a.slot).foldl mark outlasting
  let free (slot : Nat) := !taken[slot]! && a.holds slot bytes exact
  let hinted := ((facts.hints.getD buffer none).bind a.slot).filter free
  let inPlace := (step.loadBuffers.filterMap a.slot).find? free
  let spare := (List.range a.bytes.size).filter fun slot => free slot && !a.home[slot]!
  match hinted <|> inPlace <|> a.bestFit spare bytes with
  | some slot => a.place buffer slot bytes exact
  | none => a.placeNew buffer bytes false exact

/--
Place the buffers `step` makes, given the buffers live after it: first those a jump assigns to a
parameter that has a slot, so that no other buffer of the step takes that slot.
-/
private def Assignment.placeStep
    {In : DType → Shape → Type}
    (a : Assignment)
    (facts : Facts)
    (step : Step In)
    (after : Array Bool)
  : Assignment :=
  match step with
  | .literal .. => a
  | .input _ buffer => a.placeNew buffer (bytesOf facts.types buffer) false true
  | step =>
    let (assigned, rest) := step.made.partition fun buffer =>
      ((facts.hints.getD buffer none).bind a.slot).isSome
    (assigned ++ rest).foldl (init := a) fun a buffer =>
      a.placeWrite facts step after buffer

/--
Place the parameters of the block `exit` jumps to, unless an earlier jump to it has. A parameter
takes the slot of its argument when that is its size and nothing reads the argument afterwards,
so that the jump copies nothing; any other jump to the block copies what differs.
-/
private def Assignment.placeParams
    (a : Assignment)
    (facts : Facts)
    (blocks : Array Block)
    (liveIns : Array (Array Bool))
  : Exit → Assignment
  | .jumpIfZero .. | .defer _ | .demand _ | .resume _ | .done => a
  | .jump target args =>
    let params := paramsOf blocks target
    (args.zip params).foldl (init := a) fun a (arg, param) =>
      if (a.slot param).isSome then a else
      -- The parameters placed so far are live in the block, as are the buffers it starts with.
      let taken := a.taken (params.foldl mark (liveIns.getD target #[]))
      let bytes := bytesOf facts.types param
      match (a.slot arg).filter fun slot => !taken[slot]! && a.holds slot bytes true with
      | some slot => { a.place param slot bytes true with home := a.home.setIfInBounds slot true }
      | none => a.placeNew param bytes true true

/--
A slot for each buffer of `program`, shared by buffers that are never live at once.

Values are immutable, so a buffer is written again only once nothing reads what it held: by a
kernel that updates a dying operand in place, whose elements are as wide, or by a later value,
which takes the dead slot it wastes least in. Liveness is the static count of references, which a
loop's jump back keeps for all it reads on its next iteration. An input is overwritten once it is
dead, since the runtime fills each before every run. A literal has no buffer: it is a constant of
the plan, which nothing writes.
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
  let exact := (program.exitBuffers .done).foldl mark (hints.map (·.isSome))
  let facts : Facts := { types, hints, exact }
  let ends := thunkEnds program.blocks
  let init : Assignment := { slotOf := Array.replicate types.size none }
  let placed := program.blocks.zipIdx.foldl (init := init) fun a (block, index) =>
    let a := { a with thunk := ends[index]! }
    let steps := program.blockSteps index
    let (_, afters) := steps.foldr (init := (program.liveAtEnd liveIns index block, []))
      fun step (live, afters) => (liveBefore step live, live :: afters)
    let a := (steps.toList.zip afters).foldl (init := a) fun a (step, after) =>
      a.placeStep facts step after
    a.placeParams facts program.blocks liveIns block.exit
  { ofBuffer := placed.slotOf.map (·.getD 0), bytes := placed.bytes }

end Glean.Lower

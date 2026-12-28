import Glean.Lower.IR

namespace Glean.Lower

abbrev BufferId := Nat

/--
The buffer of each value that has one, and the bytes of each buffer: those of the largest value that
it ever holds. That of an input or of an output is exactly as large as that value, so that the
caller's own buffer can stand in for it.
-/
structure Storage where
  ofValue : Array (Option BufferId)
  bytes : Array Nat

/-- The last kernel that reads each value, by number, or one past them all if the caller does. -/
private def lastReads (program : Program) : Array Nat :=
  let read (last : Array Nat) (value : ValueId) (number : Nat) := last.setIfInBounds value number
  let last := program.kernels.zipIdx.foldl (init := Array.replicate program.types.size 0)
    fun last (kernel, number) => kernel.reads.foldl (read · ·.1 number) last
  program.outputs.foldl (read · · program.kernels.size) last

/-- A buffer, as values are put in it one after another. -/
private structure Shared where
  bytes : Nat
  /-- Whether it is exactly the size of a value in it, and so never grows. -/
  exact : Bool
  /-- The last kernel that reads what it holds. -/
  lastRead : Nat
deriving Inhabited

private structure Placed where
  ofValue : Array (Option BufferId)
  buffers : Array Shared := #[]

/-- Put `value`, which needs what `needed` has, in `buffer`, which may grow, or in a new one. -/
private def Placed.put (placed : Placed) (value : ValueId) (needed : Shared)
  : Option BufferId → Placed
  | some buffer =>
    { ofValue := placed.ofValue.setIfInBounds value (some buffer)
      buffers := placed.buffers.modify buffer fun { bytes, exact, .. } =>
        { needed with bytes := max bytes needed.bytes, exact := exact || needed.exact } }
  | none =>
    { ofValue := placed.ofValue.setIfInBounds value (some placed.buffers.size)
      buffers := placed.buffers.push needed }

/--
Place what kernel `number` keeps by `write`, which needs what `needed` has, and which a thread
writes where `written` says. In order of preference it replaces what the kernel reads and nothing
does later, or takes the buffer that it wastes least in of those whose value is dead: the smallest
with room for it, or else the largest, which grows the least.
-/
private def Placed.place
    (program : Program)
    (needed : ValueId → Shared)
    (placed : Placed)
    (number : Nat)
    (kernel : Kernel)
    (made : Write × Reach)
  : Placed :=
  let (write, written) := made
  let { bytes, exact, .. } := needed write.value
  let buffer (id : BufferId) := placed.buffers[id]!
  -- If the size has to be exact, only a buffer of just that does. Any other fits where there is
  -- room, or where the buffer can grow.
  let bytesOf (id : BufferId) := (buffer id).bytes
  let fits (id : BufferId) :=
    if exact then bytesOf id == bytes else bytes ≤ bytesOf id || !(buffer id).exact
  -- A thread that writes at its own place alone can write over what it reads there alone, if the
  -- elements are as wide, as no binding reads and writes elements of two widths. A walk does not
  -- write over what it reads: one that did took five times as long on an NVIDIA device.
  let elemBytes (value : ValueId) := (program.typeOf value).dtype.elemBytes
  let replaced (value : ValueId) (read : Reach) : Option BufferId := do
    guard (write.target matches .here && read == .here && written == .here)
    guard (elemBytes value == elemBytes write.value)
    let id ← placed.ofValue[value]!
    guard ((buffer id).lastRead == number && fits id)
    some id
  let dead := (List.range placed.buffers.size).filter fun id =>
    (buffer id).lastRead < number && fits id
  let (roomy, tight) := dead.partition (bytes ≤ bytesOf ·)
  let inPlace := kernel.reads.findSome? fun (value, reach) => replaced value reach
  placed.put write.value (needed write.value)
    (inPlace <|> roomy.minOn? bytesOf <|> tight.maxOn? bytesOf)

/--
A buffer for each value of `program` that a kernel reads or writes, shared by values that are never
live at once.

Values are immutable, so a buffer is written again only once nothing reads what it held: by a kernel
that updates a dying value in place, whose elements are as wide, or by a later value, which takes
the dead buffer that it wastes least in. An input is overwritten once it is dead, since the runtime
fills each before every run.
-/
def Program.storage (program : Program) : Storage :=
  let last := lastReads program
  let needed (value : ValueId) : Shared :=
    let { dtype, shape } := program.typeOf value
    { bytes := dtype.bufferBytes shape.numel
      exact := program.outputs.contains value
      lastRead := last[value]! }
  let start : Placed := { ofValue := Array.replicate program.types.size none }
  let start := program.inputs.foldl (init := start) fun placed (_, value) =>
    placed.put value { needed value with exact := true } none
  let placed := program.kernels.zipIdx.foldl (init := start) fun placed (kernel, number) =>
    kernel.makes.foldl (Placed.place program needed · number kernel ·) placed
  { ofValue := placed.ofValue, bytes := placed.buffers.map (·.bytes) }

end Glean.Lower

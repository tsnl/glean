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

--
-- Liveness
--

private def mark (set : Array Bool) (value : ValueId) : Array Bool :=
  set.setIfInBounds value true

/-- The values live before `kernel`, given those live after it. -/
private def liveBefore (kernel : Kernel) (after : Array Bool) : Array Bool :=
  let before := kernel.writes.foldl (fun live write => live.setIfInBounds write.value false) after
  kernel.reads.foldl (fun live (value, _) => mark live value) before

--
-- Placing values
--

private structure Assignment where
  /-- The buffer of each value placed so far. -/
  ofValue : Array (Option BufferId)
  bytes : Array Nat := #[]
  /-- Buffers that are exactly the size of a value in them, and so never grow. -/
  exact : Array Bool := #[]

private def Assignment.buffer (a : Assignment) (value : ValueId) : Option BufferId :=
  a.ofValue[value]?.join

/-- Put `value`, of `bytes`, in `buffer`, which grows to hold it, or in a new one. -/
private def Assignment.place
    (a : Assignment)
    (value : ValueId)
    (bytes : Nat)
    (exact : Bool)
  : Option BufferId → Assignment
  | some buffer =>
    { ofValue := a.ofValue.setIfInBounds value (some buffer)
      bytes := a.bytes.modify buffer (max bytes)
      exact := a.exact.modify buffer (· || exact) }
  | none =>
    { ofValue := a.ofValue.setIfInBounds value (some a.bytes.size)
      bytes := a.bytes.push bytes
      exact := a.exact.push exact }

/--
Whether `buffer` can hold a value of `bytes`. If `exact`, that needs a buffer of just its size. Any
other fits where there is room, or where the buffer can grow.
-/
private def Assignment.holds (a : Assignment) (buffer bytes : Nat) (exact : Bool) : Bool :=
  if exact then a.bytes[buffer]! == bytes else bytes ≤ a.bytes[buffer]! || !a.exact[buffer]!

private def least (key : Nat → Nat) : List Nat → Option Nat
  | [] => none
  | first :: rest =>
    some (rest.foldl (fun best next => if key next < key best then next else best) first)

/--
The one of `buffers` that a value of `bytes` wastes least in: the smallest with room for it, or else
the largest, which grows the least.
-/
private def Assignment.bestFit (a : Assignment) (buffers : List BufferId) (bytes : Nat)
  : Option BufferId :=
  let (roomy, tight) := buffers.partition (bytes ≤ a.bytes[·]!)
  least (a.bytes[·]!) roomy <|> least (bytes - a.bytes[·]!) tight

/-- The buffers that cannot be written while `live` is: those of its values. -/
private def Assignment.taken (a : Assignment) (live : Array Bool) : Array Bool :=
  let none_ := Array.replicate a.bytes.size false
  (live.zip a.ofValue).foldl (init := none_) fun taken (isLive, buffer) =>
    match isLive, buffer with
    | true, some buffer => taken.setIfInBounds buffer true
    | _, _ => taken

private def typeOf (program : Program) (value : ValueId) : Ty :=
  program.types.getD value (.tensor .f32 #[])

private def bytesOf (program : Program) (value : ValueId) : Nat :=
  let type := typeOf program value
  type.dtype.bufferBytes type.shape.numel

/--
Place what `write` keeps, given the values live after `kernel`. In order of preference it replaces
one that `kernel` reads and nothing does later, or takes the buffer that it wastes least in of those
whose value is dead.
-/
private def Assignment.placeWrite
    (a : Assignment)
    (program : Program)
    (kernel : Kernel)
    (after : Array Bool)
    (write : Write)
  : Assignment :=
  let bytes := bytesOf program write.value
  let exact := program.outputs.contains write.value
  let elemBytes (value : ValueId) := (typeOf program value).dtype.elemBytes
  -- What the kernel reads outlasts it if it reads that anywhere but where it is writing, or if the
  -- elements are another size, which no binding reads and writes both of. All that it reads does,
  -- if it puts this value elsewhere than it computes it.
  let outlasts (value : ValueId) : Bool :=
    !(write.target matches .here) || kernel.reads.lookup value != some .here ||
      elemBytes value != elemBytes write.value
  let reads := kernel.reads.map (·.1)
  -- The other values that the kernel keeps are live after it, so none shares a buffer with another.
  let live := kernel.writes.foldl (fun live write => mark live write.value) after
  let taken := a.taken ((reads.filter outlasts).foldl mark live)
  let free (buffer : BufferId) := !taken[buffer]! && a.holds buffer bytes exact
  let inPlace := (reads.filterMap a.buffer).find? free
  let spare := (List.range a.bytes.size).filter free
  a.place write.value bytes exact (inPlace <|> a.bestFit spare bytes)

/--
A buffer for each value of `program` that a kernel reads or writes, shared by values that are never
live at once.

Values are immutable, so a buffer is written again only once nothing reads what it held: by a kernel
that updates a dying value in place, whose elements are as wide, or by a later value, which takes
the dead buffer that it wastes least in. An input is overwritten once it is dead, since the runtime
fills each before every run.
-/
def Program.storage (program : Program) : Storage :=
  let start := program.inputs.foldl
    (init := ({ ofValue := Array.replicate program.types.size none } : Assignment))
    fun a (_, value) => a.place value (bytesOf program value) true none
  let live := program.outputs.foldl mark (Array.replicate program.types.size false)
  let (_, afters) := program.kernels.foldr (init := (live, [])) fun kernel (live, afters) =>
    (liveBefore kernel live, live :: afters)
  let placed := (program.kernels.toList.zip afters).foldl (init := start) fun a (kernel, after) =>
    kernel.writes.foldl (fun a write => a.placeWrite program kernel after write) a
  { ofValue := placed.ofValue, bytes := placed.bytes }

end Glean.Lower

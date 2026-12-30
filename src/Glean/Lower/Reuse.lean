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

/--
A value that needs a buffer from when it is made until it is last read. The caller gives the inputs
at time 0, kernel `n` runs at `n + 1`, and the caller takes the outputs after the last.
-/
private structure Stored where
  value : ValueId
  bytes : Nat
  /-- Whether its buffer has to be exactly as large as it is. -/
  exact : Bool
  made : Nat
  lastRead : Nat

private def Program.stored (program : Program) : Array Stored :=
  let read (last : Array Nat) (value : ValueId) (time : Nat) := last.modify value (max time)
  let unread := Array.replicate program.types.size 0
  let last := program.kernels.zipIdx.foldl (init := unread) fun last (kernel, number) =>
    kernel.reads.foldl (read · ·.1 (number + 1)) last
  let last := program.outputs.foldl (read · · (program.kernels.size + 1)) last
  let stored (made : Nat) (value : ValueId) : Stored :=
    { value, bytes := program.bytesOf value, exact := made == 0 || program.outputs.contains value
      made, lastRead := max made last[value]! }
  program.inputs.map (stored 0 ·.2) ++ program.kernels.zipIdx.flatMap fun (kernel, number) =>
    kernel.writes.map (stored (number + 1) ·.value)

/--
Whether the kernel that makes `later` can write it over `earlier`, which nothing reads after that. A
thread that writes at its own place alone can write over what it reads there alone, if the elements
are as wide, as no binding reads and writes elements of two widths.
-/
private def Program.replaces (program : Program) (later earlier : Stored) : Bool :=
  let elemBytes (stored : Stored) := (program.typeOf stored.value).dtype.elemBytes
  earlier.made < later.made && earlier.lastRead == later.made
    && elemBytes earlier == elemBytes later
    && program.kernels[later.made - 1]?.any fun kernel =>
      kernel.reads.contains (earlier.value, .here)
        && kernel.writes.any fun write => write.value == later.value && write.target matches .here

/-- Whether `a` and `b` cannot have one buffer, as both are needed at once. -/
private def Program.clash (program : Program) (a b : Stored) : Bool :=
  a.made ≤ b.lastRead && b.made ≤ a.lastRead && !program.replaces a b && !program.replaces b a

/--
A buffer for each value of `program` that a kernel reads or writes, shared by values that are not
needed at once. The largest values get theirs first, so a buffer is as large as the first in it, and
each goes in the smallest that is free for as long as it is needed.

Values are immutable, so a buffer is written again only once nothing reads what it held, or by a
kernel that updates a dying value in place. An input is overwritten once it is dead, since the
runtime fills each before every run.
-/
def Program.storage (program : Program) : Storage :=
  let largestFirst := program.stored.toList.mergeSort (·.bytes ≥ ·.bytes)
  let buffers : Array (Nat × List Stored) := largestFirst.foldl (init := #[]) fun buffers next =>
    let free (id : BufferId) :=
      let (bytes, held) := buffers[id]!
      (bytes == next.bytes || !next.exact) && !held.any (program.clash next)
    match (List.range buffers.size).reverse.find? free with
    | some id => buffers.modify id fun (bytes, held) => (bytes, next :: held)
    | none => buffers.push (next.bytes, [next])
  let ofValue := buffers.zipIdx.foldl (init := Array.replicate program.types.size none)
    fun ofValue ((_, held), id) => held.foldl (·.set! ·.value (some id)) ofValue
  { ofValue, bytes := buffers.map (·.1) }

end Glean.Lower

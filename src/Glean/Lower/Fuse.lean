import Glean.Lower.IR

namespace Glean.Lower

/-!
Which kernels of a program are better as one, in two parts:

- A map that is read only in place, so where a kernel computes, is computed there. That is always so
  if one kernel has all of its readers, unless that would bind more buffers than it may. If several
  do, each computes the map for itself, as long as it loads one value at most: to load that is no
  more work than to load what the map makes of it.
- What is left fuses by ordered typed fusion (Kennedy and McKinley, "Typed Fusion with Applications
  to Parallel and Sequential Code Generation", 1993; `docs/typed-fusion.html` explains it). Kernels
  of one type may fuse. The types are ranked, and each gets one greedy pass, which gives it the
  fewest kernels that the passes before it leave possible, if none reaches its limit of buffers or
  of one loop.

What a kernel makes and reads itself, at the place it is at, is a local, and it computes no local
twice. It writes a value only if another kernel reads it or the caller takes it, before each step of
this and after, so nothing else ever gets a buffer.
-/

--
-- One kernel of two
--

/-- How many buffers a kernel may bind: WebGPU's default limit for one shader stage. -/
private def maxBindings : Nat := 8

private def Kernel.fits (kernel : Kernel) : Bool :=
  kernel.reads.length + kernel.makes.size ≤ maxBindings

/--
`into` and then `expr`, with what each local of `expr` became. Neither computes a local twice, and
nor do both as one. A load of a value that is a local of `into`, as one of `made` says, is that
local, and an instruction that `into` has is that one. Two instructions of `expr` itself make one
local only once two locals that they read have become one, so what `expr` added is searched from
then on alone: to search it for every instruction would make a chain of maps cubic to fuse.
-/
private def Expr.append
    {space : Shape}
    (into : Expr space)
    (made : Array Write)
    (expr : Expr space)
  : Expr space × (LocalId → LocalId) :=
  let start := (into, (#[] : Array LocalId), false)
  let (both, names, _) := expr.foldl (init := start) fun (both, names, merged) inst =>
    let inst := inst.rename (names.getD · 0)
    let written := match inst with
      | .load _ view => (made.find? (·.value == view.value)).map (·.source)
      | _ => none
    let known := written <|> (if merged then both else into).findIdx? (·.same inst)
    -- Both are asked for before a push, which would copy an array that is still needed.
    let merged := merged || known.any names.contains
    let name := known.getD both.size
    (if known.isSome then both else both.push inst, names.push name, merged)
  (both, (names.getD · 0))

/--
`first` and then `second` as one kernel, if it has one loop at most, and few enough buffers. After
that, it writes those of their values that `isRead`. Nothing may have to run between the two.
-/
private def Kernel.then (isRead : ValueId → Bool) (first second : Kernel) : Option Kernel := do
  guard (first.loop.isNone || second.loop.isNone)
  if same : second.shape = first.shape then
    let (expr, name) := Expr.append first.expr first.writes (same ▸ second.expr)
    let writes := first.writes ++ second.writes.map (·.rename name)
    let fused : Kernel := {
      loop := first.loop <|> same ▸ second.loop
      expr
      writes := writes.filter (isRead ·.value) }
    guard fused.fits
    some fused
  else none

/--
`kernel` computing for itself `value`, the one that `map` makes, which it reads as `reach` says: as
it walks, if it reads that at the place it is then at, or after.
-/
private def Kernel.take (kernel map : Kernel) (value : ValueId) : Reach → Option Kernel
  | .here => map.then (· != value) kernel
  | .walking => do
    let loop ← kernel.loop
    if same : map.shape = loop.space then
      let (body, name) := Expr.append (same ▸ map.expr) map.writes loop.body
      let carries := loop.carries.map fun carry => { carry with next := name carry.next }
      let writes := loop.writes.map (·.rename name)
      let taken : Kernel := { kernel with loop := some { loop with body, carries, writes } }
      guard taken.fits
      some taken
    else none
  | .elsewhere => none

/-- A kernel to fuse, and what it reads. Those of one `type` are over one space, and may fuse. -/
private structure Candidate where
  kernel : Kernel
  reads : Reads := kernel.reads
  type : Nat := 0

/-- Whether `value` needs a buffer: one of `kernels` reads it, or the caller takes it. -/
private def isRead (outputs : Array ValueId) (kernels : Array Candidate) (value : ValueId) : Bool :=
  outputs.contains value || kernels.any fun kernel => (kernel.reads.lookup value).isSome

--
-- Maps where they are read
--

private def Kernel.isMap (kernel : Kernel) : Bool :=
  kernel.loop.isNone && kernel.writes.all (·.target matches .here)

/--
What a kernel has to load to have each of `count` values in place: that value, or if a map makes it
from one other at most, that one. None of `kernels` reads what a later one makes.
-/
private def loadsOf (count : Nat) (kernels : Array Candidate) : Array (List ValueId) :=
  kernels.foldl (init := (Array.range count).map ([·])) fun loads { kernel, reads, .. } =>
    let needed := (reads.flatMap fun (value, reach) =>
      if reach == .here then loads[value]! else [value]).eraseDups
    if kernel.isMap && needed.length ≤ 1 then
      kernel.writes.foldl (fun loads write => loads.set! write.value needed) loads
    else loads

/--
How many locals a kernel may have and still compute maps that others do too: fewer than a device
computes in the time that a load from its memory takes. Without a limit, a long chain of maps that a
loop reads each of would be computed from its start for every loop.
-/
private def maxSharing : Nat := 64

/--
`kernels`, each of one value and none reading a later one, but for the maps that all of their
readers take. They go from the last back, so that a map is taken by whatever took its readers.
-/
private def takeMaps (count : Nat) (outputs : Array ValueId) (kernels : Array Candidate)
  : List Candidate :=
  let loads := loadsOf count kernels
  kernels.foldr (init := []) fun map later =>
    let taken : Option (List Candidate) := do
      let #[{ value, .. }] := map.kernel.writes | none
      guard (map.kernel.isMap && !outputs.contains value)
      let shared := later.countP (·.reads.any (·.1 == value)) > 1
      guard (!shared || loads[value]! != [value])
      later.mapM fun reader =>
        match reader.reads.lookup value with
        | none => some reader
        | some reach => do
          let kernel ← reader.kernel.take map.kernel value reach
          guard (!shared || kernel.expr.size + kernel.loop.elim 0 (·.body.size) ≤ maxSharing)
          some { kernel }
    taken.getD (map :: later)

--
-- Types
--

/-- Whether `later` reads a value that `earlier` makes, and so cannot run before it. -/
private def Candidate.feeds (earlier later : Candidate) : Bool :=
  later.reads.any fun (value, _) => earlier.kernel.makes.any (·.1.value == value)

/--
Whether `later` reads what `earlier` makes, and can compute in one kernel with it: it reads that
only at its own place, and `earlier` puts it there, once it has walked.
-/
private def Candidate.extendedBy (earlier later : Candidate) : Bool :=
  earlier.feeds later && earlier.kernel.shape == later.kernel.shape &&
    earlier.kernel.makes.all fun ({ value, target, .. }, written) =>
      (later.reads.lookup value).all fun read =>
        read == .here && written == .here && target matches .here

/--
`kernels` with their types: two have one type if a chain of kernels leads from one to the other,
each next to one that it extends or that extends it. Reading one value does not give two kernels one
type: what reads either would then wait for both. A type is named by the index of a kernel of it.
-/
private def typeKernels (kernels : List Candidate) : Array Candidate :=
  kernels.foldl (init := #[]) fun typed kernel =>
    let type := typed.size
    let shared := (typed.filter (·.extendedBy kernel)).map (·.type)
    let typed := typed.map fun other =>
      if shared.contains other.type then { other with type } else other
    typed.push { kernel with type }

/-- The types that have kernels to fuse, those over the most elements first. -/
private def rankTypes (kernels : Array Candidate) : List Nat :=
  let types := kernels.zipIdx.toList.filter fun (kernel, id) =>
    kernel.type == id && kernels.countP (·.type == id) > 1
  let ranked := types.mergeSort fun (a, _) (b, _) => a.kernel.shape.numel ≥ b.kernel.shape.numel
  ranked.map (·.2)

--
-- The greedy pass
--

/-- The index of the kernel of `kernels` that makes each of `count` values, if one does. -/
private def writersOf (count : Nat) (kernels : Array Candidate) : Array (Option Nat) :=
  kernels.zipIdx.foldl (init := Array.replicate count none) fun writers (kernel, index) =>
    kernel.kernel.makes.foldl (·.set! ·.1.value (some index)) writers

/--
The least level that `kernel` can be at, given that of each kernel `placed` so far, which `writers`
finds by what it makes: where one of `type` is fused, or before which another runs. It is no less
than the level of anything that feeds `kernel`, and more than that of a kernel of `type` that it
cannot fuse with.

So levels never fall along a path, and rise along one that leaves a level's kernels: no path comes
back to those it left, whichever level from the least on `kernel` joins.
-/
private def leastLevel
    (type : Nat)
    (writers : Array (Option Nat))
    (placed : Array (Candidate × Nat))
    (kernel : Candidate)
  : Nat :=
  kernel.reads.foldl (init := 0) fun least (value, _) =>
    match writers[value]! >>= (placed[·]?) with
    | none => least
    | some (earlier, level) =>
      let leaves := earlier.type == type && !earlier.extendedBy kernel
      max least (if leaves then level + 1 else level)

/--
`kernels`, which make `count` values in an order they can run in, with those of `type` fused: each
joins the first level that it can and that has room for it, or else starts one. The result is in
such an order too.
-/
private def fuseType
    (count : Nat)
    (outputs : Array ValueId)
    (kernels : Array Candidate)
    (type : Nat)
  : Array Candidate :=
  let writers := writersOf count kernels
  let start : Array (Candidate × Nat) × Array Kernel := (#[], #[])
  let (placed, levels) := kernels.foldl (init := start) fun (placed, levels) kernel =>
    let least := leastLevel type writers placed kernel
    if kernel.type != type then (placed.push (kernel, least), levels) else
    let joined := (List.range' least (levels.size - least)).findSome? fun level => do
      let elsewhere := placed.filter fun (other, at_) => other.type != type || at_ != level
      let others := elsewhere.map (·.1) ++ kernels.extract (placed.size + 1)
      some (level, ← (← levels[level]?).then (isRead outputs others) kernel.kernel)
    match joined with
    | some (level, fused) => (placed.push (kernel, level), levels.set! level fused)
    | none => (placed.push (kernel, levels.size), levels.push kernel.kernel)
  (Array.range (levels.size + 1)).flatMap fun level =>
    let before := placed.filter fun (kernel, at_) => kernel.type != type && at_ == level
    before.map (·.1) ++ levels[level]?.toArray.map ({ type, kernel := · })

--
-- The pass
--

/-- `program` in fewer kernels, which bind fewer buffers. -/
def Program.fuse (program : Program) : Program :=
  let alone := program.kernels.map ({ kernel := · })
  let typed := typeKernels (takeMaps program.types.size program.outputs alone)
  let fused := (rankTypes typed).foldl (fuseType program.types.size program.outputs) typed
  { program with kernels := fused.map (·.kernel) }

end Glean.Lower

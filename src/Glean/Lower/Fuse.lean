import Glean.Lower.IR

namespace Glean.Lower

/-!
Which kernels of a program are better as one, in two parts:

- A map that is read only in place, so where a kernel computes, is computed there. That is always so
  if one kernel has all of its readers, unless that would bind more buffers than it may. If several
  do, each computes the map for itself, as long as the maps that it takes for that have few enough
  instructions between them and load one value as large as itself at most: to load that is no more
  work than to load what the map makes of it, and a smaller value is read many times over wherever
  it is read. A kernel counts its buffers as if it had computed the maps that it is sure to: those
  that load one value at most bind no more than to read them would.
- What is left fuses by ordered typed fusion (Kennedy and McKinley, "Typed Fusion with Applications
  to Parallel and Sequential Code Generation", 1993; `docs/typed-fusion.html` explains it). Kernels
  of one type may fuse. The types are ranked, and each gets one greedy pass, which gives it the
  fewest kernels that the passes before it leave possible, if none reaches its limit of buffers
  and all of its walks walk alike. Two kernels that walk are one only if they do, and one walk then
  carries what both did. A map over the places of a walk, which reads what that writes at each, is
  computed as it walks.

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

private def Kernel.isMap (kernel : Kernel) : Bool :=
  kernel.loop.isNone && kernel.writes.all (·.target matches .here)

/-- What two walks share if they are over the same places, in the same order. -/
private def Loop.key {shape : Shape} (loop : Loop shape) : Shape × Bool × List (Nat × Nat) :=
  (loop.space, loop.backward,
    (List.finRange shape.size).map fun i => ((loop.axes i).val, loop.part i))

/--
`first` and then `second` as one walk, if they walk alike. What `second` carried is carried after
what `first` does, and what it read as `first` wrote it is a local.
-/
private def Loop.then {shape : Shape} (first second : Loop shape) : Option (Loop shape) := do
  guard (first.key == second.key)
  if same : second.space = first.space then
    let body := (same ▸ second.body).map (Inst.renumber (· + first.carries.size))
    let (body, name) := Expr.append first.body first.writes body
    some { first with
      body
      carries := first.carries ++ second.carries.map (·.rename name)
      writes := first.writes ++ second.writes.map (·.rename name) }
  else none

/-- `map` as a walk like `loop` that carries nothing, if it is over the places that `loop` walks. -/
private def Loop.ofMap {shape : Shape} (loop : Loop shape) (map : Kernel) : Option (Loop shape) :=
  if same : map.shape = loop.space then
    some { loop with body := same ▸ map.expr, carries := #[], writes := map.writes }
  else none

/--
`first` and then `second` as one kernel, if their walks are one, or if `second` is a map over the
places that `first` walks, which reads what it writes there. It writes those of their values that
`isRead`. Nothing may have to run between the two.
-/
private def Kernel.then (isRead : ValueId → Bool) (first second : Kernel) : Option Kernel := do
  let kept (loop : Loop first.shape) : Loop first.shape :=
    { loop with writes := loop.writes.filter (isRead ·.value) }
  if same : second.shape = first.shape then
    let loop ← match first.loop, (same ▸ second.loop : Option (Loop first.shape)) with
      | some walk, some after => some <$> walk.then after
      | walk, after => some (walk <|> after)
    let carried := first.loop.elim 0 (·.carries.size)
    let expr := (same ▸ second.expr).map (Inst.renumber (· + carried))
    let (expr, name) := Expr.append first.expr first.writes expr
    let writes := first.writes ++ second.writes.map (·.rename name)
    some { loop := loop.map kept, expr, writes := writes.filter (isRead ·.value) }
  else
    let walk ← first.loop
    guard (second.isMap && second.reads.any fun (value, _) => walk.writes.any (·.value == value))
    let loop ← walk.then (← walk.ofMap second)
    some { first with loop := some (kept loop) }

/--
`kernel` computing for itself `value`, the one that `map` makes, which it reads as `reach` says: as
it walks, if it reads that at the place it is then at, or after.
-/
private def Kernel.take (kernel map : Kernel) (value : ValueId) : Reach → Option Kernel
  | .here => map.then (· != value) kernel
  | .walking => do
    let walk ← kernel.loop
    let loop ← (← walk.ofMap map).then walk
    some { kernel with loop := some { loop with writes := loop.writes.filter (·.value != value) } }
  | .elsewhere => none

/--
The shape of the places that a thread of `kernel` is at as it reads what it reads as `reach` says:
its own, or those that it walks. It can compute a map over those where it reads what that makes.
-/
private def Kernel.placesOf (kernel : Kernel) : Reach → Option Shape
  | .here => some kernel.shape
  | .walking => kernel.loop.map (·.space)
  | .elsewhere => none

/-- A kernel to fuse, and what it reads. Those of one `type` may fuse. -/
private structure Candidate where
  kernel : Kernel
  reads : Reads := kernel.reads
  type : Nat := 0

/-- The value that `map` makes, if it is a map that its readers may compute for themselves. -/
private def Candidate.takeable (outputs : Array ValueId) (map : Candidate) : Option ValueId := do
  let #[{ value, .. }] := map.kernel.writes | none
  guard (map.kernel.isMap && !outputs.contains value)
  some value

/-- Whether `value` needs a buffer: one of `kernels` reads it, or the caller takes it. -/
private def isRead (outputs : Array ValueId) (kernels : Array Candidate) (value : ValueId) : Bool :=
  outputs.contains value || kernels.any fun kernel => (kernel.reads.lookup value).isSome

--
-- Maps where they are read
--

/--
How many instructions a kernel may compute for itself of a map that others compute too: fewer than a
device computes in the time that a load from its memory takes. Without a limit, a long chain of maps
that a loop reads each of would be computed from its start for every loop.
-/
private def maxSharing : Nat := 128

/--
What it takes a kernel to have a value in place: the values that it loads for that, and the maps
that it computes, each with how many instructions it has.
-/
private structure InPlace where
  loads : List ValueId
  maps : List (ValueId × Nat) := []

/--
Whether a kernel over `shape` computes this for no more than a load would cost it: in few enough
instructions, with one load at most of a value of `types` as large as what it makes. A smaller
value is read many times over wherever it is read.
-/
private def InPlace.cheap (taken : InPlace) (types : Array Ty) (shape : Shape) : Bool :=
  let large := taken.loads.filter fun load => types[load]?.any (shape.numel ≤ ·.shape.numel)
  large.length ≤ 1 && (taken.maps.map (·.2)).sum ≤ maxSharing

/--
What a kernel that reads as `reads` says loads and computes, once it computes for itself each value
that it reads in place and that `taken` has a way to.
-/
private def InPlace.of (taken : Array (Option InPlace)) (reads : Reads) : InPlace :=
  let each : List InPlace := reads.map fun (value, reach) =>
    match reach, taken[value]?.join with
    | .here, some taken | .walking, some taken => taken
    | _, _ => { loads := [value] }
  { loads := (each.flatMap (·.loads)).eraseDups, maps := (each.flatMap (·.maps)).eraseDups }

/-- What it takes to compute the map of each value where it is read, if it is to be. -/
private structure Taken where
  /-- Of the maps that their readers compute for themselves if they have room to. -/
  likely : Array (Option InPlace)
  /--
  Of those of them that every reader is sure to: the ones that load one value at most, which binds
  no more buffers than to read what they make would.
  -/
  always : Array (Option InPlace)

/--
What it takes to compute each map where it is read, as far as that can be told before any is: a map
is computed there if it is only read in place, by one kernel, or by several that it is cheap for.
None of `kernels` reads what a later one makes.
-/
private def Taken.of (types : Array Ty) (outputs : Array ValueId) (kernels : Array Candidate)
  : Taken :=
  let none_ := Array.replicate types.size none
  kernels.zipIdx.foldl (init := ⟨none_, none_⟩) fun taken (map, index) => Id.run do
    let some value := map.takeable outputs | return taken
    let readers := (kernels.extract (index + 1)).filterMap fun reader =>
      (reader.reads.lookup value).map (reader.kernel.placesOf · == some map.kernel.shape)
    unless readers.all id do return taken
    let with_ (operands : InPlace) : InPlace :=
      { operands with maps := (value, map.kernel.expr.size) :: operands.maps }
    let (likely, always) := (with_ (.of taken.likely map.reads), with_ (.of taken.always map.reads))
    unless readers.size ≤ 1 || likely.cheap types map.kernel.shape do return taken
    return {
      likely := taken.likely.set! value (some likely)
      always := if always.loads.length ≤ 1 then taken.always.set! value (some always)
        else taken.always }

/--
`kernels`, none reading a later one, but for the maps that all of their readers take. They go from
the last back, so that a map is taken by whatever took its readers. A kernel has room for a map if
it binds few enough buffers, counted as if it had taken the maps that are always taken.
-/
private def takeMaps (types : Array Ty) (outputs : Array ValueId) (kernels : Array Candidate)
  : List Candidate :=
  let { likely, always } := Taken.of types outputs kernels
  let fits (kernel : Kernel) :=
    kernel.makes.size + (InPlace.of always kernel.reads).loads.length ≤ maxBindings
  kernels.foldr (init := []) fun map later =>
    let taken : Option (List Candidate) := do
      let value ← map.takeable outputs
      let shared := later.countP (·.reads.any (·.1 == value)) > 1
      guard (!shared || (likely[value]?.join).isSome)
      later.mapM fun reader =>
        match reader.reads.lookup value with
        | none => some reader
        | some reach => do
          let kernel ← reader.kernel.take map.kernel value reach
          guard (fits kernel)
          some { kernel }
    taken.getD (map :: later)

--
-- Types
--

/-- Whether `later` reads a value that `earlier` makes, and so cannot run before it. -/
private def Candidate.feeds (earlier later : Candidate) : Bool :=
  later.reads.any fun (value, _) => earlier.kernel.makes.any (·.1.value == value)

/-- Whether a thread of `a` and one of `b` both walk, the same places in the same order. -/
private def Kernel.walksLike (a b : Kernel) : Bool :=
  a.shape == b.shape && a.loop.isSome && a.loop.map (·.key) == b.loop.map (·.key)

/--
Whether `later` reads what `earlier` makes, and can compute in one kernel with it: it reads that
only where `earlier` puts it. That is at a thread's own place, or at each place of a walk, which
`later` walks alike or is a map over.
-/
private def Candidate.extendedBy (earlier later : Candidate) : Bool :=
  let alike := earlier.kernel.shape == later.kernel.shape
  let places := earlier.kernel.placesOf .walking
  let over := !alike && later.kernel.isMap && places == some later.kernel.shape
  earlier.feeds later &&
    earlier.kernel.makes.all fun ({ value, target, .. }, written) =>
      (later.reads.lookup value).all fun read =>
        target matches .here && match written, read with
          | .here, .here => alike
          | .walking, .walking => earlier.kernel.walksLike later.kernel
          | .walking, .here => over
          | _, _ => false

/-- Whether both walk alike and read a value as they do, which one walk then reads for both. -/
private def Candidate.walksWith (a b : Candidate) : Bool :=
  a.kernel.walksLike b.kernel &&
    a.reads.any fun (value, reach) => reach == .walking && b.reads.lookup value == some .walking

/--
`kernels` with their types: two have one type if a chain of kernels leads from one to the other,
each next to one that it extends, that extends it, or that walks with it. Reading one value at their
own places does not give two kernels one type: what reads either would then wait for both, and each
loads it once either way. A type is named by the index of a kernel of it.
-/
private def typeKernels (kernels : List Candidate) : Array Candidate :=
  kernels.foldl (init := #[]) fun typed kernel =>
    let type := typed.size
    let near := typed.filter fun other => other.extendedBy kernel || other.walksWith kernel
    let shared := near.map (·.type)
    let typed := typed.map fun other =>
      if shared.contains other.type then { other with type } else other
    typed.push { kernel with type }

/-- The types that have kernels to fuse, the one whose name is over the most elements first. -/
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
      let fused ← (← levels[level]?).then (isRead outputs others) kernel.kernel
      guard fused.fits
      some (level, fused)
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
  let typed := typeKernels (takeMaps program.types program.outputs alone)
  let fused := (rankTypes typed).foldl (fuseType program.types.size program.outputs) typed
  { program with kernels := fused.map (·.kernel) }

end Glean.Lower

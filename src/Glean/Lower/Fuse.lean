import Glean.Lower.IR

namespace Glean.Lower

/-!
Which steps of a program one kernel computes, in two parts:

- A map that is read only in place, so where a kernel computes, is computed there. That is always so
  if one kernel has all of its readers, unless that would bind more buffers than it may. If several
  do, each computes the map for itself, as long as it loads one value at most: to load that is no
  more work than to load what the map makes of it.
- What is left fuses by ordered typed fusion (Kennedy and McKinley, "Typed Fusion with Applications
  to Parallel and Sequential Code Generation", 1993; `docs/typed-fusion.html` explains it). Kernels
  of one type may fuse. The types are ranked, and each gets one greedy pass, which gives it the
  fewest kernels that the passes before it leave possible, if none reaches its limit of buffers or
  of one fold.

A kernel computes its steps over one space, each reading another only at the place it is at, as a
local. What a step reads elsewhere, another kernel must write first. That is all that a buffer is
for, so there is one for each value that a kernel reads and does not compute, and for no other.
-/

--
-- Groups of steps
--

/-- Where a kernel reads a value that it does not compute. -/
private inductive Reach where
  /-- Only at its own place, once it has folded. -/
  | here
  /-- Only at the place of the space that it is folding. -/
  | folding
  | elsewhere
deriving BEq

private abbrev Reads := List (ValueId × Reach)

private def Reads.add (reads : Reads) (value : ValueId) (reach : Reach) : Reads :=
  match reads.lookup value with
  | none => (value, reach) :: reads
  | some other =>
    if other == reach then reads else (value, .elsewhere) :: reads.filter (·.1 != value)

private def Reads.addAll {space : Shape} (reads : Reads) (expr : Expr space) (inPlace : Reach)
  : Reads :=
  expr.foldl (init := reads) fun reads inst =>
    match inst.reads? with
    | some (value, here) => reads.add value (if here then inPlace else .elsewhere)
    | none => reads

/-- Steps that one kernel computes, by the values that they make. -/
private structure Group where
  shape : Shape
  /-- The space that it folds over, if it does. -/
  space : Option Shape
  /-- Those it computes at each place of `space`, as it folds. -/
  folding : List ValueId := []
  /-- Those it computes at each place of `shape`, the fold being one. -/
  after : List ValueId
  /-- Those that it puts at other places than it computes them at. -/
  scattered : List ValueId
  reads : Reads

private def Group.ofStep (value : ValueId) (step : Generic) : Group where
  shape := step.shape
  space := step.fold.map (·.space)
  after := [value]
  scattered := if step.target matches .here then [] else [value]
  reads :=
    let folding : Reads := step.fold.elim [] fun fold => Reads.addAll [] fold.body .folding
    folding.addAll step.expr .here

/-- Whether all that `group` does is to compute at each place, from what it reads. -/
private def Group.isMap (group : Group) : Bool :=
  group.space.isNone && group.scattered.isEmpty

/-- Whether `later` reads a value that `earlier` makes, and so cannot run before it. -/
private def Group.feeds (earlier later : Group) : Bool :=
  later.reads.any fun (value, _) => earlier.after.contains value

/--
Whether `later` reads what `earlier` makes, and can compute in one kernel with it: it reads that
only at its own place, and `earlier` puts it there.
-/
private def Group.extendedBy (earlier later : Group) : Bool :=
  earlier.feeds later && earlier.shape == later.shape && later.reads.all fun (value, reach) =>
    !earlier.after.contains value || reach == .here && !earlier.scattered.contains value

/-- `first` and then `second`, if nothing has to run between. A kernel has one fold at most. -/
private def Group.then (first second : Group) : Option Group := do
  guard !(first.space.isSome && second.space.isSome)
  some {
    shape := first.shape
    space := first.space <|> second.space
    folding := first.folding ++ second.folding
    -- Both may compute one map for themselves.
    after := (first.after ++ second.after).eraseDups
    scattered := first.scattered ++ second.scattered
    reads := second.reads.foldl (init := first.reads) fun reads (value, reach) =>
      if first.after.contains value then reads else reads.add value reach }

/--
`group` computing `value` for itself, which `map` makes, if it reads that only at its own place: as
it folds, if it does that over the space of `map`, or after.
-/
private def Group.take (group map : Group) (value : ValueId) : Option Group := do
  guard map.isMap
  let left := group.reads.filter (·.1 != value)
  match ← group.reads.lookup value with
  | .here =>
    guard (map.shape == group.shape)
    some { group with
      after := value :: group.after
      reads := map.reads.foldl (fun reads (value, reach) => reads.add value reach) left }
  | .folding =>
    guard (group.space == some map.shape)
    some { group with
      folding := value :: group.folding
      reads := map.reads.foldl (init := left) fun reads (value, reach) =>
        reads.add value (if reach == .here then .folding else reach) }
  | .elsewhere => none

--
-- Buffers
--

/-- How many buffers a kernel may bind: WebGPU's default limit for one shader stage. -/
private def maxBindings : Nat := 8

/-- The values that need a buffer: those that some of `groups` read, and `outputs`. -/
private def storedBy (outputs : Array ValueId) (groups : Array Group) (value : ValueId) : Bool :=
  outputs.contains value || groups.any fun group => (group.reads.lookup value).isSome

/-- Whether `group` binds few enough buffers, where `others` are all the groups but it. -/
private def Group.fits (outputs : Array ValueId) (others : Array Group) (group : Group) : Bool :=
  group.reads.length + group.after.countP (storedBy outputs others) ≤ maxBindings

--
-- Maps where they are read
--

/--
What a kernel has to load to have each of `count` values in place: that value, or if a map makes it
from one other at most, that one. `groups` are of one step each, and none reads a later one.
-/
private def loadsOf (count : Nat) (groups : Array Group) : Array (List ValueId) :=
  groups.foldl (init := (Array.range count).map ([·])) fun loads group =>
    let needed := (group.reads.flatMap fun (value, reach) =>
      if reach == .here then loads[value]! else [value]).eraseDups
    if group.isMap && needed.length ≤ 1 then
      group.after.foldl (fun loads value => loads.set! value needed) loads
    else loads

/--
How many steps a kernel may have and still compute maps that others do too: fewer than a device
computes in the time that a load from its memory takes. Without a limit, a long chain of maps that a
fold reads each of would be computed from its start for every fold.
-/
private def maxSharing : Nat := 32

/--
`groups`, each of one step and none reading a later one, but for the maps that all of their readers
take. They go from the last back, so that whatever reads a map is where it stays, and `homes` says
where that is for each of `groups`.
-/
private def takeMaps (count : Nat) (outputs : Array ValueId) (groups : Array Group)
  : Array Group :=
  let readers := groups.zipIdx.foldl (init := Array.replicate count []) fun readers (group, at_) =>
    group.reads.foldl (fun readers (value, _) => readers.modify value (at_ :: ·)) readers
  let loads := loadsOf count groups
  let start := (groups.map some, (Array.range groups.size).map ([·]))
  let (left, _) := (List.range groups.size).foldr (init := start) fun at_ (left, homes) =>
    let taken : Option (List (Nat × Group)) := do
      let map ← groups[at_]?
      let [value] := map.after | none
      guard !outputs.contains value
      let takers := (readers[value]!.flatMap (homes[·]!)).eraseDups
      let shared := takers.length > 1
      guard (!shared || loads[value]! != [value])
      takers.mapM fun home => do
        let group ← (← left[home]?).bind (·.take map value)
        guard (!shared || group.folding.length + group.after.length ≤ maxSharing)
        -- It keeps one value, as nothing else reads those that it took.
        guard (group.reads.length + 1 ≤ maxBindings)
        pure (home, group)
    match taken with
    | some takers =>
      (takers.foldl (fun left (home, group) => left.set! home (some group)) (left.set! at_ none),
        homes.set! at_ (takers.map (·.1)))
    | none => (left, homes)
  left.filterMap id

--
-- Types
--

/-- A group and its type: those of one type are over one space, and may fuse. -/
private structure Typed where
  type : Nat
  group : Group

/--
`groups` with their types: two have one type if a chain of groups leads from one to the other, each
next to one that it extends or that extends it. Reading one value does not give two groups one type:
what reads either would then wait for both. A type is named by the index of a group of it.
-/
private def typeGroups (groups : Array Group) : Array Typed :=
  groups.foldl (init := #[]) fun typed group =>
    let type := typed.size
    let shared := (typed.filter (·.group.extendedBy group)).map (·.type)
    let typed := typed.map fun other =>
      if shared.contains other.type then { other with type } else other
    typed.push { type, group }

/-- The types that have groups to fuse, those over the most elements first. -/
private def rankTypes (groups : Array Typed) : List Nat :=
  let types := groups.zipIdx.toList.filter fun (typed, id) =>
    typed.type == id && groups.countP (·.type == id) > 1
  let ranked := types.mergeSort fun (a, _) (b, _) => a.group.shape.numel ≥ b.group.shape.numel
  ranked.map (·.2)

--
-- The greedy pass
--

/--
The least level that `group` can be at, given that of each group `placed` so far: where one of
`type` is fused, or before which another runs. It is no less than the level of anything that feeds
`group`, and more than that of a group of `type` that it cannot fuse with.

So levels never fall along a path, and rise along one that leaves a level's groups: no path comes
back to those it left, whichever level from the least on `group` joins.
-/
private def leastLevel (type : Nat) (placed : Array (Typed × Nat)) (group : Group) : Nat :=
  placed.foldl (init := 0) fun least (earlier, level) =>
    let leaves := earlier.type == type && !earlier.group.extendedBy group
    if !earlier.group.feeds group then least
    else max least (if leaves then level + 1 else level)

/--
`groups`, in an order they can run in, with those of `type` fused: each joins the first level that
it can and that has room for it, or else starts one. The result is in such an order too.
-/
private def fuseType (outputs : Array ValueId) (groups : Array Typed) (type : Nat)
  : Array Typed :=
  let start : Array (Typed × Nat) × Array Group := (#[], #[])
  let (placed, levels) := groups.foldl (init := start) fun (placed, levels) typed =>
    let least := leastLevel type placed typed.group
    if typed.type != type then (placed.push (typed, least), levels) else
    let joined := (List.range' least (levels.size - least)).findSome? fun level => do
      let fused ← (← levels[level]?).then typed.group
      -- All that a group computes is in `fused` only if it is there itself: only maps are shared.
      let others := (groups.map (·.group)).filter fun other =>
        !other.after.all fused.after.contains
      if fused.fits outputs others then some (level, fused) else none
    match joined with
    | some (level, fused) => (placed.push (typed, level), levels.set! level fused)
    | none => (placed.push (typed, levels.size), levels.push typed.group)
  (Array.range (levels.size + 1)).flatMap fun level =>
    let before := placed.filter fun (typed, at_) => typed.type != type && at_ == level
    before.map (·.1) ++ levels[level]?.toArray.map fun group => { type, group }

/--
`groups`, in an order they can run in, by how long a chain of groups waits on each: the longest
first, and then as the program was lowered. A group has a longer chain than any that it feeds, so
they can run in this order too.
-/
private def longestChainFirst (groups : Array Group) : Array Group :=
  let chained := groups.foldr (init := []) fun group later =>
    let chain := later.foldl (init := 0) fun chain (other, length) =>
      if group.feeds other then max chain (length + 1) else chain
    (group, chain) :: later
  let completed (group : Group) := group.after.foldl max 0
  let ordered := chained.mergeSort fun (a, chainA) (b, chainB) =>
    chainA > chainB || (chainA == chainB && completed a ≤ completed b)
  (ordered.map (·.1)).toArray

--
-- Kernels
--

/-- What a kernel computes so far in one space, and the local that is each value of `held`. -/
private structure Body (space : Shape) where
  expr : Expr space := #[]
  held : List (ValueId × LocalId) := []

/--
`body` and then `expr`, with what each local of `expr` became. A load of a value that `body` holds,
at its own place, is the local that holds it, and one of a view that it loads already is that load.
-/
private def Body.append {space : Shape} (body : Body space) (expr : Expr space)
  : Body space × (LocalId → LocalId) :=
  let start := (body.expr, (#[] : Array LocalId))
  let (into, names) := expr.foldl (init := start) fun (into, names) inst =>
    let known := match inst with
      | .load _ view => body.held.lookup view.value <|> into.findIdx? fun
        | .load _ loaded => loaded.same view
        | _ => false
      | _ => none
    match known with
    | some known => (into, names.push known)
    | none => (into.push (inst.rename (names.getD · 0)), names.push into.size)
  ({ body with expr := into }, (names.getD · 0))

/-- `body` and then `step`, which makes `value`, with what each local of `step` became. -/
private def Body.add {space : Shape} (body : Body space) (value : ValueId) (step : Generic)
  : Body space × (LocalId → LocalId) :=
  if same : step.shape = space then
    let (body, name) := body.append (same ▸ step.expr)
    ({ body with held := (value, name step.value) :: body.held }, name)
  else (body, panic! "fuse: a step is not over the space of its kernel")

/-- The kernel of `group`, which keeps the values that are `stored`, each of which `steps` makes. -/
private def Group.kernel (steps : ValueId → Generic) (stored : ValueId → Bool) (group : Group)
  : Kernel :=
  let after := group.after.mergeSort
  let fold := after.findSome? fun value => do
    let step := steps value
    let fold ← step.fold
    if same : step.shape = group.shape then
      let body := group.folding.mergeSort.foldl (init := ({} : Body fold.space)) fun body value =>
        (body.add value (steps value)).1
      let (body, name) := body.append fold.body
      some (same ▸ { fold with body := body.expr, value := name fold.value })
    else none
  let start : Body group.shape × Array Write := ({}, #[])
  let (body, writes) := after.foldl (init := start) fun (body, writes) value =>
    let step := steps value
    let (body, name) := body.add value step
    let write := { value, source := name step.value, target := step.target.rename name }
    (body, if stored value then writes.push write else writes)
  { fold, expr := body.expr, writes }

/-- The kernels of `steps`. -/
def Steps.fuse (steps : Steps) : Program :=
  let made := steps.values.zipIdx.filterMap fun
    | ((_, Maker.generic step), value) => some (Group.ofStep value step)
    | _ => none
  let typed := typeGroups (takeMaps steps.values.size steps.outputs made)
  let groups := longestChainFirst <|
    ((rankTypes typed).foldl (fuseType steps.outputs) typed).map (·.group)
  let stored := storedBy steps.outputs groups
  let step (value : ValueId) : Generic := match steps.values[value]? with
    | some (_, .generic step) => step
    | _ => { shape := #[], expr := #[], value := 0 }
  { types := steps.values.map (·.1)
    inputs := steps.values.zipIdx.filterMap fun
      | ((_, Maker.param number), value) => if stored value then some (number, value) else none
      | _ => none
    kernels := groups.map (·.kernel step stored)
    outputs := steps.outputs }

end Glean.Lower

import Glean.Lower.Program

namespace Glean.Lower

/-!
# What a device keeps

A table can be written out, once, and read from then on. Or an element can be computed wherever it
is called. Both give the same, so this is only about what is less work: a table is kept if that
takes less than to compute it again wherever it is needed. How often that is depends on what else is
kept, of what calls it. So this goes from the results back.

A table that is put together, one value here and another there, is kept anyway.
-/

/-- Where the numbers of an array are among the words of a buffer. -/
structure Layout where
  buffer : Nat
  /-- The first word of each number of an element. -/
  firsts : List Nat
  /-- How many words on the next element is, along each axis. -/
  strides : List Nat
deriving Inhabited

/-- A program, and what a device keeps for it. -/
structure Stored where
  functions : Array Function
  /-- The words of each buffer, those of what is given first. -/
  buffers : Array Nat
  /-- Where to read a table. The axes are its parameters, and then its own. -/
  layouts : Std.HashMap Nat Layout
  /-- The tables that are written, in order, and where. -/
  writes : List (Nat × Layout)
  /-- Those that are copied then, to where the results have them beside others. -/
  copies : List (Nat × Layout)
  /-- The buffer of each component of the results. -/
  results : List Nat

--
-- Work
--

/-- What a function takes, but for the tables that it calls and that can be kept. -/
private structure Work where
  own : Nat := 0
  /-- How often it calls each of these. -/
  needs : Std.HashMap Nat Nat := {}
deriving Inhabited

private structure Counting extends Work where
  /-- The variables of each formula, as the bits of a number. -/
  seen : Std.HashMap AnyFormula Nat := {}
  /-- What has been called, and with what: that is computed once for all that is asked of it. -/
  runs : Std.HashSet (Nat × List AnyFormula) := {}

/-- An axis for each variable of some loops, and how many turns that has. -/
private abbrev Axes := List (Nat × Nat × Nat)

/-- For how many values of the variables in `names` something is done. -/
private def Axes.times (axes : Axes) (names : Nat) : Nat :=
  let used := axes.filter fun (id, _) => names.testBit id
  (used.map (·.2)).eraseDups.foldl (fun times (_, size) => times * size) 1

private def Work.add (work : Work) (times : Nat) (other : Work) : Work :=
  { own := work.own + times * other.own
    needs := other.needs.fold (init := work.needs) fun needs function more =>
      needs.alter function fun known => some (known.getD 0 + times * more) }

private def ownCost {d : DType} : Formula d → Nat
  | .one .neg _ => 1
  | .one .. | .two .div _ _ => 4
  | .two .. | .choose .. => 1
  | _ => 0

variable (functions : Array Function) (works : Array Work) (canKeep : Array Bool) in
/-- Count what `x` takes, for all values of its variables: these, as the bits of a number. -/
private partial def count (axes : Axes) {d : DType} (x : Formula d) : StateM Counting Nat := do
  if let some known := (← get).seen[(⟨d, x⟩ : AnyFormula)]? then return known
  let parts ← x.parts.mapM fun ⟨_, part⟩ => count axes part
  let own := if let .var v _ := x then 1 <<< v.id else 0
  let names := parts.foldl (· ||| ·) own
  modify fun all => { all with seen := all.seen.insert ⟨d, x⟩ names }
  let add (times : Nat) (work : Work) : StateM Counting Unit :=
    modify fun all => { all with toWork := all.toWork.add times work }
  add (axes.times names) { own := ownCost x }
  let .call f part args := x | return names
  match functions[f]!, part with
  | .given .., _ => add (axes.times names) { own := 4 }
  -- How many turns there are is known without going through them, if nothing else ends a loop.
  | .loop (done := done) .., .turns _ => unless done.isZero do run add f args parts
  | _, _ => run add f args parts
  pure names
where
  /-- What is asked for once for each value of what it is called with. -/
  run (add : Nat → Work → StateM Counting Unit) (f : Nat) (args : List AnyFormula)
      (names : List Nat)
    : StateM Counting Unit := do
    let own := match functions[f]! with
      | .loop params .. => params.length
      -- What is put together in place is so once for all of its elements.
      | .table params _ contents =>
        if contents.others.isEmpty || canKeep[f]! then args.length else params.length
      | .given .. => 0
    let key := (f, args.take own)
    if (← get).runs.contains key then return
    modify fun all => { all with runs := all.runs.insert key }
    let work := if canKeep[f]! then { needs := .ofList [(f, 1)] } else works[f]!
    add (axes.times ((names.take own).foldl (· ||| ·) 0)) work

/-- What it takes to add all of `contents`, or only what is added to one element. -/
private def Contents.count (contents : Contents) (sizes : List Nat) (axes : Axes)
    (counted : Axes → List AnyFormula → StateM Counting Unit)
  : StateM Counting Unit := do
  let axisOf (v : Var .i32) (count : Formula .i32) : Nat × Nat × Nat := (v.id, v.id, sizeOf count)
  let places : Axes := (contents.places.zip sizes).map fun (v, size) => (v.id, v.id, size)
  let turns : Axes := contents.turns.toList.map fun (v, count) => axisOf v count
  counted (turns ++ places ++ axes) (contents.turns.toList.map (⟨_, ·.2⟩) ++ contents.own)
  contents.others.forM fun add => do
    let loops : Axes := add.steps.filterMap fun
      | .loop v count => some (axisOf v count)
      | .only _ => none
    counted (loops ++ axes) add.formulas
    let numbers := (add.puts.map (·.values.length)).sum
    modify fun all => { all with own := all.own + 8 * times add.steps * numbers }

private def workOf (functions : Array Function) (works : Array Work) (canKeep : Array Bool)
    (f : Function)
  : Work :=
  let counted (axes : Axes) (xs : List AnyFormula) : StateM Counting Unit :=
    xs.forM fun ⟨_, x⟩ => do let _ ← count functions works canKeep axes x
  let all : StateM Counting Unit := match f with
    | .given .. => pure ()
    -- Of a table that nothing is put together in, that is one element.
    | .table _ dims contents =>
      contents.count (if contents.others.isEmpty then [] else dims) [] counted
    | .loop _ _ turn turns done state => do
      let own := turn.id :: state.flatMap (·.vars.map (·.2.id))
      let along : Axes := own.map (·, turn.id, sizeOf turns)
      counted [] [⟨_, turns⟩]
      state.forM fun group => group.start.count group.dims [] counted
      counted along [⟨_, done⟩]
      state.forM fun group => group.next.count group.dims along counted
  (all.run {}).2.toWork

--
-- Which are kept
--

/-- No table that a device keeps for itself takes more words than this. -/
private def mostWords : Nat := 1 <<< 26

/-- The sizes of all axes of a table, if a device can have it for all values of its parameters. -/
private def Function.axes? : Function → Option (List Nat)
  | .table params dims _ => do
    let sizes ← params.mapM fun
      | ⟨.i32, v⟩ => if v.isWhole then v.bound else none
      | _ => none
    pure (sizes ++ dims)
  | _ => none

/--
The places of a table that are only what is asked of a loop, not what that is called with: elements
of its last state, or turns. One thread goes through the loop once for all of these.
-/
def Function.askedOfLoop (functions : Array Function) : Function → List Nat
  | .table _ _ { places, turns := none, own, others := [] } =>
    (places.map (·.id)).filter fun place => own.all fun
      | ⟨_, .call f _ args⟩ =>
        let (around, asked) := args.splitAt functions[f]!.params.length
        functions[f]! matches .loop .. && !(varsOf around).any (·.2.id == place) && asked.any fun
          | ⟨_, .var v []⟩ => v.id == place
          | _ => false
      | _ => false
  | _ => []

/--
For each of `functions`, whether it is kept: `results` are, and what is less work to keep. What a
table takes depends on what else is kept, so that is `known` from the round before.
-/
private def keptIf
    (functions : Array Function)
    (works : Array Work)
    (canKeep isResult known : Array Bool)
  : Array Bool :=
  let size := functions.size
  let costs := works.foldl (init := Array.emptyWithCapacity size) fun costs { own, needs } =>
    costs.push <| needs.fold (init := own) fun cost needed times =>
      cost + times * (if known[needed]! then 4 else costs[needed]!)
  let start : Array Bool × Array Nat × Array Nat :=
    (Array.replicate size false, Array.replicate size 0, Array.replicate size (1 <<< 40))
  let (kept, _, _) := (List.range size).foldr (init := start) fun number (kept, needed, threads) =>
    match functions[number]! with
    | .loop .. | .given .. => (kept, needed, threads)
    | .table params dims contents =>
    let isPut := !contents.others.isEmpty
    let around := (params.map fun ⟨_, v⟩ => v.bound.getD 1).foldl (· * ·) 1
    -- A table that is put together is made as a whole.
    let asked := functions[number]!.askedOfLoop functions
    let count := if isPut then around else
      (contents.places.zip dims).foldl (init := around) fun count (v, n) =>
        if asked.contains v.id then count else count * n
    let (times, cost, words) := (needed[number]!, costs[number]!, contents.own.length)
    let isLess := times * cost > count * cost + 4 * words * (count + times)
    -- One thread, or a few, would take long for what many can do.
    let isLong := count ≥ 16 * threads[number]! && times * cost > (1 <<< 13) * threads[number]!
    let isKept := isResult[number]! || canKeep[number]! && times > 0 && (isPut || isLess || isLong)
    if !isKept && !canKeep[number]! then (kept, needed, threads) else
    let (runs, atOnce) := if isKept then (count, count) else (times, threads[number]!)
    let (needed, threads) := works[number]!.needs.fold (init := (needed, threads))
      fun (needed, threads) other times =>
        (needed.modify other (· + runs * times), threads.modify other (min atOnce))
    (kept.set! number isKept, needed, threads)
  kept

private def keptOf (functions : Array Function) (results : List Nat) : Array Bool :=
  let canKeep := functions.map fun f => match f, f.axes? with
    | .table _ _ contents, some axes => axes.foldl (· * ·) contents.own.length ≤ mostWords
    | _, _ => false
  let works := functions.foldl (init := Array.emptyWithCapacity functions.size) fun works f =>
    works.push (workOf functions works canKeep f)
  let isResult := (Array.range functions.size).map results.contains
  (List.range 4).foldl (init := isResult) fun known _ =>
    keptIf functions works canKeep isResult known

--
-- Where they are
--

/-- Where the numbers `members` of a value of type `t` are, which are in the same arrays. -/
private def _root_.Glean.Ty.layout (t : Ty) (buffer : Nat) (members : List Nat) : Layout :=
  let leaves := members.map (t.leaves[·]!)
  { buffer, firsts := leaves.map (·.first), strides := leaves.head!.strides }

/-- How many elements on the next one is along each of some axes, if the last axis goes first. -/
def stridesOf (dims : List Nat) : List Nat :=
  (dims.foldr (init := ([], 1)) fun n (strides, stride) => (stride :: strides, stride * n)).1

/-- What a device keeps for a program that is given `inputs`. -/
def Lowered.stored (lowered : Lowered) (inputs : List Ty) : Stored :=
  let { functions, results } := lowered
  let kept := keptOf functions (results.flatMap (·.2))
  let start : Stored :=
    { functions
      buffers := (inputs.map (·.words)).toArray
      layouts := {}
      writes := []
      copies := []
      results := [] }
  -- The results are where who runs the program looks for them.
  let start := results.foldl (init := start) fun stored (t, tables) =>
    let same := (results.zip stored.results).findSome? fun ((t', tables'), buffer) =>
      if t' == t && tables' == tables then some buffer else none
    if let some buffer := same then { stored with results := stored.results ++ [buffer] } else
    let buffer := stored.buffers.size
    let stored := { stored with
      buffers := stored.buffers.push t.words
      results := stored.results ++ [buffer] }
    let places := (tables.zip t.groups).map fun (table, _, members) =>
      (table, t.layout buffer members)
    match places with
    | [(table, layout)] =>
      if stored.layouts.contains table then { stored with copies := stored.copies ++ places } else
      { stored with
        layouts := stored.layouts.insert table layout
        writes := stored.writes ++ places }
    | _ => { stored with copies := stored.copies ++ places }
  let all := functions.zipIdx.foldl (init := start) fun stored (f, number) =>
    match f with
    | .given input _ _ members =>
      let layout := (inputs[input]?.getD .unit).layout input members
      { stored with layouts := stored.layouts.insert number layout }
    | .table _ _ contents =>
      if !kept[number]! || stored.layouts.contains number then stored else
      let axes := f.axes?.getD []
      let words := contents.own.length
      let layout : Layout :=
        { buffer := stored.buffers.size
          firsts := List.range words
          strides := (stridesOf axes).map (· * words) }
      { stored with
        buffers := stored.buffers.push (axes.foldl (· * ·) words)
        layouts := stored.layouts.insert number layout
        writes := stored.writes ++ [(number, layout)] }
    | .loop .. => stored
  -- A table calls only those before it.
  { all with writes := all.writes.mergeSort fun (table, _) (table', _) => table ≤ table' }

end Glean.Lower

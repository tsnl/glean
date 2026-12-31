import Glean.Lower.Code

namespace Glean.Lower

/-!
# Groups

Threads that add to the same places at the same time can add up what they have first, so that one of
them adds the sum. No atomic word is then waited for by all of them.
-/

/--
The variables that `x` is a matter of. How many turns a loop takes is none of its state, if nothing
but a number ends it.
-/
private partial def Stored.varsFor (program : Stored) (xs : List AnyFormula) : List Nat :=
  let ((), _, names) := (xs.forM go).run ({}, {})
  names.toList
where
  go : AnyFormula → StateM (Std.HashSet AnyFormula × Std.HashSet Nat) Unit
    | ⟨d, x⟩ => do
      if (← get).1.contains ⟨d, x⟩ then return
      modify fun (seen, names) => (seen.insert ⟨d, x⟩, names)
      if let .var v _ := x then modify fun (seen, names) => (seen, names.insert v.id)
      if let .call f (.turns _) args := x then
        if let .loop params _ _ count done _ := program.functions[f]! then
          if done.isZero then
            let used := program.varsFor [⟨_, count⟩]
            let asked := (params.zip args).filter fun (⟨_, v⟩, _) => used.contains v.id
            return ← asked.forM fun (_, arg) => go arg
      x.parts.forM go

/-- WebGPU's default `maxComputeInvocationsPerWorkgroup`. -/
private def maxWorkgroupSize : Nat := 256

/-- WebGPU's default `maxComputeWorkgroupStorageSize`, in words. -/
private def maxWorkgroupWords : Nat := 4096

/-- How many numbers each thread of a group of `size` has room for. -/
def columnsOf (size : Nat) : Nat :=
  min size (maxWorkgroupWords / size)

/--
How many threads of the last of `axes` can be a group that adds up what it has, if any: those that
add to the same places of the same array at the same time.
-/
def Stored.groupOf (program : Stored) (axes : List (Var .i32 × Nat)) (steps : List Step)
    (puts : List Put)
  : Option Nat := do
  let names := program.varsFor <|
    steps.map (fun | .loop _ count => ⟨_, count⟩ | .only mask => ⟨_, mask⟩) ++
      puts.flatMap fun put => put.places.map (⟨_, ·⟩)
  let alike := axes.reverse.takeWhile fun (v, _) => !names.contains v.id
  let count := alike.foldl (fun count (_, n) => count * n) 1
  let size ← ((List.range (min count maxWorkgroupSize)).reverse.map (· + 1)).find? (count % · == 0)
  let most := puts.foldl (fun most put => max most put.values.length) 0
  guard (8 ≤ size && most ≤ columnsOf size && puts.all (·.values.all (·.2.1 == .f32)))
  pure size

/--
What a group of `size` threads declares to add what they have for the same places: each has a row of
`columns` numbers, no more than there are threads. `settle` adds up the columns, a thread for each,
which has noted where that goes.
-/
def groupHelp (words size columns : Nat) : List String :=
  [ s!"var<workgroup> rows: array<f32, {size * columns}>;"
  , "var<private> mine: u32;"
  , "var<private> used: u32;"
  , "fn settle(local: u32) {"
  , "  workgroupBarrier();"
  , "  if (local < used) {"
  , "    var total = rows[local];"
  , s!"    for (var q = 1u; q < {size}u; q = q + 1u) \{"
  , s!"      total = total + rows[q * {columns}u + local];"
  , "    }" ] ++
  (emitAtomicAdd .f32 words "mine" "total").map ("  " ++ ·) ++
  [ "  }"
  , "  workgroupBarrier();"
  , "  used = 0u;"
  , "}" ]

/--
Lines that give `values`, each with the word that it goes to, to the group, which adds them up.
-/
def putInRow (columns : Nat) (address : Code) (values : List (String × DType × Code))
  : EmitM Unit := do
  let count := values.length
  let effect (text : String) (uses : List String := []) : EmitM Unit := write (.line none text uses)
  effect s!"if (used + {count}u > {columns}u) \{ settle(local); }"
  for ((word, _, x), i) in values.zipIdx do
    effect s!"rows[local * {columns}u + used + {i}u] = {x.text};" [x.text]
    -- This thread will add up one of the columns, if there are so many.
    effect s!"if (local == used + {i}u) \{ mine = {word}; }" [address.text]
  effect s!"used = used + {count}u;"

end Glean.Lower

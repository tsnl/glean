import Five
import Glean.Lower.Compile
import Glean.Grad
import Glean.Print
import Glean.Std.Image
import Glean.Std.Train

open Glean Glean.Numbers

namespace Tests

/-!
Tests of `Glean`. The host works out what a program gives by what each term says, in 64 bits
(`Glean.run`). What a device gives is held to that, and slopes are held to what changes when an
input moves a little.
-/

--
-- Values
--

/-- All numbers of `x`, one after another. -/
private def numbers (t : Ty) (x : t.Host) : Array Float := go t x #[]
where
  go : (t : Ty) → t.Host → Array Float → Array Float
    | .num .f32, x, xs => xs.push x
    | .num .i32, x, xs => xs.push (Int32.toFloat x)
    | .num .u32, x, xs => xs.push (UInt32.toFloat x)
    | .unit, _, xs => xs
    | .pair s t, x, xs => go t x.2 (go s x.1 xs)
    | .array _ t, x, xs => Vector.foldl (fun xs x => go t x xs) xs x

abbrev RandomM := StateM StdGen

def random {α : Type} (seed : Nat) (x : RandomM α) : α :=
  (x.run (mkStdGen seed)).1

def below (count : Nat) : RandomM Nat :=
  modifyGet fun gen => randNat gen 0 (count - 1)

/-- A value with every float between 0.2 and 1.2, and every integer 0. -/
def someFloats (t : Ty) : RandomM t.Host :=
  t.mapFloats (fun _ => return 0.2 + (← below (2 ^ 40)).toFloat / (2 ^ 40 : Nat).toFloat) t.zero

def someInts (n bound : Nat) : RandomM (Vector Int32 n) :=
  (Vector.replicate n ()).mapM fun _ => return (← below bound).toInt32

/-- `n` rows of up to `most` numbers below `bound`, in an array of `room`. -/
private def someRows {n room : Nat} (most bound : Nat)
  : RandomM (Vector Int32 n × Vector Int32 n × Vector Int32 room) := do
  let count ← someInts n (min most (room / n) + 1)
  let first := Vector.ofFn fun (i : Fin n) => (count.toList.take i).foldl (· + ·) 0
  return (first, count, ← someInts room bound)

--
-- Checks
--

/--
How far `made` is from `wanted` where it is furthest, as a part of the largest number that is in the
same array, or among those that are in none. Integers have to be the same.
-/
private def distance (t : Ty) (wanted made : t.Host) : Float :=
  let integers (x : t.Host) : Array Float := numbers t (t.mapFloats (M := Id) (fun _ => 0) x)
  if integers wanted != integers made then 1 / 0 else
  let (wanted, made) := (numbers t wanted, numbers t made)
  let apart (x y : Float) : Float :=
    if x == y then 0 else if (x - y).isNaN then 1 / 0 else (x - y).abs
  let furthest (first count : Nat) : Float :=
    let own := wanted.extract first (first + count)
    let largest := own.foldl (fun most x => max most x.abs) 0.01
    (own.zipWith apart (made.extract first (first + count))).foldl max 0 / largest
  (t.components.foldl (init := (0, 0)) fun (most, first) t =>
    (max most (furthest first t.words), first + t.words)).1

def checkOnDevice {α β : Type} [Value α] [Value β] (device : Runtime.Device)
    (name : String) (f : α → β) (x : (Value.ty α).Host) (tolerance : Float := 1e-5)
  : IO Unit := do
  let wanted := run f x
  let made ← (← (← device.compile f) (← device.put x)).get
  let apart := distance _ wanted made
  unless apart < tolerance do
    let shown (x : (Value.ty β).Host) := (numbers _ x).toList.take 12
    throw (.userError s!"{name}: {shown made}, not {shown wanted}: {apart} apart")

/-- `f`, and what a slope of all that it makes gives back. -/
def checkBoth {α β : Type} [Value α] [Value β] (device : Runtime.Device)
    (name : String) (f : α → β) (x : (Value.ty α).Host) (tolerance : Float := 1e-5)
  : IO Unit := do
  checkOnDevice device name f x tolerance
  let weights := random 77 (someFloats (Value.ty β))
  checkOnDevice device s!"the slopes of {name}" (fun (x, slope) => pull f x slope) (x, weights)
    tolerance

/--
How many of the slopes that `f` gives back for `weights` could be told from small steps, and what is
wrong with one. A step that is a quarter as long has to say the same, or something jumps nearby.
-/
private def judgeSlopes {α β : Type} [Value α] [Value β] (f : α → β)
    (x : (Value.ty α).Host) (weights : (Value.ty β).Host) (places : List Nat → List Nat := id)
  : Nat × Option String :=
  let floats := (Value.ty β).floats
  let made (x : (Value.ty α).Host) : Float :=
    ((floats (run f x)).zipWith (· * ·) (floats weights)).foldl (· + ·) 0
  let moved (place : Nat) (step : Float) : (Value.ty α).Host :=
    let move (value : Float) : StateM Nat Float :=
      modifyGet fun i => (if i == place then value + step else value, i + 1)
    ((Value.ty α).mapFloats move x |>.run 0).1
  let slopes := (Value.ty α).floats (run (fun (x, slope) => pull f x slope) (x, weights))
  let size := (floats (run f x)).foldl (fun most value => max most value.abs) 0.01
  let judged := (places (List.range slopes.size)).filterMap fun place =>
    let across (step : Float) := (made (moved place step) - made (moved place (-step))) / (2 * step)
    let slopeBy (step : Float) := (4 * across step - across (2 * step)) / 3
    let (coarse, fine, slope) := (slopeBy 1e-3, slopeBy 2.5e-4, slopes[place]!)
    let isNear (a b : Float) : Bool := (a - b).abs ≤ 1e-6 * (size + a.abs + b.abs)
    if !isNear coarse fine then none else
    some (if isNear slope fine then none else some s!"slope {place} is {slope}, not {fine}")
  (judged.length, judged.findSome? id)

def checkSlopes {α β : Type} [Value α] [Value β] (name : String) (f : α → β)
    (x : (Value.ty α).Host)
  : IO Unit := do
  let weights := random 1 (someFloats (Value.ty β))
  -- All if there are few, or else some of them.
  let places (all : List Nat) : List Nat :=
    if all.length ≤ 40 then all else
      random 2 ((List.range 40).mapM fun _ => below all.length)
  let (judged, wrong) := judgeSlopes f x weights places
  if let some wrong := wrong then throw (.userError s!"{name}: {wrong}")
  if judged == 0 then throw (.userError s!"{name}: no slope could be judged")

/-- Hold `made` to what it has to be, by a rule that is not that of the program. -/
private def checkSame (name : String) (made wanted : List Float) (tolerance : Float := 1e-6)
  : IO Unit := do
  let isNear (x y : Float) : Bool := x == y || (x - y).abs ≤ tolerance * max 1 y.abs
  unless made.length == wanted.length && (made.zipWith isNear wanted).all id do
    throw (.userError s!"{name}: {made}, not {wanted}")

--
-- Numbers
--

-- Numbers in no array are in one buffer, so that is not of one of them.
example : ¬ AreApart f32 f32 := by decide
example : AreApart f32 (f32 × f32[3]) := by rfl

private def upTo5 (x : f32) : f32 := loop (most := 9) y from x until lt 5 y => y + 1

#guard (upTo5 (.var 0 _)).pretty.splitOn "\n" ==
  [ "let t0 :=", "  loop x2 from x0 for x1 < 9, 9 =>", "    until 5.000000 < x2"
  , "    x2 + 1.000000", "t0.2[t0.1]" ]

private def checkNumbers (device : Runtime.Device) : IO Unit := do
  let floats : Vector Float 8 := #v[2.7, -2.7, 0.5, 3e9, -3e9, 5e9, 2147483648, -1]
  let unsigned : Vector UInt32 3 := #v[7, 3000000000, 4294967295]
  checkOnDevice device "floats as integers"
    (fun x : f32[8] => ((for i => cast .i32 x[i], for i => cast .u32 x[i]) : i32[8] × Arr 8 u32))
    floats
  checkOnDevice device "integers as others"
    (fun x : Arr 3 u32 × i32[3] =>
      ((for i => cast .i32 x.1[i], for i => cast .u32 x.2[i], for i => bitcast .i32 x.1[i],
          for i => cast .f32 x.1[i], for i => x.1[i] / 3 * 2 - x.1[(i : i32) + 1], for i => -x.2[i])
        : i32[3] × Arr 3 u32 × i32[3] × f32[3] × Arr 3 u32 × i32[3]))
    (unsigned, (#v[5, -5, -2147483648] : Vector Int32 3))
  let functions (x : f32) : f32 × f32 × f32 × f32 × f32 :=
    (log x, sqrt x, exp x, abs (0.2 - x), maximum x (x * x) / minimum x 0.9)
  checkSlopes "functions of a number" functions (0.7 : Float)
  checkBoth device "functions of a number" functions (0.7 : Float)
  checkSame "an integer that wraps around"
    [Int32.toFloat (run (fun x : i32 => x + 3000000000) (0 : Int32)),
      Int32.toFloat (run (fun x : i32 => x + (3000000000 : Nat)) (0 : Int32))]
    [-1294967296, -1294967296]
  -- The compiler knows what an index can be, and not more than that.
  checkOnDevice device "squares that wrap around"
    (fun x : i32 => x + sum (for i => lt (i * i) (0 : i32) : i32[50000])) (0 : Int32)
  checkOnDevice device "a place that wraps around"
    (fun x : f32[4] => loop (most := 1) y from x until (0 : i32) =>
      for i => y[i * 1073741824 / 1073741824])
    (#v[1, 2, 3, 4] : Vector Float 4)

/-- Values that are many numbers, in the library and on their way to a device and back. -/
private def checkValues (device : Runtime.Device) : IO Unit := do
  let x : Float × Vector Float 2 × Int32 × Vector Float 0 := (1, #v[2, 3], 4, #v[])
  let put ← device.put (α := f32 × f32[2] × i32 × f32[0]) x
  checkSame "a value on a device" (numbers _ (← put.get)).toList [1, 2, 3, 4]
  checkSame "its first" [← put.fst.get] [1]
  checkSame "the last of it" (numbers _ (← put.snd.snd.fst.get)).toList [4]
  checkSame "two of it" (numbers _ (← (put.snd.fst.pair put.fst).get)).toList [2, 3, 1]
  let scaled := run (fun x : f32[3] × f32 × i32 => Value.scale 2 x)
    ((#v[1, 2, 3] : Vector Float 3), (4 : Float), (5 : Int32))
  checkSame "scaled" (numbers _ scaled).toList [2, 4, 6, 8, 5]
  let image : Vector (Vector (Vector Float 1) 5) 5 := .replicate 5 (.replicate 5 #v[1])
  let blurred : Vector (Vector (Vector Float 1) 5) 5 :=
    run (fun x : f32[5, 5, 1] => blur (gaussianWindow 3 1) x) image
  checkSame "the blur of an even image" blurred[2][2].toList [1]
  let twice (x : f32) : f32 :=
    ((List.range 2).foldl (init := (x, 0)) fun (x, v) _ => momentum 0.1 0.5 x (1 : f32) v).1
  checkSame "two steps by momentum" [run twice (1 : Float)] [1 - 0.1 - 0.1 * 1.5]
  -- Along a gradient that stays as it is, Adam goes on by its rate, from the first step on.
  let walk (x : f32) : f32 :=
    let next (taken : i32) (state : f32 × Adam f32) :=
      state.2.step 0.1 taken state.1 (0.3 : f32)
    (statesOf 4 4 (x, { mean := 0, square := 0 }) next).last.1
  checkSame "four steps of Adam" [run walk (1 : Float)] [0.6]
  checkBoth device "four steps of Adam" walk (1 : Float)

--
-- The examples
--

private def checkArrays (device : Runtime.Device) : IO Unit := do
  checkSlopes "matmul" (fun (a, b) => Five.matmul (n := 3) (k := 4) (m := 5) a b)
    (random 1 (someFloats _))
  checkBoth device "matmul" (fun (a, b) => Five.matmul (n := 30) (k := 40) (m := 50) a b)
    (random 1 (someFloats _))
  -- Large parts of these slopes cancel, and of those of attention.
  checkBoth device "softmax" (Five.softmax (n := 200)) (random 2 (someFloats _)) 1e-4
  checkSlopes "attention"
    (fun (q, k, v) => Five.attention (n := 3) (m := 5) (k := 4) (c := 2) q k v)
    (random 2 (someFloats _))
  checkBoth device "attention"
    (fun (q, k, v) => Five.attention (n := 10) (m := 70) (k := 8) (c := 4) q k v)
    (random 2 (someFloats _)) 1e-4
  checkSlopes "blur" (fun (weights, image) => Five.blur (k := 3) (n := 7) (m := 6) weights image)
    (random 3 (someFloats _))
  checkBoth device "blur"
    (fun (weights, image) => Five.blur (k := 5) (n := 40) (m := 30) weights image)
    (random 3 (someFloats _))

private def checkLists (device : Runtime.Device) : IO Unit := do
  checkSlopes "draw"
    (fun (splats, first, count, all) =>
      Five.draw (down := 2) (across := 2) (size := 2) (splats := 9) (room := 300) splats
        { first, count, all })
    (random 5 (someFloats _), random 4 (someRows 70 9))
  checkBoth device "draw"
    (fun (splats, first, count, all) =>
      Five.draw (down := 4) (across := 4) (size := 4) (splats := 90) (room := 3000) splats
        { first, count, all })
    (random 5 (someFloats _), random 4 (someRows 170 90))
  -- As long as it says, a list is folded at once, or in parts, or in parts of parts.
  for (most, count) in [(1, 1), (5, 0), (5, 3), (64, 64), (65, 65), (300, 299), (5000, 71)] do
    checkSlopes s!"{count} of {most} layers"
      (fun (layers, count) => (slice layers 0 count).fold Five.over most
        : Arr most Five.Layer × i32 → Five.Layer)
      (random 10 (someFloats _), count.toInt32)
  let times {n m room : Nat} (x : f32[room] × f32[m] × i32[n] × i32[n] × i32[room]) : f32[n] :=
    let (values, x, first, count, columns) := x
    let all : Arr room Five.Entry := for i => { column := columns[i], value := values[i] }
    Five.sparseTimes { first, count, all } x
  -- One thread adds up a short list, and many a long one.
  for count in [1, 512, 513, 5000] do
    checkOnDevice device s!"the sum of {count}" (fun x : Arr count f32 => sum x)
      (.replicate count 1 : Vector Float count)
  checkSlopes "sparseTimes" (times (n := 6) (m := 8) (room := 30))
    (random 7 (someFloats _), random 8 (someFloats _), random 6 (someRows 5 8))
  checkBoth device "sparseTimes" (times (n := 60) (m := 80) (room := 600))
    (random 7 (someFloats _), random 8 (someFloats _), random 6 (someRows 10 80))

/-- What is put together, by threads that add to the same places. -/
private def checkPlaces (device : Runtime.Device) : IO Unit := do
  checkBoth device "a histogram for each row"
    (fun (weight, cell, count) =>
      for r =>
        let row : f32[2] := sum (Glean.Seq.mk count fun k => oneHot cell[k] weight[r, k])
        for c => row[c] / sum row
      : f32[8, 5] × i32[5] × i32 → f32[8, 2])
    (random 14 (someFloats _), (#v[0, 1, 1, 0, 1] : Vector Int32 5), (5 : Int32))
  checkBoth device "a histogram of the sums of some"
    (fun (x, cell) =>
      sum (for i => sum (for j =>
        choose (lt x[i, j] 0.7) (oneHot cell[i] x[i, j]) (for _k => 0) : f32[6, 4]) : f32[9, 4])
      : f32[9, 6] × i32[9] → f32[4])
    (random 18 (someFloats _), random 19 (someInts 9 4))
  -- Each thread has a number for each of more places than a group has columns, or leaves some out.
  let spread (isIn : f32 → i32) : f32[3, 16] × i32[3] → f32[60] := fun (x, count) =>
    sum (for i => sum (for j =>
      let states := statesOf 40 count[i] x[i, j] fun _ y => 0.9 * y
      choose (isIn x[i, j])
        (sum (Glean.Seq.mk states.turns fun k => oneHot (7 * i + k) states.all[k])) (for _k => 0)
      : f32[16, 60]) : f32[3, 60])
  let given := (random 15 (someFloats (Value.ty f32[3, 16])), (#v[40, 17, 5] : Vector Int32 3))
  checkOnDevice device "more places than a group has columns" (spread fun _ => 1) given
  checkOnDevice device "threads that leave places out" (spread (lt 0.7)) given
  -- More threads than one row of workgroups has.
  let many := 4200000
  let made ← (← device.compile fun x : i32 =>
      (for i => i * x : i32[many])) (← device.put (3 : Int32))
  let ends ← (← device.compile fun x : i32[many] => (x[many - 1], x[(4194304 : i32)])) made
  checkSame "a large array" (numbers _ (← ends.get)).toList [12599997, 12582912]

private def checkSort (device : Runtime.Device) : IO Unit := do
  let keys : Vector Int32 900 := random 9 (someInts 900 256)
  let places := (Array.range 900).insertionSort fun i j => keys[i]! < keys[j]!
  let sorted : Vector Int32 900 := run (Five.argsort (n := 900) 8) keys
  unless sorted.toArray == places.map Nat.toInt32 do throw (.userError "argsort: not in order")
  checkOnDevice device "argsort" (Five.argsort (n := 900) 8) keys
  let lists (keys : i32[900]) : i32[256] × i32[256] × i32[900] :=
    let lists := Five.cellLists 8 keys
    (lists.first, lists.count, lists.all)
  let made : Vector Int32 256 × Vector Int32 256 × Vector Int32 900 := run lists keys
  let (first, count, all) := made
  for cell in [0:256] do
    let listed := (Array.range count[cell]!.toInt.toNat).map fun i =>
      all[first[cell]!.toInt.toNat + i]!
    let members := places.filter fun i => keys[i]! == cell.toInt32
    unless listed == members.map Nat.toInt32 do
      throw (.userError s!"cellLists: {listed} in cell {cell}, not {members}")
  checkOnDevice device "cellLists" lists keys

private def checkLoops (device : Runtime.Device) : IO Unit := do
  let scene : (Float × Float × Float) × Float × (Float × Float × Float) × (Float × Float × Float) :=
    ((0.3, -0.2, 4), 1.1, (0, 0, 0), (0.05, 0.02, 0.9987))
  let march := fun (ball, radius, eye, ray) => Five.march ball radius eye ray
  checkSlopes "march" march scene
  checkBoth device "march" march scene 1e-3
  checkSlopes "root" Five.root (2.7 : Float)
  checkBoth device "root" Five.root (2.7 : Float) 1e-3
  checkBoth device "an array as a state"
    (fun x : f32[4] => loop (most := 6) y from x until (0 : i32) =>
      for i => 0.5 * y[i] + 0.3 * y[i + 1] * y[0])
    (random 11 (someFloats _))
  checkBoth device "all states of a loop"
    (fun x : f32[2] => (statesOf 40 40 x fun _ y => for i => 0.9 * y[i] + 0.1 * y[1 - i]).all)
    (random 11 (someFloats _))
  checkBoth device "an array beside a number"
    (fun x : f32[5] × f32 =>
      let next : f32[5] × f32 → f32[5] × f32 := fun (y, z) => (for i => y[i] * z, z + 0.1 * y[2])
      loop (most := 4) y from x until (0 : i32) => next y)
    (random 12 (someFloats _))
  -- What goes over the turns of a loop is not that loop, and may end before it.
  checkBoth device "a loop that ends early, over the turns of another"
    (fun x : f32 =>
      let forth := statesOf 8 8 x fun _ y => 1.1 * y
      let next (k : i32) (y : f32) : f32 := y + forth.all[k]
      let along := statesOf 8 forth.turns x next fun k _ => lt 2 k
      (along.last, (statesOf 3 forth.turns x next).last, forth.last))
    (0.7 : Float)
  -- Two loops that differ only in when they end.
  let step (_ : i32) (y : f32) : f32 := 1.1 * y * y
  for (name, turns) in
      [ ("done", fun x : f32 => (statesOf 8 8 x step fun k _ => lt 2 k).turns)
      , ("most", fun x : f32 => (statesOf 3 8 x step).turns) ] do
    checkSlopes s!"a state before the turn that a loop with another `{name}` ends at"
      (fun x : f32 => (statesOf 8 8 x step).all[turns x]) (0.8 : Float)
  -- It is there only after the loop has got to it, which runs inside of the sum.
  let fixed (x : f32[5]) : f32 :=
    sum for i =>
      let states := statesOf 3 3 x[i] fun _ y => 1.5 * y * x[1]
      (states.all[(2 : i32)] + 2 * states.all[(3 : i32)]) * x[i]
  checkSlopes "a state before a fixed turn" fixed (random 13 (someFloats _))
  checkBoth device "a state before a fixed turn" fixed (random 13 (someFloats _))
  -- An array that a turn puts together has nothing of the turn before.
  checkBoth device "histograms inside of a loop"
    (fun (x, cell) =>
      let states := statesOf 4 4 x fun k y =>
        let moved : f32[5] := sum (for i => oneHot (cell[i] + k) y[i] : f32[5, 5])
        for i => 0.5 * moved[i] + 0.2 * y[0]
      (states.last, states.all)
      : f32[5] × i32[5] → f32[5] × f32[5, 5])
    (random 16 (someFloats _), (#v[0, 3, 1, 3, 2] : Vector Int32 5))
  -- For each row the loop runs once, and for more or for fewer turns than are asked for.
  let rows (x : f32[4, 3] × i32[4]) : f32[4, 7, 3] := for r =>
    (statesOf 6 x.2[r] x.1[r] fun k y => for i => 0.7 * y[i + 1] + 0.1 * cast .f32 k * y[i]).all
  let given := (random 17 (someFloats (Value.ty f32[4, 3])), (#v[0, 7, 3, 2] : Vector Int32 4))
  checkBoth device "all states of a loop for each row" rows given
  let groups := (Lower.planOf rows).toOption.map (·.dispatches.map (·.workgroups.x))
  unless groups == some #[1] do throw (.userError s!"four threads are in {groups} workgroups")

/--
What NVIDIA's driver got wrong until the compiler wrote it in another way: see
`docs/nvidia-select-bug.md` for the first, and `docs/nvidia-loops.md` for the other two, which read
the state before the last turn of a loop that ends early.
-/
private def checkDriver (device : Runtime.Device) : IO Unit := do
  let picked (given : i32[4] × i32[4] × i32[4]) : i32[4] :=
    let (x, y, mask) := given
    for i => choose mask[i] y[i] (choose (lt x[i] (1 : i32)) y[i] x[i])
  let given : Vector Int32 4 × Vector Int32 4 × Vector Int32 4 :=
    (#v[0, 2, 0, 2], #v[5, 6, 7, 8], #v[0, 0, 1, 1])
  checkOnDevice device "a choice in a choice" picked given
  -- Remembered in an array of arrays, the state was 0.
  checkOnDevice device "a state that is an array, of a loop that ends early"
    (fun x : f32 =>
      let start : i32 × f32[1] := (1, for _i => x)
      let states := statesOf 2 2 start
        (fun _ (n, y) => (sum (Glean.Seq.mk (n + 1) fun i => i), y))
        (fun k (n, _) => lt (k + n) (k * 2))
      states.all[states.turns - 1].2)
    (0.6 : Float)
  -- With the last state stored after the loop, the one before it was the last one too.
  checkOnDevice device "the state before the last, of a loop that can end early"
    (fun x : f32 × i32 =>
      let states := statesOf 1 1 x.1 (fun _ y => 0.5 * y) (fun k _ => lt x.2 k)
      states.all[states.turns - 1])
    ((0.6 : Float), (1 : Int32))

/--
What is used twice again and again is twice as much to write down each time, but no more work. What
is too much for a thread is refused.
-/
private def checkCompiling : IO Unit := do
  let hash (i : i32) : i32 :=
    (List.range 60).foldl (init := i) fun (h : i32) (k : Nat) => (h + h + k) % 61
  let doubled (x : f32[3]) : f32[3] :=
    (List.range 60).foldl (init := for i => x[i]) fun x _ => Value.plus x x
  let plan := Lower.planOf fun x : f32[3] =>
    ((for i => lt 7 (hash i), pull doubled x x) : i32[64] × f32[3])
  let _ ← IO.ofExcept plan
  let smoothed (n : Nat) (x : f32[n]) : f32[n] :=
    loop (most := 3) y from x until (0 : i32) => for i => 0.5 * y[i] + 0.5 * y[i + 1]
  if (Lower.planOf (smoothed 5000)) matches .ok _ then
    throw (.userError "a thread has all of a state of 5000 numbers")

--
-- Random programs
--

/--
A random number below `n`. A function of a place is called more than once, so this has no state.
-/
private def pick (seed n : Nat) : Nat :=
  let x := (seed.toUInt64 + 0x9E3779B97F4A7C15) * 0xBF58476D1CE4E5B9
  let x := (x ^^^ (x >>> 30)) * 0x94D049BB133111EB
  ((x ^^^ (x >>> 31)) % n.toUInt64).toNat

/-- The seed of the part `k` of what `seed` makes. -/
private def part (seed k : Nat) : Nat :=
  pick (seed * 31 + k) (2 ^ 50)

/-- One of `xs`. -/
private def oneOf {α : Type} [Inhabited α] (seed : Nat) (xs : List α) : α :=
  xs[pick seed (max 1 xs.length)]?.getD default

private abbrev F : Ty := .num .f32
private abbrev I : Ty := .num .i32
private abbrev U : Ty := .num .u32

private instance : Inhabited Ty := ⟨F⟩

private partial def someType (seed fuel : Nat) : Ty :=
  let sub (k : Nat) := someType (part seed k) (fuel - 1)
  match pick (part seed 0) (if fuel == 0 then 2 else 6) with
  | 0 => F
  | 1 => oneOf (part seed 1) [F, F, F, I, I, U]
  | 2 | 3 => .pair (sub 2) (sub 3)
  | _ => .array (oneOf (part seed 4) [1, 2, 3, 4, 1, 2, 3, 4, 0, 16]) (sub 5)

/-- The parts of `x` that are of type `t`. -/
private partial def partsOf (t : Ty) (x : AnyTerm) : List (Term t) :=
  let here := if same : x.t = t then [same ▸ x.term] else []
  match x with
  | @AnyTerm.mk (.pair _ _) x => here ++ partsOf t ⟨x.first⟩ ++ partsOf t ⟨x.second⟩
  | _ => here

private partial def arraysOf (t : Ty) (x : AnyTerm) : List ((n : Nat) × Term (.array n t)) :=
  match x with
  | @AnyTerm.mk (.pair _ _) x => arraysOf t ⟨x.first⟩ ++ arraysOf t ⟨x.second⟩
  | @AnyTerm.mk (.array n s) x => if same : s = t then [⟨n, same ▸ x⟩] else []
  | _ => []

private def arrayOf {t : Ty} (n : Nat) (f : i32 → Term t) : Term (.array n t) :=
  (Arr.of (n := n) fun i => f i).term

private def sumOf {t : Ty} (count : i32) (f : i32 → Term t) : Term t :=
  sum (Glean.Seq.mk count f)

private def isLess (x y : i32) : i32 :=
  lt x y

/-- `x` with its floats times `factor`, so that no program makes large ones. -/
private def scaled (factor : Float) : {t : Ty} → Term t → Term t
  | .num .f32, x => .two .mul (.lit (d := .f32) factor.toFloat32) x
  | .pair _ _, x => .pair (scaled factor x.first) (scaled factor x.second)
  | .array n _, x => arrayOf n fun i => scaled factor (.get x i)
  | _, x => x

/-
Whatever makes a value of a type may be picked where one is needed, so that all constructs meet at
all types. `known` is what a program has at hand: what it is given, and the variables around.
-/
mutual
  private partial def someTerm (t : Ty) (seed fuel : Nat) (known : List AnyTerm) : Term t :=
    let sub (k : Nat) (t : Ty) (more : List AnyTerm := []) : Term t :=
      someTerm t (part seed k) (fuel - 1) (more ++ known)
    let held := known.flatMap (partsOf t)
    let leaf := someLeaf t seed known
    let one := if held.isEmpty then leaf else oneOf (part seed 2) held
    if fuel == 0 then if pick (part seed 1) 6 == 0 then leaf else one else
    match pick (part seed 0) 16 with
    | 0 => one
    | 1 => .choose (isLess (sub 3 I) (sub 4 I)) (sub 5 t) (sub 6 t)
    | 2 | 3 =>
      let i := somePlace (part seed 5) known
      -- An element of what is there, or of an array that is made here.
      let arrays := known.flatMap (arraysOf t)
      match arrays[pick (part seed 4) (max 1 arrays.length)]?, pick (part seed 3) 2 with
      | some ⟨_, xs⟩, 1 => .get xs i
      | _, _ => .get (sub 4 (.array (oneOf (part seed 7) [1, 2, 3, 5, 1, 2, 3, 5, 0]) t)) i
    | 4 => sumOf (.int (oneOf (part seed 7) [1, 2, 3, 5])) fun i => scaled 0.5 (sub 3 t [⟨i⟩])
    | 5 => sumOf (somePlace (part seed 7) known) fun i => scaled 0.5 (sub 3 t [⟨i⟩])
    | 6 | 7 => someLoop t seed fuel known
    | 8 =>
      let s := someType (part seed 7) 1
      if pick (part seed 8) 2 == 0 then (sub 3 (.pair t s)).first else (sub 3 (.pair s t)).second
    | 9 | 10 =>
      -- Something that is made once, and used wherever.
      let made : AnyTerm := ⟨sub 3 (someType (part seed 7) 1)⟩
      sub 5 t [made, made]
    | _ => someMade t seed fuel known

  /-- What makes nothing else. -/
  private partial def someLeaf (t : Ty) (seed : Nat) (known : List AnyTerm) : Term t :=
    match t with
    | .num .f32 => .lit (d := .f32) (0.3 + (pick (part seed 30) 10).toFloat32 / 10)
    | .num .i32 => .int (pick (part seed 30) 5)
    | .num .u32 => .lit (d := .u32) (oneOf (part seed 30) [0, 1, 2, 3000000000])
    | .unit => .unit
    | .pair s t => .pair (someTerm s (part seed 31) 0 known) (someTerm t (part seed 32) 0 known)
    | .array n t => arrayOf n fun i => someTerm t (part seed 33) 0 (⟨i⟩ :: known)

  /-- A place, or a count: small, and often one of a loop, or next to one, or what the data says. -/
  private partial def somePlace (seed : Nat) (known : List AnyTerm) : i32 :=
    let held := known.flatMap (partsOf I)
    let one (k : Nat) : i32 := if held.isEmpty then .int 1 else oneOf (part seed k) held
    match pick (part seed 40) 12 with
    | 0 => .int (pick (part seed 41) 6)
    | 1 | 2 | 3 => one 41
    | 4 => one 41 + 1
    | 5 => one 41 - 1
    | 6 => one 41 + one 42
    | 7 => 2 - one 41
    | 8 => choose (lt (one 41) (one 42)) (one 43) (.int (pick (part seed 44) 4))
    | _ => someData (part seed 45) known (one 41)

  /-- What the data has at `i`. -/
  private partial def someData (seed : Nat) (known : List AnyTerm) (i : i32) : i32 :=
    let arrays := known.flatMap (arraysOf I)
    match arrays[pick seed (max 1 arrays.length)]? with
    | some ⟨_, xs⟩ => .get xs i
    | none => i

  /--
  What is asked of a loop with a `t` in its state, and maybe something beside it: a part of what it
  goes through, or whatever makes a `t` of all that, and of another loop that is much like it.
  -/
  private partial def someLoop (t : Ty) (seed fuel : Nat) (known : List AnyTerm) : Term t :=
    let place (k : Nat) (more : List AnyTerm := []) : i32 := somePlace (part seed k) (more ++ known)
    let s := if pick (part seed 7) 2 == 0 then t else .pair t (someType (part seed 8) 1)
    let own (x : Term s) : Term t := (partsOf t ⟨x⟩).headD (.zero t)
    let most := oneOf (part seed 9) [0, 1, 2, 4]
    let count := if pick (part seed 10) 2 == 0 then .int most else place 11
    let start := someTerm s (part seed 12) (fuel - 1) known
    let next (k : i32) (x : Term s) : Term s :=
      scaled 0.5 (someTerm s (part seed 13) (fuel - 1) (⟨x⟩ :: ⟨k⟩ :: known))
    let done (which : Nat) (k : i32) (x : Term s) : i32 :=
      if pick (part seed which) 2 == 0 then 0 else lt (place (which + 1) [⟨x⟩, ⟨k⟩]) (k * 2)
    let states := statesOf (α := Term s) most count start next (done 14)
    let asked {most : Nat} (states : States most (Term s)) : List AnyTerm :=
      [⟨states.turns⟩, ⟨states.all.term⟩, ⟨states.all.term⟩, ⟨states.last⟩]
    let whatever (all : List AnyTerm) : Term t :=
      someTerm t (part seed 20) (fuel - 1) (all ++ known)
    match pick (part seed 16) 8 with
    | 5 => whatever (asked states)
    | 6 =>
      -- One that differs at most in when it ends.
      let twin := statesOf (α := Term s) (oneOf (part seed 21) [most, 2, 5]) count start next
        (done 22)
      whatever (asked states ++ asked twin)
    | 7 =>
      -- One that goes over the turns of the first, and asks for its states.
      let along := statesOf (α := Term s) (oneOf (part seed 21) [most, most, 5]) states.turns start
        (fun k x =>
          let turn := if pick (part seed 24) 3 == 0 then states.turns - 1 - k else k
          scaled 0.5 (Value.plus states.all[turn] (next k x)))
        (done 25)
      whatever (asked states ++ asked along)
    | 0 => own states.last
    | 1 => own states.all[place 17]
    | 2 => own states.all[states.turns - 1]
    | 3 => own states.all[states.turns - 1 - place 17]
    | _ =>
      -- Over its turns, or over more than it can have.
      let count := if pick (part seed 19) 3 == 0 then .int (most + 2) else states.turns
      sumOf count fun k =>
        let x := own states.all[if pick (part seed 18) 2 == 0 then k else states.turns - 1 - k]
        -- So that it matters which state is added when.
        .choose (isLess k 1) x (scaled 0.5 x)

  /-- What only values of a type like `t` are made by. -/
  private partial def someMade (t : Ty) (seed fuel : Nat) (known : List AnyTerm) : Term t :=
    let sub (k : Nat) (t : Ty) (more : List AnyTerm := []) : Term t :=
      someTerm t (part seed k) (fuel - 1) (more ++ known)
    let place (k : Nat) (more : List AnyTerm := []) : i32 := somePlace (part seed k) (more ++ known)
    match t with
    | .num .f32 =>
      let (x, y) : f32 × (Unit → f32) := (sub 21 F, fun _ => sub 22 F)
      let made : f32 := match pick (part seed 20) 11 with
        | 0 | 1 => x + y ()
        | 2 | 3 => x * y ()
        | 4 => x - y ()
        | 5 => exp (-(x * x))
        | 6 => x / (1 + x * x)
        | 7 => log (1 + x * x)
        | 8 => sqrt (1 + x * x)
        | 9 => 0.1 * cast .f32 (sub 23 I : i32)
        | _ =>
          -- The slope of something in here, with respect to something in here.
          let f (x : f32) : f32 := someTerm F (part seed 22) (min 2 (fuel - 1)) (⟨x⟩ :: known)
          if fuel < 2 then x else 0.2 * grad f x
      made
    | .num .i32 =>
      let (i, j) : i32 × (Unit → i32) := (sub 21 I, fun _ => sub 22 I)
      let made : i32 := match pick (part seed 20) 8 with
        | 0 | 1 => i + j ()
        | 2 => i - j ()
        | 3 => i * pick (part seed 23) 4
        | 4 => i % 3
        | 5 => cast .i32 (sub 24 U / (1000000000 : u32) : u32)
        | 6 => lt (sub 24 U : u32) (sub 25 U)
        | _ => i / 2
      made
    | .num .u32 =>
      let (x, y) : u32 × (Unit → u32) := (sub 21 U, fun _ => sub 22 U)
      let made : u32 := match pick (part seed 20) 6 with
        | 0 => x + y ()
        | 1 => x - y ()
        | 2 => x * 3
        | 3 => x / y ()
        | 4 => cast .u32 (sub 23 I : i32)
        | _ => bitcast .u32 (sub 23 I : i32)
      made
    | .unit => .unit
    | .pair s t => .pair (sub 21 s) (sub 22 t)
    | .array n t => match pick (part seed 20) 8 with
      | 0 | 1 | 2 => arrayOf n fun i => sub 21 t [⟨i⟩]
      | 3 => .oneHot (place 21) (sub 22 t)
      | 4 => .add (sub 21 (.array n t)) (sub 22 (.array n t))
      | 5 => sumOf (.int (oneOf (part seed 23) [1, 2, 3, 5])) fun j =>
        .oneHot (place 21 [⟨j⟩]) (scaled 0.5 (sub 22 t [⟨j⟩]))
      | 6 =>
        -- By two loops, the second as long as the first says, to places next to each other.
        sumOf (.int (oneOf (part seed 23) [2, 3, 5, 16])) fun i =>
          let count := if pick (part seed 24) 2 == 0 then .int 3 else place 25 [⟨i⟩]
          sumOf count fun j =>
            let data := someData (part seed 28) known
            let target : i32 := match pick (part seed 26) 9 with
              | 0 => i + j
              | 1 => j - i
              | 2 => i - j + 1
              | 3 => j
              | 4 => i
              | 5 => place 27 [⟨j⟩, ⟨i⟩]
              | 6 | 7 => data j
              | _ => data (i + j)
            .oneHot target (scaled 0.2 (sub 22 t [⟨j⟩, ⟨i⟩]))
      | _ => someSpread n t seed fuel known

  /--
  Put together by enough threads for a group, each of which goes through a loop of its own, at
  places that some of them share.
  -/
  private partial def someSpread (n : Nat) (t : Ty) (seed fuel : Nat) (known : List AnyTerm)
    : Term (.array n t) :=
    let sub (k : Nat) (t : Ty) (more : List AnyTerm) : Term t :=
      someTerm t (part seed k) (fuel - 1) (more ++ known)
    let place (k : Nat) (more : List AnyTerm) : i32 := somePlace (part seed k) (more ++ known)
    sumOf 3 fun i => sumOf 16 fun j =>
      let start : f32 := sub 26 F [⟨j⟩, ⟨i⟩] + 0.1 * cast .f32 j
      let states := statesOf 3 (place 23 [⟨i⟩]) start fun _ y => 0.5 * y
      sumOf states.turns fun k =>
        let data := someData (part seed 25) known
        let target : i32 := match pick (part seed 24) 6 with
          | 0 | 1 => data i + k
          | 2 => data (j + k)
          | 3 => data (i + j / 8)
          | 4 => place 21 [⟨i⟩, ⟨j⟩, ⟨k⟩]
          | _ => place 21 [⟨i⟩, ⟨k⟩]
        .oneHot target (scaled 0.1 (sub 22 t [⟨states.all[k]⟩, ⟨j⟩, ⟨i⟩]))
end

/-- What random programs are given. -/
private abbrev Given : Ty :=
  .pair F (.pair (.array 4 F) (.pair (.array 3 (.pair F (.array 2 F))) (.array 4 I)))

private def outputOf (seed : Nat) : Ty :=
  if seed % 4 == 1 then .array 5 (oneOf (part seed 1) [F, F, .pair F F]) else
  someType (part seed 1) 2

/-- Every other one is a loop at the top, and every fourth one is put together by many threads. -/
private def someProgram (seed fuel : Nat) (x : Term Given) : Term (outputOf seed) :=
  match seed % 4, outputOf seed with
  | 1, .array n t => someSpread n t (part seed 2) fuel [⟨x⟩]
  | 1, t | 3, t => someTerm t (part seed 2) fuel [⟨x⟩]
  | _, t => someLoop t (part seed 2) fuel [⟨x⟩]

/-- `t` with small numbers, some of them negative, and integers around 0 and 3. -/
private def filled (t : Ty) : t.Host :=
  (go t 0).1
where
  go : (t : Ty) → Nat → t.Host × Nat
    | .num .f32, i =>
      (#[0.6, 0.5, -0.4, 0.9, 0.2, 0.35, -0.7, 0.45, 0.8, -0.25][i % 10]!, i + 1)
    | .num .i32, i => (#[2, 0, 1, 3, -1][i % 5]!, i + 1)
    | .num .u32, i => (#[1, 4000000000, 0, 7][i % 4]!, i + 1)
    | .unit, i => ((), i)
    | .pair s t, i =>
      let (x, i) := go s i
      let (y, i) := go t i
      ((x, y), i)
    | .array n t, i =>
      (Vector.ofFn fun k : Fin n => (go t (i + k.val * t.words)).1, i + n * t.words)

/-- A program can read more buffers than a device binds, or remember more than a thread can. -/
private def isRefused (message : String) : Bool :=
  ["may bind no more than", "a thread would have"].any fun text =>
    (message.splitOn text).length > 1

/-- `count` random programs, each with its slopes. -/
private def checkRandom (device : Runtime.Device) (count : Nat) : IO Unit := do
  let mut (made, judged) := (0, 0)
  for seed in [0:count] do
    let fuel := 1 + seed % 3
    let f := someProgram seed fuel
    let (x, weights) : (Ty.pair Given (outputOf seed)).Host := filled _
    let whole (x : Term (.pair Given (outputOf seed))) := (f x.first, pull f x.first x.second)
    let wanted := numbers _ (run whole (x, weights))
    -- A device has fewer digits than the host.
    unless wanted.all fun x => x.isFinite && x.abs < 1e4 do continue
    let name := s!"random program {seed}"
    let (slopes, wrong) := judgeSlopes f x weights
    if let some wrong := wrong then throw (.userError s!"{name}: {wrong}")
    judged := judged + slopes
    match Lower.planOf whole with
    | .error message => unless isRefused message do throw (.userError s!"{name}: {message}")
    | .ok _ =>
      checkOnDevice device name whole (x, weights) 1e-4
      made := made + 1
  -- So that this cannot come to nothing without a word.
  unless count ≤ 2 * made && count ≤ judged do
    throw (.userError s!"of {count} random programs only {made} ran, with {judged} slopes")

/-- Check the examples, and `count` random programs. -/
def checkPrograms (device : Runtime.Device) (count : Nat) : IO Unit := do
  checkNumbers device
  checkValues device
  checkArrays device
  checkLists device
  checkPlaces device
  checkSort device
  checkLoops device
  checkCompiling
  checkDriver device
  checkRandom device count

end Tests

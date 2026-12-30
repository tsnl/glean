import Five
import Glean.Next.Compile
import Glean.Next.Grad

open Glean Glean.Next Glean.Next.Numbers

namespace NextTests

/-!
Tests of `Glean.Next`. The host works out what a program gives by what each term says, in 64 bits
(`Glean.Next.run`). What a device gives is held to that, and slopes are held to what changes when an
input moves a little.
-/

--
-- Values
--

/-- All numbers of `x`, one after another. -/
private def numbers (t : Next.Ty) (x : t.Host) : Array Float := go t x #[]
where
  go : (t : Next.Ty) → t.Host → Array Float → Array Float
    | .num .f32, x, xs | .num .f16, x, xs => xs.push x
    | .num .i32, x, xs => xs.push (Int32.toFloat x)
    | .num .u32, x, xs => xs.push (UInt32.toFloat x)
    | .unit, _, xs => xs
    | .pair s t, x, xs => go t x.2 (go s x.1 xs)
    | .array _ t, x, xs => Vector.foldl (fun xs x => go t x xs) xs x

private abbrev RandomM := StateM StdGen

private def random {α : Type} (seed : Nat) (x : RandomM α) : α :=
  (x.run (mkStdGen seed)).1

private def below (count : Nat) : RandomM Nat :=
  modifyGet fun gen => randNat gen 0 (count - 1)

/-- A value with every float between 0.2 and 1.2, and every integer 0. -/
private def someFloats (t : Next.Ty) : RandomM t.Host :=
  t.mapFloats (fun _ => return 0.2 + (← below (2 ^ 40)).toFloat / (2 ^ 40 : Nat).toFloat) t.zero

private def someInts (n bound : Nat) : RandomM (Vector Int32 n) :=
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

/-- How far `made` is from `wanted` where it is furthest, as a part of the largest number. -/
private def distance (wanted made : Array Float) : Float :=
  if wanted.size != made.size then 1 / 0 else
  let largest := wanted.foldl (fun most x => max most x.abs) 0.01
  let apart (x y : Float) : Float := if (x - y).isNaN then 1 / 0 else (x - y).abs
  (wanted.zipWith apart made).foldl max 0 / largest

private def checkOnDevice {α β : Type} [Next.Value α] [Next.Value β] (device : Runtime.Device)
    (name : String) (f : α → β) (x : (Value.ty α).Host) (tolerance : Float := 1e-5)
  : IO Unit := do
  let wanted := numbers _ (run f x)
  let made ← (← device.compileNext f) (← device.put x)
  let made := numbers _ (← made.get)
  unless distance wanted made < tolerance do
    throw (.userError s!"{name}: {made.toList.take 12}, not {wanted.toList.take 12}")

/-- `f`, and what a slope of all that it makes gives back. -/
private def checkBoth {α β : Type} [Next.Value α] [Next.Value β] (device : Runtime.Device)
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
private def judgeSlopes {α β : Type} [Next.Value α] [Next.Value β] (f : α → β)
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

private def checkSlopes {α β : Type} [Next.Value α] [Next.Value β] (name : String) (f : α → β)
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

--
-- The examples
--

private def checkArrays (device : Runtime.Device) : IO Unit := do
  checkSlopes "matmul" (fun (a, b) => Five.matmul (n := 3) (k := 4) (m := 5) a b)
    (random 1 (someFloats _))
  checkBoth device "matmul" (fun (a, b) => Five.matmul (n := 30) (k := 40) (m := 50) a b)
    (random 1 (someFloats _))
  -- Large parts of these slopes cancel.
  checkBoth device "softmax" (Five.softmax (n := 200)) (random 2 (someFloats _)) 1e-4
  checkSlopes "attention"
    (fun (q, k, v) => Five.attention (n := 3) (m := 5) (k := 4) (c := 2) q k v)
    (random 2 (someFloats _))
  checkBoth device "attention"
    (fun (q, k, v) => Five.attention (n := 10) (m := 70) (k := 8) (c := 4) q k v)
    (random 2 (someFloats _))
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
      (fun (layers, count) => (fold Five.over (slice layers 0 count) (most := most) : Five.Layer)
        : Arr most Five.Layer × i32 → Five.Layer)
      (random 10 (someFloats _), count.toInt32)
  let times {n m room : Nat} (x : f32[room] × f32[m] × i32[n] × i32[n] × i32[room]) : f32[n] :=
    let (values, x, first, count, columns) := x
    let all : Arr room Five.Entry := for i => { column := columns[i], value := values[i] }
    Five.sparseTimes { first, count, all } x
  checkSlopes "sparseTimes" (times (n := 6) (m := 8) (room := 30))
    (random 7 (someFloats _), random 8 (someFloats _), random 6 (someRows 5 8))
  checkBoth device "sparseTimes" (times (n := 60) (m := 80) (room := 600))
    (random 7 (someFloats _), random 8 (someFloats _), random 6 (someRows 10 80))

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
  checkBoth device "an array beside a number"
    (fun x : f32[5] × f32 =>
      let next : f32[5] × f32 → f32[5] × f32 := fun (y, z) => (for i => y[i] * z, z + 0.1 * y[2])
      loop (most := 4) y from x until (0 : i32) => next y)
    (random 12 (someFloats _))
  -- It is there only after the loop has got to it, which runs inside of the sum.
  checkBoth device "a state before a fixed turn"
    (fun x : f32[5] =>
      sum for i => (statesOf 3 3 x[i] fun _ y => 1.5 * y * x[1]).all[(2 : i32)] * x[i])
    (random 13 (someFloats _))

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
        (fun _ (n, y) => (sum (Next.Seq.mk (n + 1) fun i => i), y))
        (fun k (n, _) => lt (k + n) (k * 2))
      states.all[states.turns - 1].2)
    (0.6 : Float)
  -- With the last state stored after the loop, the one before it was the last one too.
  checkOnDevice device "the state before the last, of a loop that can end early"
    (fun x : f32 × i32 =>
      let states := statesOf 1 1 x.1 (fun _ y => 0.5 * y) (fun k _ => lt x.2 k)
      states.all[states.turns - 1])
    ((0.6 : Float), (1 : Int32))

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

private abbrev F : Next.Ty := .num .f32
private abbrev I : Next.Ty := .num .i32

private instance : Inhabited Next.Ty := ⟨F⟩

private partial def someType (seed fuel : Nat) : Next.Ty :=
  let sub (k : Nat) := someType (part seed k) (fuel - 1)
  match pick (part seed 0) (if fuel == 0 then 2 else 6) with
  | 0 => F
  | 1 => oneOf (part seed 1) [F, F, I]
  | 2 | 3 => .pair (sub 2) (sub 3)
  | _ => .array (oneOf (part seed 4) [1, 2, 3, 4, 1, 2, 3, 4, 0]) (sub 5)

/-- The parts of `x` that are of type `t`. -/
private partial def partsOf (t : Next.Ty) (x : AnyTerm) : List (Term t) :=
  let here := if same : x.t = t then [same ▸ x.term] else []
  match x with
  | @AnyTerm.mk (.pair _ _) x => here ++ partsOf t ⟨x.first⟩ ++ partsOf t ⟨x.second⟩
  | _ => here

private partial def arraysOf (t : Next.Ty) (x : AnyTerm) : List ((n : Nat) × Term (.array n t)) :=
  match x with
  | @AnyTerm.mk (.pair _ _) x => arraysOf t ⟨x.first⟩ ++ arraysOf t ⟨x.second⟩
  | @AnyTerm.mk (.array n s) x => if same : s = t then [⟨n, same ▸ x⟩] else []
  | _ => []

private def arrayOf {t : Next.Ty} (n : Nat) (f : i32 → Term t) : Term (.array n t) :=
  (Arr.of (n := n) fun i => f i).term

private def sumOf {t : Next.Ty} (count : i32) (f : i32 → Term t) : Term t :=
  sum (Next.Seq.mk count f)

private def isLess (x y : i32) : i32 :=
  lt x y

/-- `x` with its floats times `factor`, so that no program makes large ones. -/
private def scaled (factor : Float) : {t : Next.Ty} → Term t → Term t
  | .num .f32, x => .two .mul (.lit (d := .f32) factor.toFloat32) x
  | .pair _ _, x => .pair (scaled factor x.first) (scaled factor x.second)
  | .array n _, x => arrayOf n fun i => scaled factor (.get x i)
  | _, x => x

/-
Whatever makes a value of a type may be picked where one is needed, so that all constructs meet at
all types. `known` is what a program has at hand: what it is given, and the variables around.
-/
mutual
  private partial def someTerm (t : Next.Ty) (seed fuel : Nat) (known : List AnyTerm) : Term t :=
    let sub (k : Nat) (t : Next.Ty) (more : List AnyTerm := []) : Term t :=
      someTerm t (part seed k) (fuel - 1) (more ++ known)
    let held := known.flatMap (partsOf t)
    let leaf := someLeaf t seed known
    let one := if held.isEmpty then leaf else oneOf (part seed 2) held
    if fuel == 0 then if pick (part seed 1) 6 == 0 then leaf else one else
    match pick (part seed 0) 14 with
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
    | _ => someMade t seed fuel known

  /-- What makes nothing else. -/
  private partial def someLeaf (t : Next.Ty) (seed : Nat) (known : List AnyTerm) : Term t :=
    match t with
    | .num .f32 => .lit (d := .f32) (0.3 + (pick (part seed 30) 10).toFloat32 / 10)
    | .num .i32 => .int (pick (part seed 30) 5)
    | .num _ => .lit (DType.ofFloat 1)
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

  /-- A part of what a loop goes through, with a `t` in its state, and maybe something beside it. -/
  private partial def someLoop (t : Next.Ty) (seed fuel : Nat) (known : List AnyTerm) : Term t :=
    let place (k : Nat) (more : List AnyTerm := []) : i32 := somePlace (part seed k) (more ++ known)
    let s := if pick (part seed 7) 2 == 0 then t else .pair t (someType (part seed 8) 1)
    let own (x : Term s) : Term t := (partsOf t ⟨x⟩).headD (.zero t)
    let most := oneOf (part seed 9) [0, 1, 2, 4]
    let count := if pick (part seed 10) 2 == 0 then .int most else place 11
    let states := statesOf (α := Term s) most count (someTerm s (part seed 12) (fuel - 1) known)
      (fun k x => scaled 0.5 (someTerm s (part seed 13) (fuel - 1) (⟨x⟩ :: ⟨k⟩ :: known)))
      (fun k x => if pick (part seed 14) 2 == 0 then 0 else lt (place 15 [⟨x⟩, ⟨k⟩]) (k * 2))
    match pick (part seed 16) 5 with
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
  private partial def someMade (t : Next.Ty) (seed fuel : Nat) (known : List AnyTerm) : Term t :=
    let sub (k : Nat) (t : Next.Ty) (more : List AnyTerm := []) : Term t :=
      someTerm t (part seed k) (fuel - 1) (more ++ known)
    let place (k : Nat) (more : List AnyTerm := []) : i32 := somePlace (part seed k) (more ++ known)
    match t with
    | .num .f32 =>
      let (x, y) : f32 × (Unit → f32) := (sub 21 F, fun _ => sub 22 F)
      let made : f32 := match pick (part seed 20) 8 with
        | 0 | 1 => x + y ()
        | 2 | 3 => x * y ()
        | 4 => x - y ()
        | 5 => exp (-(x * x))
        | 6 => x / (1 + x * x)
        | _ =>
          -- The slope of something in here, with respect to something in here.
          let f (x : f32) : f32 := someTerm F (part seed 22) (min 2 (fuel - 1)) (⟨x⟩ :: known)
          if fuel < 2 then x else 0.2 * grad f x
      made
    | .num .i32 =>
      let (i, j) : i32 × (Unit → i32) := (sub 21 I, fun _ => sub 22 I)
      let made : i32 := match pick (part seed 20) 6 with
        | 0 | 1 => i + j ()
        | 2 => i - j ()
        | 3 => i * pick (part seed 23) 4
        | 4 => i % 3
        | _ => i / 2
      made
    | .num _ => .lit (DType.ofFloat 1)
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
      | _ =>
        -- By enough threads for a group, to places that some of them share.
        sumOf 3 fun i => sumOf 16 fun j =>
          let data := someData (part seed 25) known
          let target : i32 := match pick (part seed 24) 6 with
            | 0 | 1 => data i
            | 2 => data j
            | 3 => data (i + j / 8)
            | 4 => place 21 [⟨i⟩, ⟨j⟩]
            | _ => place 21 [⟨i⟩]
          .oneHot target (scaled 0.1 (sub 22 t [⟨j⟩, ⟨i⟩]))
end

/-- What random programs are given. -/
private abbrev Given : Next.Ty :=
  .pair F (.pair (.array 4 F) (.pair (.array 3 (.pair F (.array 2 F))) (.array 4 I)))

private def outputOf (seed : Nat) : Next.Ty :=
  someType (part seed 1) 2

/-- Every other one is a loop at the top. -/
private def someProgram (seed fuel : Nat) (x : Term Given) : Term (outputOf seed) :=
  let make := if seed % 2 == 0 then someLoop else someTerm
  make (outputOf seed) (part seed 2) fuel [⟨x⟩]

/-- `t` with small numbers, some of them negative, and integers around 0 and 3. -/
private def filled (t : Next.Ty) : t.Host :=
  (go t 0).1
where
  go : (t : Next.Ty) → Nat → t.Host × Nat
    | .num .f32, i | .num .f16, i =>
      (#[0.6, 0.5, -0.4, 0.9, 0.2, 0.35, -0.7, 0.45, 0.8, -0.25][i % 10]!, i + 1)
    | .num .i32, i => (#[2, 0, 1, 3, -1][i % 5]!, i + 1)
    | .num .u32, i => (1, i + 1)
    | .unit, i => ((), i)
    | .pair s t, i =>
      let (x, i) := go s i
      let (y, i) := go t i
      ((x, y), i)
    | .array n t, i =>
      (Vector.ofFn fun k : Fin n => (go t (i + k.val * t.words)).1, i + n * t.words)

/-- A program can read more buffers than a device binds, or remember more than a thread can. -/
private def isRefused (message : String) : Bool :=
  ["may bind no more than", "than a thread can remember"].any fun text =>
    (message.splitOn text).length > 1

/-- `count` random programs, each with its slopes. -/
private def checkRandom (device : Runtime.Device) (count : Nat) : IO Unit := do
  let mut (made, judged) := (0, 0)
  for seed in [0:count] do
    let fuel := 1 + seed % 3
    let f := someProgram seed fuel
    let (x, weights) : (Next.Ty.pair Given (outputOf seed)).Host := filled _
    let whole (x : Term (.pair Given (outputOf seed))) := (f x.first, pull f x.first x.second)
    let wanted := numbers _ (run whole (x, weights))
    -- A device has fewer digits than the host.
    unless wanted.all fun x => x.isFinite && x.abs < 1e4 do continue
    let name := s!"random program {seed}"
    let (slopes, wrong) := judgeSlopes f x weights
    if let some wrong := wrong then throw (.userError s!"{name}: {wrong}")
    judged := judged + slopes
    match planOf whole with
    | .error message => unless isRefused message do throw (.userError s!"{name}: {message}")
    | .ok _ =>
      checkOnDevice device name whole (x, weights) 1e-4
      made := made + 1
  -- So that this cannot come to nothing without a word.
  unless count ≤ 2 * made && count ≤ judged do
    throw (.userError s!"of {count} random programs only {made} ran, with {judged} slopes")

/-- Check the examples, and `count` random programs. -/
def checkAll (device : Runtime.Device) (count : Nat) : IO Unit := do
  checkArrays device
  checkLists device
  checkSort device
  checkLoops device
  checkDriver device
  checkRandom device count

end NextTests

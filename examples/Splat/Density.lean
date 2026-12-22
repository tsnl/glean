import Splat.Train

open Glean Glean.Std

namespace Splat

/-!
Density control, on the host: every so often the Gaussians come back from the device, and those
that the loss pulls hardest are cloned or split, and those that have faded are dropped. The device
holds a fixed number of rows, so a Gaussian that is dropped leaves a row for a new one.
-/

--
-- Rows
--

-- ANCHOR: unused
/-- The opacity, before its sigmoid, of a row that holds no Gaussian. -/
def unused : Float := -20

/-- Whether a row holds a Gaussian, by its opacity before its sigmoid. -/
def inUse (opacity : Float) : Bool :=
  opacity > unused / 2
-- ANCHOR_END: unused

/-- The `index`th row of `leaf`, which has `n` rows. -/
private def rowOf {d : DType} {shape : Shape} (n index : Nat) (leaf : Data d shape) : Array Float :=
  let width := shape.numel / n
  (Array.range width).map fun i =>
    Datatype.toFloat (leaf.toArray[index * width + i]?.getD Datatype.zero)

/-- `leaf` with row `r` replaced by `row r`, for each of its `n` rows. -/
private def withRows
    {d : DType}
    {shape : Shape}
    (n : Nat)
    (row : Nat → Array Float)
  : Data d shape :=
  let width := shape.numel / n
  let rows := (Array.range n).map row
  Vector.ofFn fun i => Datatype.ofFloat (rows[i.val / width]!)[i.val % width]!

private def sigmoid (x : Float) : Float :=
  1 / (1 + Float.exp (-x))

--
-- Random numbers
--

/-- A draw from the numbers above 0 and up to 1, each as likely as another. -/
def uniform : StateM StdGen Float :=
  modifyGet fun gen =>
    let (n, gen) := randNat gen 1 (2 ^ 24)
    (n.toFloat / (2 ^ 24 : Float), gen)

/-- A draw from a Gaussian of mean 0 and deviation 1, by the Box-Muller transform. -/
private def normal : StateM StdGen Float := do
  let radius := (-2 * (← uniform).log).sqrt
  pure (radius * (2 * 3.14159265 * (← uniform)).cos)

/-- `v` turned by the quaternion `q`, which is w, x, y, z. -/
private def turn (q : Array Float) (v : Vec3) : Vec3 :=
  let length : Float := (q.foldl (fun sum x => sum + x * x) 0).sqrt
  let w : Float := q[0]! / length
  let axis : Vec3 := ⟨q[1]! / length, q[2]! / length, q[3]! / length⟩
  let once := axis.cross v
  v + (2 * w) * once + (2 : Float) * axis.cross once

--
-- Density control
--

-- ANCHOR: knobs
/-- When to add Gaussians, and when to drop them. -/
structure Density where
  /-- The mean pull above which a Gaussian is cloned or split. -/
  pull : Float := 0.00016
  /-- How far a Gaussian reaches before it is split and not cloned. -/
  large : Float := 0.05
  /-- The opacity below which a Gaussian is dropped. -/
  faint : Float := 0.01
  /-- How many steps of training there are from one round of it to the next. -/
  every : Nat := 100
-- ANCHOR_END: knobs

-- ANCHOR: fate
/-- What becomes of a Gaussian. -/
inductive Fate where
  | keep
  | drop
  /-- A second Gaussian, the same as this one, where a small one covers too little. -/
  | clone
  /-- Two smaller Gaussians in place of this one, where a large one covers too much. -/
  | split
deriving BEq, Inhabited

def Density.fate (density : Density) (opacity reach meanPull : Float) : Fate :=
  if opacity < density.faint then .drop
  else if meanPull < density.pull then .keep
  else if reach > density.large then .split
  else .clone
-- ANCHOR_END: fate

-- ANCHOR: plan
/-- What a row holds after density control: the Gaussian of row `source`, changed or not. -/
private structure Row where
  source : Nat
  /-- Whether it is one half of a split: smaller, and moved to a point drawn from the Gaussian. -/
  half : Bool := false
  /-- Whether it is a Gaussian the optimizer has not seen. -/
  fresh : Bool := false
  dead : Bool := false
deriving Inhabited

/--
What each row holds after density control. A Gaussian that is cloned or split takes one unused
row, as long as there is one, and stays as it is when there is none.
-/
private def plan (fates : Array Fate) (alive : Array Bool) : Array Row :=
  let free := (Array.range fates.size).filter fun row => !alive[row]! || fates[row]! == .drop
  let growing := (Array.range fates.size).filter fun row =>
    alive[row]! && (fates[row]! == .clone || fates[row]! == .split)
  let start := (Array.range fates.size).map fun row =>
    ({ source := row, dead := !alive[row]! || fates[row]! == .drop } : Row)
  (growing.zip free).foldl (init := start) fun rows (source, target) =>
    let half := fates[source]! == .split
    (rows.set! target { source, half, fresh := true }).set! source { source, half, fresh := half }
-- ANCHOR_END: plan

-- ANCHOR: densify
/--
`gaussians` after density control, with the optimizer's state for them: `pulls` is the mean pull
on each over the steps since the last time.
-/
def Density.apply
    {n : Nat}
    (density : Density)
    (gaussians : Gaussians n Data)
    (state : AdamState (Gaussians n) Data)
    (pulls : Array Float)
  : StateM StdGen (Gaussians n Data × AdamState (Gaussians n) Data) := do
  let opacity (row : Nat) := sigmoid (rowOf n row gaussians.opacities)[0]!
  let reach (row : Nat) := ((rowOf n row gaussians.logScales).map Float.exp).foldl max (0 : Float)
  let alive := (Array.range n).map fun row => inUse (rowOf n row gaussians.opacities)[0]!
  let fates := (Array.range n).map fun row => density.fate (opacity row) (reach row) pulls[row]!
  let rows := plan fates alive
  -- Each half of a split is at a point drawn from the Gaussian it halves.
  let offsets ← rows.mapM fun row => do
    let scales := (rowOf n row.source gaussians.logScales).map Float.exp
    let draw : Vec3 := ⟨scales[0]! * (← normal), scales[1]! * (← normal), scales[2]! * (← normal)⟩
    pure (if row.half then turn (rowOf n row.source gaussians.rotations) draw else ⟨0, 0, 0⟩)
  let moved : Gaussians n Data := PyTree.map (fun _ _ leaf =>
    withRows n fun row => rowOf n rows[row]!.source leaf) gaussians
  let changed : Gaussians n Data := { moved with
    means := withRows n fun row =>
      ((rowOf n row moved.means).zip offsets[row]!.toArray).map fun (mean, offset) => mean + offset
    logScales := withRows n fun row =>
      (rowOf n row moved.logScales).map (· - if rows[row]!.half then Float.log 1.6 else 0)
    opacities := withRows n fun row =>
      if rows[row]!.dead then #[unused] else rowOf n row moved.opacities }
  -- The optimizer starts afresh on a Gaussian that is new.
  let forget (tree : Gaussians n Data) : Gaussians n Data :=
    PyTree.map (fun _ _ leaf => withRows n fun row =>
      if rows[row]!.fresh || rows[row]!.dead then (rowOf n row leaf).map fun _ => 0
      else rowOf n row leaf) tree
  pure (changed, { state with mean := forget state.mean, meanSquare := forget state.meanSquare })
-- ANCHOR_END: densify

/-- How many rows of `gaussians` hold a Gaussian. -/
def aliveCount {n : Nat} (gaussians : Gaussians n Data) : Nat :=
  (gaussians.opacities.toArray.filter (inUse ·.toFloat)).size

end Splat

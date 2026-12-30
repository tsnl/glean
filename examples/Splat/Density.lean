import Glean.Next.Std.Lists
import Splat.Train

open Glean Glean.Next Glean.Next.Numbers

namespace Splat

/-!
Density control: every so often, the Gaussians that the loss pulls hardest are cloned or split, and
those that have faded are dropped. There is a fixed number of rows, so a Gaussian that is dropped
leaves a row for a new one.
-/

-- ANCHOR: unused
/-- The opacity, before its sigmoid, of a row that holds no Gaussian. -/
def unused : Float := -20
-- ANCHOR_END: unused

-- ANCHOR: knobs
/-- When to add Gaussians, and when to drop them. -/
structure Density where
  /-- The mean pull above which a Gaussian is cloned or split. -/
  pull : Float := 0.0005
  /-- How far a Gaussian reaches before it is split and not cloned. -/
  large : Float := 0.01
  /-- The opacity below which a Gaussian is dropped. -/
  faint : Float := 0.01
  /-- How many steps of training there are from one round of it to the next. -/
  every : Nat := 100
  /-- The rounds are those after more steps than `first` and fewer than `last`. -/
  first : Nat := 300
  last : Nat := 2000
-- ANCHOR_END: knobs

-- ANCHOR: due
/-- Whether there is a round after `taken` steps. -/
def Density.due (density : Density) (taken : Nat) : Bool :=
  taken % density.every == 0 && density.first < taken && taken < density.last
-- ANCHOR_END: due

-- ANCHOR: marks
/-- Whether a row is free for another Gaussian, and whether what it holds is to be copied. -/
private structure Marks where
  free : i32
  growing : i32
deriving Next.Value
-- ANCHOR_END: marks

-- ANCHOR: densify
/--
`model` after density control, with its pulls to be counted from 0 again. A Gaussian that is cloned
or split takes a free row, as long as there is one, and stays as it is when there is none.
-/
def Density.apply {n : Nat} (density : Density) (model : Model n) : Model n :=
  let rows := model.rows
  -- ANCHOR: plan
  let marks : Arr n Marks := for i =>
    let free := lt (sigmoid rows[i].gaussian.opacity) (.float density.faint)
    let growing := (1 - free) * lt (.float density.pull) (rows[i].pull / cast .f32 model.pulls)
    { free, growing }
  -- The first free row is for the first that grows, the second for the second, and so on.
  let before := sumsBefore marks
  let all := sum marks
  let growers : i32[n] :=
    sum (for i => oneHot (choose marks[i].growing before[i].growing (-1)) (i : i32))
  -- ANCHOR_END: plan
  let rows := for i =>
    -- Whether this row takes a copy, and whether one is made of what it holds.
    let isCopy := marks[i].free * lt before[i].free all.growing
    let isCopied := marks[i].growing * lt before[i].growing all.free
    let { gaussian, adam, .. } := rows[choose isCopy growers[before[i].free] i]
    let scale := gaussian.logScale
    let isLarge := lt (.float density.large) (exp (maximum (maximum scale.x scale.y) scale.z))
    -- 1 and -1 for the two halves of a split, and 0 for a Gaussian that is whole.
    let side := cast .f32 (isLarge * (isCopied - isCopy))
    -- As far from the centre as the Gaussian reaches, along all three of its axes at once.
    let aside := gaussian.axes.sum
    let gaussian := { gaussian with
      mean := gaussian.mean + side * aside
      logScale := gaussian.logScale - .all (side * side * .float (Float.log 1.6))
      opacity := choose (marks[i].free - isCopy) (.float unused) gaussian.opacity }
    -- What the optimizer knows is about a Gaussian that is no longer here.
    let adam := choose (marks[i].free + isLarge * isCopied) unknown adam
    { gaussian, adam, pull := 0 }
  { model with rows, pulls := 0 }
-- ANCHOR_END: densify

end Splat

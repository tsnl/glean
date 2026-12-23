import Splat.Gaussians

open Glean Glean.Std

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

/-- How many rows of `gaussians` hold a Gaussian. -/
def aliveCount {n : Nat} (gaussians : Gaussians n Data) : Nat :=
  (gaussians.opacities.toArray.filter (unused / 2 < ·.toFloat)).size

-- ANCHOR: knobs
/-- When to add Gaussians, and when to drop them. -/
structure Density where
  /-- The mean pull above which a Gaussian is cloned or split. -/
  pull : Float := 0.003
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

-- ANCHOR: plan
/-- What each row holds after density control. -/
private structure Plan (n : Nat) where
  /-- The row whose Gaussian it holds: its own, or that of the Gaussian it is a copy of. -/
  source : Tensor .i32 #[n]
  /-- 1 and -1 for the two halves of a split, and 0 for a Gaussian that is whole. -/
  side : Tensor .i32 #[n]
  /-- Whether it holds a Gaussian that the optimizer has not seen. -/
  fresh : Tensor .i32 #[n]
  /-- Whether it holds none. -/
  empty : Tensor .i32 #[n]

private def Density.plan
    {n : Nat}
    (density : Density)
    (gaussians : Gaussians n Tensor)
    (meanPull : Tensor .f32 #[n])
  : Plan n :=
  let free := gaussians.opacities.sigmoid.lt (fill _ density.faint.toFloat32)
  let growing := (1 - free) * (fill _ density.pull.toFloat32).lt meanPull
  -- The first free row is for the first that grows, the second for the second, and so on.
  let growers : Tensor .i32 #[n] := ((growing.broadcast #[1]).nonzeroIndices n).pick 0 0
  let parent : Tensor .i32 #[n] := growers.take (free.scanBefore .add 0 0)
  let copy := free * (fill _ (-1)).lt parent
  let copied := growing * (growing.scanBefore .add 0 0).lt (free.sum.broadcastTrailing #[n])
  let source := Rep.select copy parent (coordinate #[n] 0)
  let reach : Tensor .f32 #[n] := gaussians.logScales.exp.reduce .max 1
  let large : Tensor .i32 #[n] := ((fill _ density.large.toFloat32).lt reach).take source
  { source
    side := large * (copied - copy)
    fresh := copy + large * copied
    empty := free - copy }
-- ANCHOR_END: plan

-- ANCHOR: densify
/--
`gaussians` after density control, with the optimizer's state for them. A Gaussian that is cloned
or split takes a free row, as long as there is one, and stays as it is when there is none.
-/
def Density.apply
    {n : Nat}
    (density : Density)
    (gaussians : Gaussians n Tensor)
    (state : AdamState (Gaussians n) Tensor)
    (meanPull : Tensor .f32 #[n])
  : Gaussians n Tensor × AdamState (Gaussians n) Tensor :=
  let plan := density.plan gaussians meanPull
  let moved := gaussians.take plan.source
  let side : Tensor .f32 #[n, 3] := (plan.side.cast .f32).broadcastTrailing #[3]
  -- As far from the centre as the Gaussian reaches, along all three of its axes at once.
  let aside : Tensor .f32 #[n, 3] := (axes moved).reduce .add 2
  let changed : Gaussians n Tensor := { moved with
    means := moved.means + side * aside
    logScales := moved.logScales - side * side * fill _ (Float.log 1.6).toFloat32
    opacities := Rep.select plan.empty (fill _ unused.toFloat32) moved.opacities }
  -- The optimizer starts from 0 on a Gaussian that is new.
  let remembered := Rep.select (plan.fresh + plan.empty) (fill _ (-1)) plan.source
  (changed, { state with
    mean := state.mean.take remembered, meanSquare := state.meanSquare.take remembered })
-- ANCHOR_END: densify

end Splat

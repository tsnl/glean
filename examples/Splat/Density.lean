import Splat.Train

open Glean Glean.Std

namespace Splat

variable {Γ : Context}

/-!
Density control: every so often, the Gaussians that the loss pulls hardest are cloned or split, and
those that have faded are dropped. There is a fixed number of rows, so a Gaussian that is dropped
leaves a row for a new one.
-/

-- ANCHOR: unused
/-- The opacity, before its sigmoid, of a row that holds no Gaussian. -/
def unused : Float := -20
-- ANCHOR_END: unused

/-- The rows that hold a Gaussian, of those that have `opacities`. -/
def aliveRows (opacities : Array Float32) : Array Nat :=
  (Array.range opacities.size).filter fun row => unused / 2 < opacities[row]!.toFloat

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

-- ANCHOR: plan
/-- What each row holds after density control. -/
private structure Plan (Γ : Context) (n : Nat) where
  /-- The row whose Gaussian it holds: its own, or that of the Gaussian it is a copy of. -/
  source : Tensor Γ .i32 #[n]
  /-- 1 and -1 for the two halves of a split, and 0 for a Gaussian that is whole. -/
  side : Tensor Γ .i32 #[n]
  /-- Whether it holds none. -/
  empty : Tensor Γ .i32 #[n]
  /-- Whether what the optimizer knows of the row is no longer about what it holds. -/
  forgotten : Tensor Γ .i32 #[n]

private def Density.plan
    {n : Nat}
    (density : Density)
    (model : Model n (Tensor Γ))
  : Plan Γ n :=
  let gaussians := model.gaussians
  let pulls : Tensor Γ .f32 #[n] := (model.pulls.cast .f32).broadcastTrailing #[n]
  let meanPull := model.pull / pulls
  let free := gaussians.opacities.sigmoid.lt (fill _ density.faint.toFloat32)
  let growing := (1 - free) * (fill _ density.pull.toFloat32).lt meanPull
  -- The first free row is for the first that grows, the second for the second, and so on.
  let growers : Tensor Γ .i32 #[n] := ((growing.broadcast #[1]).nonzeroIndices n).pick 0 0
  let parent : Tensor Γ .i32 #[n] := growers.take (free.scanBefore .add 0 0)
  let copy := free * (fill _ (-1)).lt parent
  let copied := growing * (growing.scanBefore .add 0 0).lt (free.sum.broadcastTrailing #[n])
  let source := Tensor.select copy parent (coordinate #[n] 0)
  let reach : Tensor Γ .f32 #[n] := gaussians.logScales.exp.reduce .max 1
  let large : Tensor Γ .i32 #[n] := ((fill _ density.large.toFloat32).lt reach).take source
  { source
    side := large * (copied - copy)
    empty := free - copy
    forgotten := free + large * copied }
-- ANCHOR_END: plan

-- ANCHOR: densify
/--
`model` after density control, with its pulls to be counted from 0 again. A Gaussian that is cloned
or split takes a free row, as long as there is one, and stays as it is when there is none.
-/
def Density.apply {n : Nat} (density : Density) (model : Model n (Tensor Γ)) : Model n (Tensor Γ) :=
  let plan := density.plan model
  let moved := model.gaussians.take plan.source
  let side : Tensor Γ .f32 #[n, 3] := (plan.side.cast .f32).broadcastTrailing #[3]
  -- As far from the centre as the Gaussian reaches, along all three of its axes at once.
  let aside : Tensor Γ .f32 #[n, 3] := (axes moved).reduce .add 2
  let gaussians : Gaussians n (Tensor Γ) := { moved with
    means := moved.means + side * aside
    logScales := moved.logScales - side * side * fill _ (Float.log 1.6).toFloat32
    opacities := Tensor.select plan.empty (fill _ unused.toFloat32) moved.opacities }
  let remembered := Tensor.select plan.forgotten (fill _ (-1)) (coordinate #[n] 0)
  let state := { model.state with
    mean := model.state.mean.take remembered
    meanSquare := model.state.meanSquare.take remembered }
  { model with gaussians, state, pull := 0, pulls := 0 }
-- ANCHOR_END: densify

end Splat

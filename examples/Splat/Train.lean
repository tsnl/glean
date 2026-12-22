import Splat.Loss

open Glean Glean.Std

namespace Splat

-- ANCHOR: shot
/-- A camera and the photograph it took. -/
structure Shot (lens : Lens) (F : DType → Shape → Type) where
  camera : Camera F
  photograph : F .f32 #[lens.height, lens.width, 3]
deriving PyTree
-- ANCHOR_END: shot

-- ANCHOR: probed
/--
The Gaussians, and a table of zeros to add to their splats: the gradient of the loss by those
zeros is its gradient by the splats themselves, which are not parameters.
-/
structure Probed (n : Nat) (F : DType → Shape → Type) where
  gaussians : Gaussians n F
  nudge : F .f32 #[n, Column.count]
deriving PyTree
-- ANCHOR_END: probed

-- ANCHOR: shotLoss
/-- What draws the image of `n` splats through `lens`. -/
abbrev Renderer (lens : Lens) (n : Nat) : Type :=
  Tensor .f32 #[n, Column.count] → Tensor .f32 #[lens.height, lens.width, 3]

/-- How far the image of the Gaussians, as `render` draws it, is from `shot`'s photograph. -/
def shotLoss
    {n : Nat}
    {lens : Lens}
    (render : Renderer lens n)
    (probed : Probed n Tensor)
    (shot : Shot lens Tensor)
  : Scalar .f32 :=
  let splats := project lens shot.camera probed.gaussians + probed.nudge
  imageLoss (render splats) shot.photograph
-- ANCHOR_END: shotLoss

-- ANCHOR: optimizer
/-- How far a step moves each kind of number. -/
def rates {n : Nat} : Gaussians n fun _ _ => Float :=
  { means := 0.002, logScales := 0.005, rotations := 0.001, opacities := 0.05, colors := 0.01 }

def optimizer {n : Nat} : Optimizer (Gaussians n) (AdamState (Gaussians n)) :=
  adam rates (epsilon := 1e-15)
-- ANCHOR_END: optimizer

-- ANCHOR: step
structure TrainingInputs (lens : Lens) (n : Nat) (F : DType → Shape → Type) where
  gaussians : Gaussians n F
  state : AdamState (Gaussians n) F
  shot : Shot lens F
deriving PyTree

structure TrainingOutputs (n : Nat) (F : DType → Shape → Type) where
  loss : F .f32 #[]
  gaussians : Gaussians n F
  state : AdamState (Gaussians n) F
  /-- How hard the loss pulls each splat across the image. -/
  pull : F .f32 #[n]
deriving PyTree

/-- One step of training: the loss on one shot, its gradient, and the Gaussians a step along it. -/
def trainingStep
    {n : Nat}
    {lens : Lens}
    (render : Renderer lens n)
    (inputs : TrainingInputs lens n Tensor)
  : TrainingOutputs n Tensor :=
  -- ANCHOR: gradient
  let (loss, gradient) := valueAndGrad (shotLoss render)
    { gaussians := inputs.gaussians, nudge := 0 } inputs.shot
  -- ANCHOR_END: gradient
  let (gaussians, state) := optimizer.update inputs.gaussians gradient.gaussians inputs.state
  -- ANCHOR: pull
  let acrossImage : Tensor .f32 #[n, 2] := gradient.nudge.slice 1 Column.x.ctorIdx 2
  { loss, gaussians, state, pull := (dot acrossImage acrossImage).sqrt }
  -- ANCHOR_END: pull
-- ANCHOR_END: step

end Splat

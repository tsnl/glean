import Splat.Loss
import Splat.Project

open Glean Glean.Std

namespace Splat

-- ANCHOR: shot
/-- A camera and the photograph it took. -/
structure Shot (frame : Frame) (F : DType → Shape → Type) where
  camera : Camera F
  photograph : F .f32 #[frame.height, frame.width, 3]
deriving PyTree
-- ANCHOR_END: shot

-- ANCHOR: shotLoss
/-- What draws the image of `n` splats, as large as `frame`. -/
abbrev Renderer (frame : Frame) (n : Nat) : Type :=
  Tensor .f32 #[n, Column.count] → Tensor .f32 #[frame.height, frame.width, 3]

/-- How far the image of `gaussians`, as `render` draws it, is from `shot`'s photograph. -/
def shotLoss
    {n : Nat}
    {frame : Frame}
    (render : Renderer frame n)
    (gaussians : Gaussians n Tensor)
    (shot : Shot frame Tensor)
  : Scalar .f32 :=
  imageLoss (render (project frame shot.camera gaussians)) shot.photograph
-- ANCHOR_END: shotLoss

-- ANCHOR: optimizer
/-- How far a step moves each kind of number. -/
def rates {n : Nat} : Gaussians n fun _ _ => Float :=
  { means := 0.0003, logScales := 0.005, rotations := 0.001, opacities := 0.05, colors := 0.01 }

def optimizer {n : Nat} : Optimizer (Gaussians n) (AdamState (Gaussians n)) :=
  adam rates (epsilon := 1e-15)
-- ANCHOR_END: optimizer

-- ANCHOR: step
structure TrainingInputs (frame : Frame) (n : Nat) (F : DType → Shape → Type) where
  gaussians : Gaussians n F
  state : AdamState (Gaussians n) F
  shot : Shot frame F
deriving PyTree

structure TrainingOutputs (n : Nat) (F : DType → Shape → Type) where
  loss : F .f32 #[]
  gaussians : Gaussians n F
  state : AdamState (Gaussians n) F
  /-- How hard the loss pulls each Gaussian: the length of its gradient by the centre. -/
  pull : F .f32 #[n]
deriving PyTree

/-- One step of training: the loss on one shot, its gradient, and the Gaussians a step along it. -/
def trainingStep
    {n : Nat}
    {frame : Frame}
    (render : Renderer frame n)
    (inputs : TrainingInputs frame n Tensor)
  : TrainingOutputs n Tensor :=
  -- ANCHOR: gradient
  let (loss, gradient) := valueAndGrad (shotLoss render) inputs.gaussians inputs.shot
  -- ANCHOR_END: gradient
  let (gaussians, state) := optimizer.update inputs.gaussians gradient inputs.state
  { loss, gaussians, state, pull := (dot gradient.means gradient.means).sqrt }
-- ANCHOR_END: step

end Splat

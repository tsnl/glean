import Glean.Std.Index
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
/-- A rate that is `first` before any step, and half as much after every `halfLife` steps. -/
def halving (first halfLife : Float) (steps : Scalar .i32) : Scalar .f32 :=
  fill _ first.toFloat32 * (steps.cast .f32 * fill _ (Float.log 0.5 / halfLife).toFloat32).exp

/-- How far a step moves each kind of number, once `steps` steps are taken. -/
def rates {n : Nat} (steps : Scalar .i32) : Gaussians n fun _ _ => Scalar .f32 :=
  { means := halving 0.001 600 steps
    logScales := 0.005, rotations := 0.001, opacities := 0.05, colors := 0.01 }

def optimizer
    {n : Nat}
    (steps : Scalar .i32)
  : Optimizer (Gaussians n) (AdamState (Gaussians n)) :=
  adam (rates steps) (epsilon := 1e-15)
-- ANCHOR_END: optimizer

-- ANCHOR: step
structure TrainingInputs (frame : Frame) (n : Nat) (F : DType → Shape → Type) where
  gaussians : Gaussians n F
  state : AdamState (Gaussians n) F
  /-- How many steps training has taken. -/
  steps : F .i32 #[]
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
  let (gaussians, state) :=
    (optimizer inputs.steps).update inputs.gaussians gradient inputs.state
  { loss, gaussians, state, pull := (dot gradient.means gradient.means).sqrt }
-- ANCHOR_END: step

-- ANCHOR: run
/-- What a run of `steps` steps starts from, and the shot for each of its steps in turn. -/
structure RunInputs (frame : Frame) (n steps : Nat) (F : DType → Shape → Type) where
  gaussians : Gaussians n F
  state : AdamState (Gaussians n) F
  /-- How many steps training has taken before these. -/
  before : F .i32 #[]
  shots : Stacked steps (Shot frame) F
deriving PyTree

/-- What one step of a run hands the next: how many are taken, and what they have come to. -/
private structure Run (n : Nat) (F : DType → Shape → Type) where
  taken : F .i32 #[]
  after : TrainingOutputs n F
deriving PyTree

/--
`steps` steps of training as one loop, so that the Gaussians stay on the device from the first
step to the last. Its `loss` is that of the last step, and its `pull` the sum of every step's.
-/
def trainingRun
    {n steps : Nat}
    {frame : Frame}
    (render : Renderer frame n)
    (inputs : RunInputs frame n steps Tensor)
  : TrainingOutputs n Tensor :=
  let start : Run n Tensor :=
    { taken := 0
      after := { loss := 0, gaussians := inputs.gaussians, state := inputs.state, pull := 0 } }
  let last := while_ start (fun run => run.taken.lt (fill _ steps.toInt32)) fun run =>
    let after := trainingStep render
      { gaussians := run.after.gaussians
        state := run.after.state
        steps := inputs.before + run.taken
        shot := inputs.shots.at run.taken }
    { taken := run.taken + 1, after := { after with pull := run.after.pull + after.pull } }
  last.after
-- ANCHOR_END: run

end Splat

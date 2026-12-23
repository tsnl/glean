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
def halving (first halfLife : Float) (taken : Scalar .i32) : Scalar .f32 :=
  fill _ first.toFloat32 * (taken.cast .f32 * fill _ (Float.log 0.5 / halfLife).toFloat32).exp

/-- How far a step moves each kind of number, once `taken` steps are taken. -/
def rates {n : Nat} (taken : Scalar .i32) : Gaussians n fun _ _ => Scalar .f32 :=
  { means := halving 0.001 600 taken
    logScales := 0.005, rotations := 0.001, opacities := 0.05, colors := 0.01 }

def optimizer
    {n : Nat}
    (taken : Scalar .i32)
  : Optimizer (Gaussians n) (AdamState (Gaussians n)) :=
  adam (rates taken) (epsilon := 1e-15)
-- ANCHOR_END: optimizer

-- ANCHOR: step
structure TrainingInputs (frame : Frame) (n : Nat) (F : DType → Shape → Type) where
  gaussians : Gaussians n F
  state : AdamState (Gaussians n) F
  /-- How many steps training has taken. -/
  taken : F .i32 #[]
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
    (optimizer inputs.taken).update inputs.gaussians gradient inputs.state
  { loss, gaussians, state, pull := (dot gradient.means gradient.means).sqrt }
-- ANCHOR_END: step

-- ANCHOR: run
/-- What a run of `count` steps starts from, and the shot for each of its steps in turn. -/
structure RunInputs (frame : Frame) (n count : Nat) (F : DType → Shape → Type) where
  gaussians : Gaussians n F
  state : AdamState (Gaussians n) F
  /-- How many steps training has taken before these. -/
  before : F .i32 #[]
  shots : Stacked count (Shot frame) F
deriving PyTree

/--
`count` steps of training as one loop, so that the Gaussians stay on the device from the first
step to the last. Its `loss` is that of the last step, and its `pull` the sum of every step's.
-/
def trainingRun
    {n count : Nat}
    {frame : Frame}
    (render : Renderer frame n)
    (inputs : RunInputs frame n count Tensor)
  : TrainingOutputs n Tensor :=
  let start : TrainingOutputs n Tensor :=
    { loss := 0, gaussians := inputs.gaussians, state := inputs.state, pull := 0 }
  for_ (fill _ count.toInt32) start fun taken now =>
    let after := trainingStep render
      { gaussians := now.gaussians
        state := now.state
        taken := inputs.before + taken
        shot := inputs.shots.at taken }
    { after with pull := now.pull + after.pull }
-- ANCHOR_END: run

end Splat

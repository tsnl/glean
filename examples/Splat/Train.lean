import Glean.Std.Index
import Splat.Density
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
  /--
  How hard the loss pulls each Gaussian across the image: the length of its gradient by the centre,
  times how far ahead of the camera it is.
  -/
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
  -- ANCHOR: pull
  let ahead := component (seenFrom inputs.shot.camera inputs.gaussians) 2
  let pull := (dot gradient.means gradient.means).sqrt * ahead
  -- ANCHOR_END: pull
  { loss, gaussians, state, pull }
-- ANCHOR_END: step

-- ANCHOR: run
structure RunInputs
    (frame : Frame)
    (n photographs : Nat)
    (steps : Shape)
    (F : DType → Shape → Type)
  where
  gaussians : Gaussians n F
  state : AdamState (Gaussians n) F
  /-- How many steps training has taken before these. -/
  before : F .i32 #[]
  shots : Stacked photographs (Shot frame) F
  /-- Which of the shots each step is on. -/
  order : F .i32 steps
deriving PyTree

private def RunInputs.start
    {frame : Frame}
    {n photographs : Nat}
    {steps : Shape}
    (inputs : RunInputs frame n photographs steps Tensor)
  : TrainingOutputs n Tensor :=
  { loss := 0, gaussians := inputs.gaussians, state := inputs.state, pull := 0 }

/--
`count` steps of training as one loop, so that the Gaussians stay on the device from the first
step to the last. Its `loss` is that of the last step, and its `pull` the sum of every step's.
-/
def trainingRun
    {n photographs count : Nat}
    {frame : Frame}
    (render : Renderer frame n)
    (inputs : RunInputs frame n photographs #[count] Tensor)
  : TrainingOutputs n Tensor :=
  for_ (fill _ count.toInt32) inputs.start fun taken now =>
    let after := trainingStep render
      { gaussians := now.gaussians
        state := now.state
        taken := inputs.before + taken
        shot := inputs.shots.at (inputs.order.take taken) }
    { after with pull := now.pull + after.pull }
-- ANCHOR_END: run

-- ANCHOR: rounds
/--
`rounds` runs of training, each with density control after it if it is due. Its `loss` and its
`pull` are those of the last run.
-/
def trainingRounds
    {n photographs rounds : Nat}
    {frame : Frame}
    (density : Density)
    (render : Renderer frame n)
    (inputs : RunInputs frame n photographs #[rounds, density.every] Tensor)
  : TrainingOutputs n Tensor :=
  let every : Scalar .i32 := fill _ density.every.toInt32
  for_ (fill _ rounds.toInt32) inputs.start fun round now =>
    let before := inputs.before + round * every
    let run := trainingRun render
      { gaussians := now.gaussians, state := now.state, before
        shots := inputs.shots, order := inputs.order.take round }
    let taken := before + every
    let due := (fill _ density.first.toInt32).lt taken * taken.lt (fill _ density.last.toInt32)
    branch due run (ifZero := id) (ifNonzero := fun run =>
      let meanPull := run.pull / fill _ density.every.toFloat.toFloat32
      let (gaussians, state) := density.apply run.gaussians run.state meanPull
      { run with gaussians, state })
-- ANCHOR_END: rounds

end Splat

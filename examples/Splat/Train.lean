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
  Sym.Tensor .f32 #[n, GaussianAttribute.count] → Sym.Tensor .f32 #[frame.height, frame.width, 3]

/-- How far the image of `gaussians`, as `render` draws it, is from `shot`'s photograph. -/
def shotLoss
    {n : Nat}
    {frame : Frame}
    (render : Renderer frame n)
    (gaussians : Gaussians n Sym.Tensor)
    (shot : Shot frame Sym.Tensor)
  : Sym.Scalar .f32 :=
  imageLoss (render (project frame shot.camera gaussians)) shot.photograph
-- ANCHOR_END: shotLoss

-- ANCHOR: optimizer
/-- A rate that is `first` before any step, and half as much after every `halfLife` steps. -/
def halving (first halfLife : Float) (taken : Sym.Scalar .i32) : Sym.Scalar .f32 :=
  fill _ first.toFloat32 * (taken.cast .f32 * fill _ (Float.log 0.5 / halfLife).toFloat32).exp

/-- How far a step moves each kind of number, once `taken` steps are taken. -/
def rates {n : Nat} (taken : Sym.Scalar .i32) : Gaussians n fun _ _ => Sym.Scalar .f32 :=
  { means := halving 0.001 600 taken
    logScales := 0.005, rotations := 0.001, opacities := 0.05, colors := 0.01 }

def optimizer
    {n : Nat}
    (taken : Sym.Scalar .i32)
  : Optimizer (Gaussians n) (AdamState (Gaussians n)) :=
  adam (rates taken) (epsilon := 1e-15)
-- ANCHOR_END: optimizer

-- ANCHOR: model
/-- What each step of training leaves for the next. -/
structure Model (n : Nat) (F : DType → Shape → Type) where
  gaussians : Gaussians n F
  state : AdamState (Gaussians n) F
  /-- How many steps training has taken. -/
  taken : F .i32 #[]
  /--
  How hard the loss has pulled each Gaussian across the image, added up over the last `pulls` steps:
  at each, the length of its gradient by the centre, times how far ahead of the camera it is.
  -/
  pull : F .f32 #[n]
  pulls : F .i32 #[]
deriving PyTree

/-- The model that training starts from. -/
def Model.untrained {n : Nat} (gaussians : Gaussians n Imm.HostTensor) : Model n Imm.HostTensor :=
  { gaussians, state := AdamState.init, taken := ⟨#[0], rfl⟩
    pull := Vector.replicate _ 0, pulls := ⟨#[0], rfl⟩ }
-- ANCHOR_END: model

-- ANCHOR: step
structure TrainingInputs (frame : Frame) (n : Nat) (F : DType → Shape → Type) where
  model : Model n F
  shot : Shot frame F
deriving PyTree

structure TrainingOutputs (n : Nat) (F : DType → Shape → Type) where
  loss : F .f32 #[]
  model : Model n F
deriving PyTree

/-- One step of training: the loss on one shot, its gradient, and the Gaussians a step along it. -/
def trainingStep
    {n : Nat}
    {frame : Frame}
    (render : Renderer frame n)
    (inputs : TrainingInputs frame n Sym.Tensor)
  : TrainingOutputs n Sym.Tensor :=
  let { gaussians, state, taken, pull, pulls } := inputs.model
  -- ANCHOR: gradient
  let (loss, gradient) := valueAndGrad (shotLoss render) gaussians inputs.shot
  -- ANCHOR_END: gradient
  let (moved, state) := (optimizer taken).update gaussians gradient state
  -- ANCHOR: pull
  let ahead := component (seenFrom inputs.shot.camera gaussians) 2
  let pull := pull + (dot gradient.means gradient.means).sqrt * ahead
  -- ANCHOR_END: pull
  { loss, model := { gaussians := moved, state, taken := taken + 1, pull, pulls := pulls + 1 } }
-- ANCHOR_END: step

end Splat

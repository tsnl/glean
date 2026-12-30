import Glean.Next.Grad
import Glean.Next.Std.Train
import Splat.Loss
import Splat.Project

open Glean Glean.Next Glean.Next.Numbers

namespace Splat

-- ANCHOR: shot
/-- A camera and the photograph it took. -/
structure Shot (size : ImageSize) where
  camera : Camera
  photograph : Image size
deriving Next.Value
-- ANCHOR_END: shot

-- ANCHOR: shotLoss
/-- What draws the image of `n` splats. -/
abbrev Renderer (size : ImageSize) (n : Nat) : Type :=
  Arr n Footprint → Image size

/-- How far the image of `gaussians`, as `render` draws it, is from `shot`'s photograph. -/
def shotLoss {n : Nat} {size : ImageSize} (render : Renderer size n) (shot : Shot size)
    (gaussians : Arr n Gaussian)
  : f32 :=
  imageLoss (render (gaussians.map (project size shot.camera))) shot.photograph
-- ANCHOR_END: shotLoss

-- ANCHOR: rates
/-- A rate that is `first` before any step, and half as much after every `halfLife` steps. -/
def halving (first halfLife : Float) (taken : i32) : f32 :=
  .float first * exp (cast .f32 taken * .float (Float.log 0.5 / halfLife))

/-- How far a step moves each number of a Gaussian, once `taken` steps are taken. -/
def rates (taken : i32) : Gaussian :=
  { mean := .all (halving 0.001 600 taken), logScale := .all 0.005
    rotation := ⟨0.001, .all 0.001⟩, opacity := 0.05, color := .all 0.01 }
-- ANCHOR_END: rates

-- ANCHOR: model
/-- A Gaussian, and what training has to know of it from one step to the next. -/
structure Trained where
  gaussian : Gaussian
  adam : Adam Gaussian
  /--
  How hard the loss has pulled it across the image, added up over the last `pulls` steps: at each,
  the length of its gradient by the centre, times how far ahead of the camera it is.
  -/
  pull : f32
deriving Next.Value

/-- What each step of training leaves for the next. -/
structure Model (n : Nat) where
  rows : Arr n Trained
  /-- How many steps training has taken. -/
  taken : i32
  pulls : i32
deriving Next.Value

/-- What Adam knows before its first step. -/
def unknown : Adam Gaussian :=
  let zero : Gaussian :=
    { mean := .all 0, logScale := .all 0, rotation := ⟨0, .all 0⟩, opacity := 0, color := .all 0 }
  { mean := zero, square := zero }

/-- The model that training starts from. -/
def Model.untrained {n : Nat} (gaussians : Arr n Gaussian) : Model n :=
  { rows := gaussians.map fun gaussian => { gaussian, adam := unknown, pull := 0 }
    taken := 0, pulls := 0 }
-- ANCHOR_END: model

-- ANCHOR: step
/-- One step of training: the loss on one shot, and the model after a step along its gradient. -/
def trainingStep {n : Nat} {size : ImageSize} (render : Renderer size n)
    (inputs : Model n × Shot size)
  : f32 × Model n :=
  let (model, shot) := inputs
  -- ANCHOR: gradient
  let loss := shotLoss render shot
  let gaussians := model.rows.map (·.gaussian)
  let gradient := grad loss gaussians
  -- ANCHOR_END: gradient
  let rates := rates model.taken
  let rows := for i =>
    let { gaussian, adam, pull } := model.rows[i]
    let slope := gradient[i]
    let (moved, adam) := adam.step rates model.taken gaussian slope (epsilon := 1e-15)
    -- ANCHOR: pull
    let ahead := (shot.camera.sees gaussian.mean).z
    let pull := pull + sqrt (slope.mean.dot slope.mean) * ahead
    -- ANCHOR_END: pull
    { gaussian := moved, adam, pull }
  (loss gaussians, { rows, taken := model.taken + 1, pulls := model.pulls + 1 })
-- ANCHOR_END: step

end Splat

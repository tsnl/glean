import Glean.Std.Sort
import Splat.Project

open Glean Glean.Std

namespace Splat

variable {Γ : Context}

-- ANCHOR: sort
/-- `splats`, the nearest to the camera first. -/
def nearestFirst {n : Nat} (splats : Tensor Γ .f32 #[n, GaussianAttribute.count])
  : Tensor Γ .f32 #[n, GaussianAttribute.count] :=
  splats.take (argsort (component splats GaussianAttribute.depth.index).sortKey)
-- ANCHOR_END: sort

-- ANCHOR: weights
/--
How much of its color each splat gives each pixel, where the splats are in order along `axis`,
the nearest first: `splat` gives each of a splat's numbers, and `pixelX` and `pixelY` say where
the pixel is, all at every splat and pixel.
-/
def weights
    {shape : Shape}
    (splat : GaussianAttribute → Tensor Γ .f32 shape)
    (pixelX pixelY : Tensor Γ .f32 shape)
    (axis : Fin shape.size)
  : Tensor Γ .f32 shape :=
  let dx := pixelX - splat .x
  let dy := pixelY - splat .y
  -- The Gaussian falls off with the distance from its centre, measured by its own shape.
  let distance := splat .a * dx * dx + 2 * splat .b * dx * dy + splat .c * dy * dy
  let alpha := (splat .opacity * (-0.5 * distance).exp).minimum 0.99
  -- What the splats before this one let through.
  let reaching := (1 - alpha).scanBefore .mul axis 1
  alpha * reaching
-- ANCHOR_END: weights

-- ANCHOR: composite
/-- What a pixel shows where no splat covers it: white. -/
def background : Float := 1

/--
The red, green and blue of each pixel, along a new last axis: the color of each splat by its
weight, summed along `axis`, and the background where the weights leave room for it.
-/
def composite
    {shape : Shape}
    (splat : GaussianAttribute → Tensor Γ .f32 shape)
    (weight : Tensor Γ .f32 shape)
    (axis : Fin shape.size)
  : Tensor Γ .f32 ((shape.eraseAxis axis).insertAxis (Fin.last _) 3) :=
  let total (values : Tensor Γ .f32 shape) := values.reduce .add axis
  let uncovered := 1 - total weight
  let channel (attr : GaussianAttribute) :=
    total (weight * splat attr) + uncovered * fill _ background.toFloat32
  stack #v[channel .red, channel .green, channel .blue] (Fin.last _)
-- ANCHOR_END: composite

-- ANCHOR: render
/-- The image of `splats`: every pixel looks at every splat. -/
def render
    {n : Nat}
    (imageSize : ImageSize)
    (splats : Tensor Γ .f32 #[n, GaussianAttribute.count])
  : Tensor Γ .f32 #[imageSize.height, imageSize.width, 3] :=
  let sorted := nearestFirst splats
  let splat (attr : GaussianAttribute) : Tensor Γ .f32 #[n, imageSize.height, imageSize.width] :=
    (component sorted attr.index).broadcastTrailing #[imageSize.height, imageSize.width]
  let pixelX := (coordinate #[n, imageSize.height, imageSize.width] 2).cast .f32 + 0.5
  let pixelY := (coordinate #[n, imageSize.height, imageSize.width] 1).cast .f32 + 0.5
  composite splat (weights splat pixelX pixelY 0) 0
-- ANCHOR_END: render

end Splat

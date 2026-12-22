import Glean.Std.Sort
import Splat.Project

open Glean Glean.Std

namespace Splat

-- ANCHOR: sort
/-- `splats`, the nearest to the camera first. -/
def nearestFirst {n : Nat} (splats : Tensor .f32 #[n, Column.count])
  : Tensor .f32 #[n, Column.count] :=
  splats.take (argsort (component splats Column.depth.ctorIdx).sortKey)
-- ANCHOR_END: sort

-- ANCHOR: weights
/--
How much of its color each splat gives each pixel, where the splats are in order along `axis`,
the nearest first: `splat` gives each of a splat's numbers, and `pixelX` and `pixelY` say where
the pixel is, all at every splat and pixel.
-/
def weights
    {shape : Shape}
    (splat : Column → Tensor .f32 shape)
    (pixelX pixelY : Tensor .f32 shape)
    (axis : Fin shape.size)
  : Tensor .f32 shape :=
  let dx := pixelX - splat .x
  let dy := pixelY - splat .y
  -- The Gaussian falls off with the distance from its centre, measured by its own shape.
  let distance := splat .a * dx * dx + 2 * splat .b * dx * dy + splat .c * dy * dy
  let alpha := (splat .opacity * (-0.5 * distance).exp).minimum 0.99
  -- What the splats before this one let through.
  let reaching := (1 - alpha).scanBefore .mul axis 1
  alpha * reaching
-- ANCHOR_END: weights

-- ANCHOR: render
/-- The image of `splats`: every pixel looks at every splat. -/
def render
    {n : Nat}
    (lens : Lens)
    (splats : Tensor .f32 #[n, Column.count])
  : Tensor .f32 #[lens.height, lens.width, 3] :=
  let sorted := nearestFirst splats
  let splat (column : Column) : Tensor .f32 #[n, lens.height, lens.width] :=
    (component sorted column.ctorIdx).broadcastTrailing #[lens.height, lens.width]
  let pixelX := (coordinate #[n, lens.height, lens.width] 2).cast .f32 + 0.5
  let pixelY := (coordinate #[n, lens.height, lens.width] 1).cast .f32 + 0.5
  let weight := weights splat pixelX pixelY 0
  let total (values : Tensor .f32 #[n, lens.height, lens.width])
    : Tensor .f32 #[lens.height, lens.width] :=
    values.reduce .add 0
  let uncovered := 1 - total weight
  let channel (column : Column) :=
    total (weight * splat column) + uncovered * fill _ background.toFloat32
  stack #v[channel .red, channel .green, channel .blue] 2
-- ANCHOR_END: render

end Splat

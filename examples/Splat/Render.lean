import Glean.Next.Std.Lists
import Splat.Project

open Glean Glean.Next Glean.Next.Numbers

namespace Splat

-- ANCHOR: layer
/-- What one sees of splats, one behind another: their color, and what light they let through. -/
structure Layer where
  color : Vec3 f32
  light : f32
deriving Next.Value

/-- One layer in front of another. -/
def over : Folding Layer where
  empty := { color := .all 0, light := 1 }
  both front back :=
    { color := front.color + front.light * back.color, light := front.light * back.light }
-- ANCHOR_END: layer

-- ANCHOR: at
/-- What a splat adds at the point `x` and `y` of the image. -/
def Footprint.at (splat : Footprint) (x y : f32) : Layer :=
  let dx := x - splat.x
  let dy := y - splat.y
  -- The Gaussian falls off with the distance from its centre, measured by its own shape.
  let distance := splat.a * dx * dx + 2 * splat.b * dx * dy + splat.c * dy * dy
  let alpha := minimum (splat.opacity * exp (-0.5 * distance)) 0.99
  { color := alpha * splat.color, light := 1 - alpha }
-- ANCHOR_END: at

-- ANCHOR: shade
/-- What a pixel shows where no splat covers it: white. -/
def background : Vec3 f32 := .all 1

/-- The color of the image at `x` and `y`, where the splats in `list` are, the nearest first. -/
def shade {n : Nat} (splats : Arr n Footprint) (list : Seq i32) (most : Nat) (x y : f32)
  : Vec3 f32 :=
  let seen := fold over (list.map fun s => splats[s].at x y) (most := most)
  seen.color + seen.light * background
-- ANCHOR_END: shade

-- ANCHOR: sort
/-- The numbers of `splats`, the nearest to the camera first. -/
def nearestFirst {n : Nat} (splats : Arr n Footprint) : i32[n] :=
  -- Floats that are not negative are in the order of their bits.
  argsort 31 (for s => bitcast .i32 (maximum splats[s].depth 0))
-- ANCHOR_END: sort

-- ANCHOR: render
/-- The image of `splats`: every pixel looks at every splat. -/
def render {n : Nat} (size : ImageSize) (splats : Arr n Footprint) : Image size :=
  let order := nearestFirst splats
  for y x =>
    shade splats (slice order 0 n) n (cast .f32 (x : i32) + 0.5) (cast .f32 (y : i32) + 0.5)
-- ANCHOR_END: render

end Splat

import Splat.Gaussians

open Glean Glean.Next Glean.Next.Numbers

namespace Splat

--
-- Cameras
--

-- ANCHOR: imageSize
/-- The size of every image of a scene, in pixels. -/
structure ImageSize where
  width : Nat
  height : Nat

/-- The red, green and blue of each pixel, by row and column. -/
abbrev Image (size : ImageSize) : Type :=
  Arr size.height (Arr size.width (Vec3 f32))
-- ANCHOR_END: imageSize

-- ANCHOR: camera
/-- A camera. It sees a point of the world at `(x, y, z)`: `x` to its right, `y` down, `z` ahead. -/
structure Camera where
  /-- The directions of the world that these three are, as the rows of a rotation. -/
  rotation : Vec3 (Vec3 f32)
  translation : Vec3 f32
  /-- Its focal length along x and along y, in pixels. -/
  focalX : f32
  focalY : f32
  /-- The pixel that it looks straight at. -/
  centreX : f32
  centreY : f32
deriving Next.Value

/-- The direction `v` of the world, as `camera` sees it. -/
def Camera.turn (camera : Camera) (v : Vec3 f32) : Vec3 f32 :=
  camera.rotation.map (·.dot v)

/-- The point `p` of the world, as `camera` sees it. -/
def Camera.sees (camera : Camera) (p : Vec3 f32) : Vec3 f32 :=
  camera.turn p + camera.translation
-- ANCHOR_END: camera

--
-- Splats
--

-- ANCHOR: splat
/-- How a Gaussian looks in one image: its splat. -/
structure Footprint where
  /-- Where its centre is, in pixels. -/
  x : f32
  y : f32
  /-- Its shape: the inverse of its covariance on screen, which is `[[a, b], [b, c]]`. -/
  a : f32
  b : f32
  c : f32
  opacity : f32
  color : Vec3 f32
  /-- How far ahead of the camera it is. -/
  depth : f32
  /-- How far from its centre it reaches along x, and along y. -/
  reachX : f32
  reachY : f32
deriving Next.Value
-- ANCHOR_END: splat

--
-- Projection
--

-- ANCHOR: drawn
/-- A Gaussian nearer the camera than this is not drawn. -/
def near : Float := 0.05

/-- Nor is one fainter than this, which changes no pixel by a whole step of its color. -/
def faintest : Float := 1 / 255
-- ANCHOR_END: drawn

-- ANCHOR: project
/-- The splat of `gaussian` in the image of `camera`. -/
def project (size : ImageSize) (camera : Camera) (gaussian : Gaussian) : Footprint :=
  let seen := camera.sees gaussian.mean
  let depth := maximum seen.z (.float near)
  -- How many pixels its image is from the camera's centre.
  let across := camera.focalX * seen.x / depth
  let down := camera.focalY * seen.y / depth
  -- How a small step from the Gaussian's centre moves its image: the Jacobian of the perspective.
  -- It stretches without bound what is far to the side, so that is held to a little past the edge.
  let held (offset : f32) (size : Nat) : f32 :=
    let limit : f32 := .float (0.65 * size.toFloat)
    minimum (maximum offset (-limit)) limit
  let (heldAcross, heldDown) := (held across size.width, held down size.height)
  -- The Gaussian's three axes on screen, and from them its covariance there.
  let axes := gaussian.axes.map camera.turn
  let axesX := axes.map fun axis => (camera.focalX * axis.x - heldAcross * axis.z) / depth
  let axesY := axes.map fun axis => (camera.focalY * axis.y - heldDown * axis.z) / depth
  let varianceX := axesX.dot axesX + 0.3
  let varianceY := axesY.dot axesY + 0.3
  let covariance := axesX.dot axesY
  let determinant := varianceX * varianceY - covariance * covariance
  let opacity := sigmoid gaussian.opacity
  let isDrawn := lt (.float near) seen.z * lt (.float faintest) opacity
  { x := across + camera.centreX
    y := down + camera.centreY
    a := varianceY / determinant
    b := -covariance / determinant
    c := varianceX / determinant
    opacity := choose isDrawn opacity 0
    color := gaussian.color.map sigmoid
    depth := seen.z
    reachX := 3 * sqrt varianceX
    reachY := 3 * sqrt varianceY }
-- ANCHOR_END: project

end Splat

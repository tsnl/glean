import Splat.Gaussians

open Glean Glean.Std

namespace Splat

--
-- Cameras
--

-- ANCHOR: imageSize
/-- The size of every image of a scene, in pixels. -/
structure ImageSize where
  width : Nat
  height : Nat
-- ANCHOR_END: imageSize

-- ANCHOR: camera
/--
A camera. A point `p` of the world is at `rotation p + translation` as the camera sees it, with x
to its right, y down and z the way it looks: `(x, y, z)`. The camera's image shows that point at
the pixel `focal * (x / z, y / z) + centre`.
-/
structure Camera (F : DType → Shape → Type) where
  rotation : F .f32 #[3, 3]
  translation : F .f32 #[3]
  /-- Its focal length along x and along y, in pixels. -/
  focal : F .f32 #[2]
  /-- The pixel that it looks straight at. -/
  centre : F .f32 #[2]
deriving PyTree
-- ANCHOR_END: camera

--
-- Splats
--

-- ANCHOR: attribute
/-- The numbers that say how a Gaussian looks in one image: its splat. -/
inductive GaussianAttribute where
  /-- Where its centre is, in pixels. -/
  | x | y
  /-- Its shape: the inverse of its covariance on screen, which is `[[a, b], [b, c]]`. -/
  | a | b | c
  | opacity
  | red | green | blue
  /-- How far ahead of the camera it is. -/
  | depth
  /-- How far from its centre it reaches along x, and along y. -/
  | reachX | reachY
deriving DecidableEq

/-- How many attributes a splat has: `reachY` is the last. -/
def GaussianAttribute.count : Nat := GaussianAttribute.reachY.ctorIdx + 1

/-- Which column of a table of splats holds the attribute. -/
def GaussianAttribute.index (attr : GaussianAttribute) : Fin GaussianAttribute.count :=
  ⟨attr.ctorIdx, by cases attr <;> decide⟩

/-- A table with a row for each splat, and a column for each attribute, which holds its `values`. -/
def splatTable {n : Nat} (values : GaussianAttribute → Sym.Tensor .f32 #[n])
  : Sym.Tensor .f32 #[n, GaussianAttribute.count] :=
  stack (Vector.ofFn fun i : Fin GaussianAttribute.count => values (.ofNat i.val)) 1
-- ANCHOR_END: attribute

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
/-- Where the centre of each Gaussian is, as `camera` sees it: to the right, down, and ahead. -/
def seenFrom {n : Nat} (camera : Camera Sym.Tensor) (gaussians : Gaussians n Sym.Tensor)
  : Sym.Tensor .f32 #[n, 3] :=
  let turned : Sym.Tensor .f32 #[n, 3] := matmul gaussians.means (camera.rotation.swapAxes 0 1)
  let translation : Sym.Tensor .f32 #[n, 3] := camera.translation.broadcast #[n]
  turned + translation

/-- The splat of each Gaussian in the image of `camera`. -/
def project
    {n : Nat}
    (imageSize : ImageSize)
    (camera : Camera Sym.Tensor)
    (gaussians : Gaussians n Sym.Tensor)
  : Sym.Tensor .f32 #[n, GaussianAttribute.count] :=
  let ofEach (pair : Sym.Tensor .f32 #[2]) (index : Fin 2) : Sym.Tensor .f32 #[n] :=
    (pair.pick 0 index).broadcast #[n]
  let focalX := ofEach camera.focal 0
  let focalY := ofEach camera.focal 1
  let position := seenFrom camera gaussians
  let x := component position 0
  let y := component position 1
  let z := component position 2
  let depth := z.maximum (fill _ near.toFloat32)
  -- How many pixels its image is from the camera's centre.
  let across := focalX * x / depth
  let down := focalY * y / depth
  -- How a small step from the Gaussian's centre moves its image: the Jacobian of the perspective.
  -- It stretches without bound what is far to the side, so that is held to a little past the edge.
  let held (offset : Sym.Tensor .f32 #[n]) (size : Nat) : Sym.Tensor .f32 #[n] :=
    let limit : Sym.Tensor .f32 #[n] := fill _ (0.65 * size.toFloat).toFloat32
    (offset.maximum (-limit)).minimum limit
  let jacobian := matrix #v[
    #v[focalX / depth, 0, -(held across imageSize.width) / depth],
    #v[0, focalY / depth, -(held down imageSize.height) / depth]]
  -- The Gaussian's three axes on screen, and from them its covariance there.
  let toCamera : Sym.Tensor .f32 #[n, 3, 3] := camera.rotation.broadcast #[n]
  let onScreen : Sym.Tensor .f32 #[n, 2, 3] :=
    bmatmul (batch := #[n]) jacobian (bmatmul (batch := #[n]) toCamera (axes gaussians))
  let axesX := row onScreen 0
  let axesY := row onScreen 1
  let varianceX := dot axesX axesX + 0.3
  let varianceY := dot axesY axesY + 0.3
  let covariance := dot axesX axesY
  let determinant := varianceX * varianceY - covariance * covariance
  let opacity := gaussians.opacities.sigmoid
  let drawn := (fill _ near.toFloat32).lt z * (fill _ faintest.toFloat32).lt opacity
  let color := gaussians.colors.sigmoid
  splatTable fun
    | .x => across + ofEach camera.centre 0
    | .y => down + ofEach camera.centre 1
    | .a => varianceY / determinant
    | .b => -covariance / determinant
    | .c => varianceX / determinant
    | .opacity => opacity * drawn.cast .f32
    | .red => component color 0
    | .green => component color 1
    | .blue => component color 2
    | .depth => z
    | .reachX => 3 * varianceX.sqrt
    | .reachY => 3 * varianceY.sqrt
-- ANCHOR_END: project

end Splat

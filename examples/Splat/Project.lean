import Splat.Gaussians
import Splat.Scene

open Glean Glean.Std

namespace Splat

--
-- Cameras
--

-- ANCHOR: camera
/--
Where a camera is: a point `p` of the world is at `rotation p + translation` as the camera sees it,
with x to its right, y down and z the way it looks.
-/
structure Camera (F : DType → Shape → Type) where
  rotation : F .f32 #[3, 3]
  translation : F .f32 #[3]
deriving PyTree
-- ANCHOR_END: camera

-- ANCHOR: poseCamera
def Pose.camera (pose : Pose) : Camera Data :=
  let rows := #[pose.right, pose.down, pose.ahead]
  { rotation := Vector.ofFn fun i => (rows[i.val / 3]!.toArray[i.val % 3]!).toFloat32
    translation := Vector.ofFn fun i => (-(rows[i.val]!.dot pose.eye)).toFloat32 }
-- ANCHOR_END: poseCamera

--
-- Splats
--

-- ANCHOR: column
/-- The numbers that say how a Gaussian looks in one image: its splat. -/
inductive Column where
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

/-- How many columns a splat has: `reachY` is the last. -/
def Column.count : Nat := Column.reachY.ctorIdx + 1

/-- A table with a row for each splat, whose columns are `column`. -/
def splatTable {n : Nat} (column : Column → Tensor .f32 #[n]) : Tensor .f32 #[n, Column.count] :=
  stack (Vector.ofFn fun i : Fin Column.count => column (Column.ofNat i.val)) 1
-- ANCHOR_END: column

--
-- Projection
--

-- ANCHOR: drawn
/-- A Gaussian nearer the camera than this is not drawn. -/
def near : Float := 0.2

/-- Nor is one fainter than this, which changes no pixel by a whole step of its color. -/
def faintest : Float := 1 / 255
-- ANCHOR_END: drawn

-- ANCHOR: project
/-- The splat of each Gaussian in the image of `camera`. -/
def project
    {n : Nat}
    (lens : Lens)
    (camera : Camera Tensor)
    (gaussians : Gaussians n Tensor)
  : Tensor .f32 #[n, Column.count] :=
  let focal : Tensor .f32 #[n] := fill _ lens.focal.toFloat32
  -- Where each Gaussian is, as the camera sees it.
  let turned : Tensor .f32 #[n, 3] := matmul gaussians.means (camera.rotation.swapAxes 0 1)
  let translation : Tensor .f32 #[n, 3] := camera.translation.broadcast #[n]
  let position := turned + translation
  let x := component position 0
  let y := component position 1
  let z := component position 2
  let depth := z.maximum (fill _ near.toFloat32)
  -- How a small step from the Gaussian's centre moves its image: the Jacobian of the perspective.
  let jacobian := matrix #v[
    #v[focal / depth, 0, -(focal * x) / (depth * depth)],
    #v[0, focal / depth, -(focal * y) / (depth * depth)]]
  -- The Gaussian's three axes on screen, and from them its covariance there.
  let toCamera : Tensor .f32 #[n, 3, 3] := camera.rotation.broadcast #[n]
  let onScreen : Tensor .f32 #[n, 2, 3] :=
    bmatmul (batch := #[n]) jacobian (bmatmul (batch := #[n]) toCamera (axes gaussians))
  let across := row onScreen 0
  let down := row onScreen 1
  let varianceX := dot across across + 0.3
  let varianceY := dot down down + 0.3
  let covariance := dot across down
  let determinant := varianceX * varianceY - covariance * covariance
  let opacity := gaussians.opacities.sigmoid
  let drawn := (fill _ near.toFloat32).lt z * (fill _ faintest.toFloat32).lt opacity
  let color := gaussians.colors.sigmoid
  splatTable fun
    | .x => focal * x / depth + fill _ (lens.width.toFloat / 2).toFloat32
    | .y => focal * y / depth + fill _ (lens.height.toFloat / 2).toFloat32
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

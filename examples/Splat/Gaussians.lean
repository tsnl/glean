import Glean.Next.Std.Vec3

open Glean Glean.Next Glean.Next.Numbers

namespace Splat

-- ANCHOR: quaternion
/-- A quaternion, which stands for a turn once it has length 1. -/
structure Quaternion (α : Type) where
  w : α
  axis : Vec3 α

instance {α : Type} [Next.Value α] : Next.Value (Quaternion α) :=
  .via (fun q => (q.w, q.axis)) fun (w, axis) => ⟨w, axis⟩

variable {α : Type} [Add α] [Sub α] [Mul α]

def Quaternion.squaredLength (q : Quaternion α) : α :=
  q.w * q.w + q.axis.dot q.axis

def Quaternion.scale (factor : α) (q : Quaternion α) : Quaternion α :=
  ⟨factor * q.w, factor * q.axis⟩

/-- `v`, turned by `q`, which has length 1. -/
def Quaternion.turn (q : Quaternion α) (v : Vec3 α) : Vec3 α :=
  let once := q.axis.cross v
  let twice := once + once
  v + q.w * twice + q.axis.cross twice
-- ANCHOR_END: quaternion

-- ANCHOR: gaussian
/-- A Gaussian, as the numbers that training changes. -/
structure Gaussian where
  /-- Where its centre is. -/
  mean : Vec3 f32
  /-- The logarithm of how far it reaches along each of its own three axes. -/
  logScale : Vec3 f32
  /-- What turns its axes. -/
  rotation : Quaternion f32
  /-- How opaque it is, before a sigmoid. -/
  opacity : f32
  /-- Its red, green and blue, before a sigmoid. -/
  color : Vec3 f32
deriving Next.Value

def sigmoid (x : f32) : f32 :=
  1 / (1 + exp (-x))
-- ANCHOR_END: gaussian

-- ANCHOR: axes
/--
The three axes of a Gaussian, each as long as the Gaussian reaches along it. Its covariance is the
matrix that has them as columns, times the transpose of that.
-/
def Gaussian.axes (gaussian : Gaussian) : Vec3 (Vec3 f32) :=
  let unit := gaussian.rotation.scale (1 / sqrt gaussian.rotation.squaredLength)
  let along (axis : Vec3 f32) (logScale : f32) : Vec3 f32 := exp logScale * unit.turn axis
  ⟨along ⟨1, 0, 0⟩ gaussian.logScale.x, along ⟨0, 1, 0⟩ gaussian.logScale.y,
    along ⟨0, 0, 1⟩ gaussian.logScale.z⟩
-- ANCHOR_END: axes

end Splat

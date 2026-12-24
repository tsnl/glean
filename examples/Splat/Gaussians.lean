import Glean.Std.Index
import Glean.Std.Matmul
import Glean.Std.NN

open Glean Glean.Std

namespace Splat

-- ANCHOR: gaussians
/-- `n` Gaussians, as the numbers that training changes. -/
structure Gaussians (n : Nat) (F : DType → Shape → Type) where
  /-- Where the centre of each one is. -/
  means : F .f32 #[n, 3]
  /-- The logarithm of how far each one reaches along each of its own three axes. -/
  logScales : F .f32 #[n, 3]
  /-- A quaternion for each one, which turns its axes: w, x, y, z. -/
  rotations : F .f32 #[n, 4]
  /-- How opaque each one is, before a sigmoid. -/
  opacities : F .f32 #[n]
  /-- The red, green and blue of each one, before a sigmoid. -/
  colors : F .f32 #[n, 3]
deriving PyTree
-- ANCHOR_END: gaussians

-- ANCHOR: take
/-- The Gaussian in each of `rows`, and one that is all 0 where a row is -1. -/
def Gaussians.take {n : Nat} (gaussians : Gaussians n Sym.Tensor) (rows : Sym.Tensor .i32 #[n])
  : Gaussians n Sym.Tensor :=
  { means := gaussians.means.take rows
    logScales := gaussians.logScales.take rows
    rotations := gaussians.rotations.take rows
    opacities := gaussians.opacities.take rows
    colors := gaussians.colors.take rows }
-- ANCHOR_END: take

-- ANCHOR: helpers
/-- The `index`th number of each row of `rows`. -/
def component {n width : Nat} (rows : Sym.Tensor .f32 #[n, width]) (index : Fin width)
  : Sym.Tensor .f32 #[n] :=
  rows.pick 1 index

/-- The `index`th row of each matrix of `matrices`. -/
def row {n rows columns : Nat} (matrices : Sym.Tensor .f32 #[n, rows, columns]) (index : Fin rows)
  : Sym.Tensor .f32 #[n, columns] :=
  matrices.pick 1 index

/-- The dot product of each row of `a` with the same row of `b`. -/
def dot {n width : Nat} (a b : Sym.Tensor .f32 #[n, width]) : Sym.Tensor .f32 #[n] :=
  (a * b).reduce .add 1

/-- For each of `n`, the matrix whose entries are `entries`. -/
def matrix
    {n rows columns : Nat}
    (entries : Vector (Vector (Sym.Tensor .f32 #[n]) columns) rows)
  : Sym.Tensor .f32 #[n, rows, columns] :=
  stack (entries.map fun entry => (stack entry 1 : Sym.Tensor .f32 #[n, columns])) 1
-- ANCHOR_END: helpers

-- ANCHOR: rotation
/-- The rotation that each quaternion stands for, once it has length 1. -/
def rotationMatrix {n : Nat} (quaternions : Sym.Tensor .f32 #[n, 4]) : Sym.Tensor .f32 #[n, 3, 3] :=
  let length : Sym.Tensor .f32 #[n, 4] := (dot quaternions quaternions).sqrt.broadcastTrailing #[4]
  let unit := quaternions / length
  let w := component unit 0
  let x := component unit 1
  let y := component unit 2
  let z := component unit 3
  matrix #v[
    #v[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    #v[2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    #v[2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
-- ANCHOR_END: rotation

-- ANCHOR: axes
/--
The three axes of each Gaussian, as the columns of a matrix: each as long as the Gaussian reaches
along it. The Gaussian's covariance is this matrix times its transpose.
-/
def axes {n : Nat} (gaussians : Gaussians n Sym.Tensor) : Sym.Tensor .f32 #[n, 3, 3] :=
  let reach : Sym.Tensor .f32 #[n, 3, 3] := gaussians.logScales.exp.insertBroadcast 1 3
  rotationMatrix gaussians.rotations * reach
-- ANCHOR_END: axes

end Splat

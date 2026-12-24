import Glean.Lower.Compile
import Splat.Density

open Glean Glean.Lower

namespace Splat

--
-- PLY files of Gaussians, with the names that the original implementation gives their numbers
--

-- ANCHOR: columns
/-- What `f_dc` is to a color: the constant spherical harmonic, which is the same every way. -/
private def constantHarmonic : Float32 := 0.28209479

/-- The numbers that a file holds for each Gaussian: the name of each, and what it is in a row. -/
private def columns {n : Nat} (gaussians : Gaussians n Buffer)
  : IO (List (String × (Nat → Float32))) := do
  let table (names : List String) (leaf : Array Float32) : List (String × (Nat → Float32)) :=
    names.zipIdx.map fun (name, i) => (name, fun row => leaf[names.length * row + i]!)
  let harmonic (color : Float32) := (1 / (1 + (-color).exp) - 0.5) / constantHarmonic
  pure (
    table ["x", "y", "z"] (← gaussians.means.read).toArray ++
    table ["f_dc_0", "f_dc_1", "f_dc_2"] ((← gaussians.colors.read).toArray.map harmonic) ++
    table ["opacity"] (← gaussians.opacities.read).toArray ++
    table ["scale_0", "scale_1", "scale_2"] (← gaussians.logScales.read).toArray ++
    table ["rot_0", "rot_1", "rot_2", "rot_3"] (← gaussians.rotations.read).toArray)
-- ANCHOR_END: columns

private def pushFloat (bytes : ByteArray) (value : Float32) : ByteArray :=
  ([0, 8, 16, 24] : List UInt32).foldl (init := bytes) fun bytes shift =>
    bytes.push (value.toBits >>> shift).toUInt8

/-- Write the Gaussians that the rows of `gaussians` hold. -/
def writePly {n : Nat} (path : System.FilePath) (gaussians : Gaussians n Buffer) : IO Unit := do
  let columns ← columns gaussians
  let rows := aliveRows (← gaussians.opacities.read).toArray
  let header := s!"ply\nformat binary_little_endian 1.0\nelement vertex {rows.size}\n" ++
    String.join (columns.map fun (name, _) => s!"property float {name}\n") ++ "end_header\n"
  IO.FS.writeBinFile path (rows.foldl (init := header.toUTF8) fun bytes row =>
    columns.foldl (init := bytes) fun bytes (_, value) => pushFloat bytes (value row))

end Splat

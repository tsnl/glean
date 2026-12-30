import Glean.Next.Compile
import Splat.Density

open Glean Glean.Next

namespace Splat

/-- The Gaussians that the rows of `model` hold, as they are on the host. -/
def Model.alive {n : Nat} (model : (Value.ty (Model n)).Host) : Array (Value.ty Gaussian).Host :=
  let gaussians : Array (Value.ty Gaussian).Host := model.1.toArray.map (·.1)
  gaussians.filter fun (_, _, _, opacity, _) => unused / 2 < opacity

--
-- PLY files of Gaussians, with the names that the original implementation gives their numbers
--

-- ANCHOR: columns
/-- What `f_dc` is to a color: the constant spherical harmonic, which is the same every way. -/
private def constantHarmonic : Float := 0.28209479

/-- The numbers that a file holds for `gaussian`, each with its name. -/
private def columns (gaussian : (Value.ty Gaussian).Host) : List (String × Float) :=
  let ((x, y, z), (scaleX, scaleY, scaleZ), (w, turnX, turnY, turnZ), opacity, red, green, blue) :=
    gaussian
  let harmonic (color : Float) := (1 / (1 + (-color).exp) - 0.5) / constantHarmonic
  [("x", x), ("y", y), ("z", z),
    ("f_dc_0", harmonic red), ("f_dc_1", harmonic green), ("f_dc_2", harmonic blue),
    ("opacity", opacity), ("scale_0", scaleX), ("scale_1", scaleY), ("scale_2", scaleZ),
    ("rot_0", w), ("rot_1", turnX), ("rot_2", turnY), ("rot_3", turnZ)]
-- ANCHOR_END: columns

private def pushFloat (bytes : ByteArray) (value : Float) : ByteArray :=
  ([0, 8, 16, 24] : List UInt32).foldl (init := bytes) fun bytes shift =>
    bytes.push (value.toFloat32.toBits >>> shift).toUInt8

/-- Write `gaussians` to the file at `path`. -/
def writePly (path : System.FilePath) (gaussians : Array (Value.ty Gaussian).Host) : IO Unit := do
  let names := (columns (Value.ty Gaussian).zero).map (·.1)
  let header := s!"ply\nformat binary_little_endian 1.0\nelement vertex {gaussians.size}\n" ++
    String.join (names.map (s!"property float {·}\n")) ++ "end_header\n"
  IO.FS.writeBinFile path (gaussians.foldl (init := header.toUTF8) fun bytes gaussian =>
    (columns gaussian).foldl (init := bytes) fun bytes (_, value) => pushFloat bytes value)

end Splat

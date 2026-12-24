import Glean.Lower.Compile
import Splat.Train
import Splat.Vec3

open Glean Glean.Lower

namespace Splat

/-!
A capture: photographs of a scene, with what COLMAP worked out from them. COLMAP writes three
files, each a count and then that many records, every number with its lowest byte first.
-/

--
-- Reading records
--

/-- Reads a file's bytes in order: the state is how many of them are read. -/
private abbrev Read := ReaderT ByteArray (StateT Nat (Except String))

/-- The next `width` bytes, as one whole number. -/
private def natural (width : Nat) : Read Nat := do
  let bytes ← read
  let start ← modifyGet fun place => (place, place + width)
  if bytes.size < start + width then throw "it ends too soon"
  pure ((List.range width).foldr (fun i number => number * 256 + bytes[start + i]!.toNat) 0)

private def real : Read Float := do
  pure (Float.ofBits (← natural 8).toUInt64)

private def vec3 : Read Vec3 := do
  pure ⟨← real, ← real, ← real⟩

/-- The bytes up to the next one that is 0, as text. -/
private partial def text (soFar : String := "") : Read String := do
  match ← natural 1 with
  | 0 => pure soFar
  | byte => text (soFar.push (Char.ofNat byte))

private def skip (width : Nat) : Read Unit :=
  modify (· + width)

/-- The records of the file at `path`. -/
private def records {α : Type} (path : System.FilePath) (record : Read α) : IO (Array α) := do
  let all : Read (Array α) := do (Array.range (← natural 8)).mapM fun _ => record
  match (all.run (← IO.FS.readBinFile path)).run' 0 with
  | .ok records => pure records
  | .error problem => throw (.userError s!"{path}: {problem}")

--
-- What COLMAP records
--

/-- A kind of camera: how large the images were that COLMAP saw, and how it made them. -/
private structure Intrinsics where
  id : Nat
  width : Nat
  height : Nat
  focalX : Float
  focalY : Float
  centreX : Float
  centreY : Float

private def intrinsics : Read Intrinsics := do
  let id ← natural 4
  let model ← natural 4
  let width ← natural 8
  let height ← natural 8
  let focalX ← real
  let focalY ← match model with
    | 0 => pure focalX
    | 1 => real
    | _ => throw "its camera bends straight lines: undistort the images with COLMAP first"
  pure { id, width, height, focalX, focalY, centreX := ← real, centreY := ← real }

/-- Where a photograph was taken from: `rotation` is a quaternion, w, x, y, z. -/
private structure Pose where
  rotation : Array Float
  translation : Vec3
  intrinsics : Nat
  name : String

private def pose : Read Pose := do
  skip 4
  let rotation := #[← real, ← real, ← real, ← real]
  let translation ← vec3
  let intrinsics ← natural 4
  let name ← text
  -- Where the photograph shows each point, which the points say too.
  skip (24 * (← natural 8))
  pure { rotation, translation, intrinsics, name }

-- ANCHOR: point
/-- A point of the scene that several photographs show, and its color in them. -/
structure Point where
  position : Vec3
  /-- Red, green and blue, each from 0 to 1. -/
  color : Vec3
deriving Inhabited
-- ANCHOR_END: point

private def point : Read Point := do
  skip 8
  let position ← vec3
  let channel : Read Float := do pure ((← natural 1).toFloat / 255)
  let color : Vec3 := ⟨← channel, ← channel, ← channel⟩
  skip 8
  -- Which photographs show it.
  skip (8 * (← natural 8))
  pure { position, color }

--
-- Cameras
--

-- ANCHOR: eye
/-- The world's three axes as the camera of `pose` sees them: the columns of its rotation. -/
private def Pose.axes (pose : Pose) : Array Vec3 :=
  (#[⟨1, 0, 0⟩, ⟨0, 1, 0⟩, ⟨0, 0, 1⟩] : Array Vec3).map (·.turned pose.rotation)

/-- Where the camera of `pose` is: the point of the world that it sees at 0. -/
private def Pose.eye (pose : Pose) : Vec3 :=
  let along := pose.axes.map fun axis => -(axis.dot pose.translation)
  ⟨along[0]!, along[1]!, along[2]!⟩
-- ANCHOR_END: eye

-- ANCHOR: poseCamera
/--
The camera of `pose`, once the scene is moved so that `origin` is at 0 and is then made `scale`
times as large. Its images are as large as `frame`, however large COLMAP saw them.
-/
private def Pose.camera
    (pose : Pose)
    (device : Runtime.Device)
    (intrinsics : Intrinsics)
    (frame : Frame)
    (origin : Vec3)
    (scale : Float)
  : IO (Camera Buffer) := do
  let translation := scale * (origin.turned pose.rotation + pose.translation)
  let across := frame.width.toFloat / intrinsics.width.toFloat
  let down := frame.height.toFloat / intrinsics.height.toFloat
  let upload {shape : Shape} (values : Array Float) : IO (Buffer .f32 shape) :=
    device.upload (Vector.ofFn fun i => values[i.val]!.toFloat32)
  pure {
    rotation := ← upload ((Array.range 9).map fun i => pose.axes[i % 3]!.toArray[i / 3]!)
    translation := ← upload translation.toArray
    focal := ← upload #[across * intrinsics.focalX, down * intrinsics.focalY]
    centre := ← upload #[across * intrinsics.centreX, down * intrinsics.centreY] }
-- ANCHOR_END: poseCamera

--
-- Captures
--

-- ANCHOR: capture
structure Capture (frame : Frame) where
  /-- In the order of their photographs' names. -/
  shots : Array (Shot frame Buffer)
  /-- Where the cameras are. -/
  eyes : Array Vec3
  points : Array Point
-- ANCHOR_END: capture

-- ANCHOR: pixels
/-- The pixels of the PPM file at `path`, which is as large as `frame`: a byte for each channel. -/
private def readPixels (frame : Frame) (path : System.FilePath)
  : IO (Value Float32 #[frame.height, frame.width, 3]) := do
  let bytes ← IO.FS.readBinFile path
  let header := s!"P6\n{frame.width} {frame.height}\n255\n".toUTF8
  let pixels := bytes.extract header.size bytes.size
  unless bytes.extract 0 header.size == header && pixels.size == frame.width * frame.height * 3 do
    throw (.userError s!"{path} is not a PPM file of {frame.width} by {frame.height} pixels")
  pure (Vector.ofFn fun i => (pixels[i.val]!.toFloat / 255).toFloat32)
-- ANCHOR_END: pixels

-- ANCHOR: load
/--
The capture in `directory`, its photographs as PPM files, moved and scaled so that its cameras are
around 0 and the farthest of them is 1 from it.
-/
def Capture.load
    (device : Runtime.Device)
    (frame : Frame)
    (directory : System.FilePath)
  : IO (Capture frame) := do
  let sparse := directory / "sparse" / "0"
  let cameras ← records (sparse / "cameras.bin") intrinsics
  let poses ← records (sparse / "images.bin") pose
  let points ← records (sparse / "points3D.bin") point
  let eyes := poses.map (·.eye)
  let origin : Vec3 := (1 / eyes.size.toFloat) * eyes.foldl (· + ·) ⟨0, 0, 0⟩
  let scale := 1 / (eyes.map fun eye => (eye - origin).length).foldl max 0
  let moved (place : Vec3) : Vec3 := scale * (place - origin)
  let shots ← (poses.qsort (·.name < ·.name)).mapM fun pose => do
    let some intrinsics := cameras.find? (·.id == pose.intrinsics)
      | throw (.userError s!"{pose.name} has no camera")
    let file := (directory / "images" / pose.name).withExtension "ppm"
    pure {
      camera := ← pose.camera device intrinsics frame origin scale
      photograph := ← device.upload (← readPixels frame file) }
  pure {
    shots
    eyes := eyes.map moved
    points := points.map fun point => { point with position := moved point.position } }
-- ANCHOR_END: load

end Splat

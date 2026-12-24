import Glean.Lower.Backend
import Splat.Colmap
import Splat.Density
import Splat.Ply
import Splat.Png
import Splat.Tiles

open Glean Glean.Std Glean.Lower

namespace Splat

--
-- The scene, and how it is drawn
--

-- ANCHOR: setup
/-- Where the capture is, and how large its photographs were made. -/
def captured : System.FilePath := "data/tandt/truck"
def frame : Frame := { width := 256, height := 144 }

def tiles : Tiles := { size := 8, capacity := 512 }

/-- How many Gaussians the device has rows for, and how many of them training starts with. -/
def capacity : Nat := 24576
def initial : Nat := 8192

def density : Density := {}

/-- How many steps there are from one time that `main` looks at the Gaussians to the next. -/
def checkpoint : Nat := 1000
-- ANCHOR_END: setup

/-- The leaf whose `n` rows are each `row` of its number. -/
private def withRows {shape : Shape} (n : Nat) (row : Nat → Array Float)
  : Imm.HostTensor .f32 shape :=
  let width := shape.numel / n
  let rows := (Array.range n).map row
  Vector.ofFn fun i => (rows[i.val / width]!)[i.val % width]!.toFloat32

-- ANCHOR: initial
/-- What a sigmoid makes `p` from. -/
private def logit (p : Float) : Float :=
  Float.log (p / (1 - p))

/-- How far `camera` is from `point`: the length of where it sees the point. -/
private def distance (camera : Camera Imm.HostTensor) (point : Vec3) : Float :=
  let seen := (Array.range 3).map fun row =>
    (Array.range 3).foldl (init := camera.translation[row]!.toFloat) fun sum axis =>
      sum + camera.rotation[3 * row + axis]!.toFloat * point.toArray[axis]!
  (seen.foldl (fun sum along => sum + along * along) 0).sqrt

/-- How far a Gaussian reaches at first, for each 1 that it is from the nearest camera. -/
def initialReach : Float := 0.015

/--
A faint round Gaussian at each of `initial` of the points that COLMAP found, of the point's
color, and as small as a pixel or two in the photograph taken nearest to it.
-/
def Capture.gaussians (capture : Capture) : Gaussians capacity Imm.HostTensor :=
  let point (row : Nat) := capture.points[row % initial * capture.points.size / initial]!
  let reach (row : Nat) :=
    let distances := capture.photographs.map (distance ·.camera (point row).position)
    initialReach * (distances.toList.min?).getD 0
  { means := withRows capacity fun row => (point row).position.toArray
    logScales := withRows capacity fun row => Array.replicate 3 (Float.log (reach row))
    rotations := withRows capacity fun _ => #[1, 0, 0, 0]
    opacities := withRows capacity fun row => #[if row < initial then logit 0.1 else unused]
    -- No number has a sigmoid of 0 or of 1, so the colors are kept a little inside them.
    colors := withRows capacity fun row =>
      (point row).color.toArray.map fun channel => logit (0.01 + 0.98 * channel) }
-- ANCHOR_END: initial

--
-- Programs
--

-- ANCHOR: view
structure Scene (F : DType → Shape → Type) where
  gaussians : Gaussians capacity F
  camera : Camera F
deriving PyTree

structure Image (F : DType → Shape → Type) where
  pixels : F .f32 #[frame.height, frame.width, 3]
deriving PyTree

def view (scene : Scene Sym.Tensor) : Image Sym.Tensor :=
  { pixels := renderTiles frame tiles (project frame scene.camera scene.gaussians) }
-- ANCHOR_END: view

-- ANCHOR: score
structure Compared (F : DType → Shape → Type) where
  image : F .f32 #[frame.height, frame.width, 3]
  photograph : F .f32 #[frame.height, frame.width, 3]
deriving PyTree

structure Scores (F : DType → Shape → Type) where
  squaredError : F .f32 #[]
  similarity : F .f32 #[]
deriving PyTree

def score (pair : Compared Sym.Tensor) : Scores Sym.Tensor :=
  let difference := pair.image - pair.photograph
  { squaredError := (difference * difference).mean, similarity := ssim pair.image pair.photograph }
-- ANCHOR_END: score

/-- The number that a scalar holds. -/
private def number (scalar : Imm.Tensor .f32 #[]) : IO Float := do
  pure (← scalar.read).toArray[0]!.toFloat

/-- The programs that the device runs, each staged and compiled once. -/
structure Programs where
  step : TrainingInputs frame capacity Imm.Tensor → IO (TrainingOutputs capacity Imm.Tensor)
  densify : Model capacity Imm.Tensor → IO (Model capacity Imm.Tensor)
  view : Scene Imm.Tensor → IO (Image Imm.Tensor)
  score : Compared Imm.Tensor → IO (Scores Imm.Tensor)

-- ANCHOR: compile
def Programs.compile (backend : Backend) : IO Programs := do
  pure {
    step := ← backend.compile (trainingStep (renderTiles frame tiles))
    densify := ← backend.compile density.apply
    view := ← backend.compile Splat.view
    score := ← backend.compile Splat.score }
-- ANCHOR_END: compile

--
-- Training
--

-- ANCHOR: advance
/-- One more step for `model`, on one of `shots` at random, and density control if it is due. -/
def Programs.advance
    (programs : Programs)
    (shots : Array (Shot frame Imm.Tensor))
    (model : Model capacity Imm.Tensor)
    (step : Nat)
  : IO (TrainingOutputs capacity Imm.Tensor) := do
  let some shot := shots[← IO.rand 0 (shots.size - 1)]?
    | throw (.userError "there are no photographs to train on")
  let after ← programs.step { model, shot }
  if density.due step then
    pure { after with model := ← programs.densify after.model }
  else
    pure after
-- ANCHOR_END: advance

--
-- Evaluation
--

-- ANCHOR: evaluate
/--
How well `gaussians` show the photographs that are `held` out: the mean over them of the peak
signal-to-noise ratio, in decibels, and of the structural similarity.
-/
def evaluate
    (programs : Programs)
    (gaussians : Gaussians capacity Imm.Tensor)
    (held : Array Photograph)
  : IO (Float × Float) := do
  let scores ← held.mapM fun photograph => do
    let shot := photograph.shot frame
    let image ← programs.view { gaussians, camera := shot.camera }
    let scores ← programs.score { image := image.pixels, photograph := shot.photograph }
    pure (-10 * Float.log10 (← number scores.squaredError), ← number scores.similarity)
  let mean (values : Array Float) := values.foldl (· + ·) 0 / values.size.toFloat
  pure (mean (scores.map (·.1)), mean (scores.map (·.2)))
-- ANCHOR_END: evaluate

--
-- Pictures
--

private def floats {shape : Shape} (values : Imm.HostTensor .f32 shape) : Array Float :=
  values.toArray.map (·.toFloat)

/-- Write `images`, each as large as the frame, side by side. -/
def writeStrip (path : System.FilePath) (images : Array (Array Float)) : IO Unit :=
  let row (y : Nat) := images.flatMap fun image =>
    image.extract (y * frame.width * 3) ((y + 1) * frame.width * 3)
  writePng path (frame.width * images.size) frame.height ((Array.range frame.height).flatMap row)

/-- What `camera` sees of `gaussians`. -/
def picture
    (programs : Programs)
    (gaussians : Gaussians capacity Imm.Tensor)
    (camera : Camera Imm.Tensor)
  : IO (Array Float) := do
  let image ← programs.view { gaussians, camera }
  pure (floats (← image.pixels.read))

/-- `photograph` as `writeStrip` takes an image. -/
def Photograph.picture (photograph : Photograph) : Array Float :=
  floats (photograph.shot frame).photograph

/-- `count` of `items`, evenly spread through them. -/
def spread {α : Type} [Inhabited α] (items : Array α) (count : Nat) : Array α :=
  (Array.range count).map fun i => items[i * items.size / count]!

end Splat

open Splat in
-- ANCHOR: main
def main (args : List String) : IO Unit := do
  let steps := (args.findSome? String.toNat?).getD 3000
  let out : System.FilePath := (args.find? (·.toNat?.isNone)).getD "out"
  IO.FS.createDirAll out
  let backend := Backend.webgpu (← WebGPU.Device.create)
  IO.println s!"running on {← backend.name}"
  let capture ← Capture.load frame captured
  -- ANCHOR: held
  let (held, shots) := capture.photographs.zipIdx.partition (·.2 % 8 == 0)
  let held := held.map (·.1)
  let shots := shots.map (·.1)
  -- ANCHOR_END: held
  IO.println s!"{shots.size} photographs to train on, and {held.size} held out"
  writeStrip (out / "photographs.png") ((spread shots 4).map (·.picture))
  let start ← IO.monoMsNow
  let programs ← Programs.compile backend
  IO.println s!"staged and compiled in {(← IO.monoMsNow) - start} ms"
  IO.setRandSeed 7
  let start ← IO.monoMsNow
  -- ANCHOR: put
  let shots ← shots.mapM fun photograph => backend.put (photograph.shot frame)
  let mut model ← backend.put (Model.untrained capture.gaussians)
  -- ANCHOR_END: put
  let mut progress := #[← picture programs model.gaussians held[0]!.camera]
  -- ANCHOR: loop
  for step in [1:steps + 1] do
    let after ← programs.advance shots model step
    model := after.model
    if step % checkpoint == 0 || step == steps then
      let gaussians ← PyTree.read model.gaussians
      IO.println (s!"step {step}: loss {← number after.loss}, " ++
        s!"{(aliveRows gaussians).size} Gaussians ({(← IO.monoMsNow) - start} ms)")
      writePly (out / s!"step-{step}.ply") gaussians
      progress := progress.push (← picture programs model.gaussians held[0]!.camera)
  -- ANCHOR_END: loop
  writeStrip (out / "first.png") (progress.extract 0 1)
  writeStrip (out / "progress.png") (progress.push held[0]!.picture)
  let (psnr, similarity) ← evaluate programs model.gaussians held
  IO.println s!"held-out views: PSNR {psnr} dB, SSIM {similarity}"
  let few := spread held 4
  writeStrip (out / "held-out.png") (← few.mapM (picture programs model.gaussians ·.camera))
  writeStrip (out / "held-out-truth.png") (few.map (·.picture))
-- ANCHOR_END: main

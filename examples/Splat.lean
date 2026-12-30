import Glean.Lower.Compile
import Glean.Lower.Print
import Splat.Colmap
import Splat.Density
import Splat.Ply
import Splat.Tiles

open Glean Glean.Std Glean.Lower

namespace Splat

--
-- The scene, and how it is drawn
--

-- ANCHOR: setup
/-- Where the capture is, and how large its photographs are made. -/
def captured : System.FilePath := "data/tandt/truck"
def imageSize : ImageSize := { width := 256, height := 144 }

def tiles : Tiles := { size := 8, capacity := 512 }

/-- How many Gaussians the device has rows for, and how many of them training starts with. -/
def capacity : Nat := 24576
def initial : Nat := 8192

def density : Density := {}

/-- How many steps there are from one time that `main` looks at the Gaussians to the next. -/
def checkpoint : Nat := 1000
-- ANCHOR_END: setup

/-- The leaf whose rows, one for each that the device has, are each `row` of its number. -/
private def uploadRows {shape : Shape} (device : Runtime.Device) (row : Nat → Array Float)
  : IO (Buffer .f32 shape) :=
  let width := shape.numel / capacity
  let rows := (Array.range capacity).map row
  device.upload (Vector.ofFn fun i => (rows[i.val / width]!)[i.val % width]!.toFloat32)

-- ANCHOR: initial
/-- What a sigmoid makes `p` from. -/
private def logit (p : Float) : Float :=
  Float.log (p / (1 - p))

/-- How far a Gaussian reaches at first, for each 1 that it is from the nearest camera. -/
def initialReach : Float := 0.015

/--
A faint round Gaussian at each of `initial` of the points that COLMAP found, of the point's
color, and as small as a pixel or two in the photograph taken nearest to it.
-/
def Capture.gaussians (device : Runtime.Device) (capture : Capture imageSize)
  : IO (Gaussians capacity Buffer) := do
  let point (row : Nat) := capture.points[row % initial * capture.points.size / initial]!
  let reach (row : Nat) :=
    let distances := capture.eyes.map fun eye => (eye - (point row).position).length
    initialReach * (distances.toList.min?).getD 0
  pure {
    means := ← uploadRows device fun row => (point row).position.toArray
    logScales := ← uploadRows device fun row => Array.replicate 3 (Float.log (reach row))
    rotations := ← uploadRows device fun _ => #[1, 0, 0, 0]
    opacities := ← uploadRows device fun row => #[if row < initial then logit 0.1 else unused]
    -- No number has a sigmoid of 0 or of 1, so the colors are kept a little inside them.
    colors := ← uploadRows device fun row =>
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
  pixels : F .f32 #[imageSize.height, imageSize.width, 3]
deriving PyTree

def view (scene : Scene Tensor) : Image Tensor :=
  { pixels := renderTiles imageSize tiles (project imageSize scene.camera scene.gaussians) }
-- ANCHOR_END: view

-- ANCHOR: score
structure Compared (F : DType → Shape → Type) where
  image : F .f32 #[imageSize.height, imageSize.width, 3]
  photograph : F .f32 #[imageSize.height, imageSize.width, 3]
deriving PyTree

structure Scores (F : DType → Shape → Type) where
  squaredError : F .f32 #[]
  similarity : F .f32 #[]
deriving PyTree

def score (pair : Compared Tensor) : Scores Tensor :=
  let difference := pair.image - pair.photograph
  { squaredError := (difference * difference).mean, similarity := ssim pair.image pair.photograph }
-- ANCHOR_END: score

/-- The number that a scalar holds. -/
private def number (scalar : Buffer .f32 #[]) : IO Float := do
  pure (← scalar.read)[0].toFloat

/-- The programs that the device runs, each staged and compiled once. -/
structure Programs where
  untrained : Gaussians capacity Buffer → IO (Model capacity Buffer)
  step : TrainingInputs imageSize capacity Buffer → IO (TrainingOutputs capacity Buffer)
  densify : Model capacity Buffer → IO (Model capacity Buffer)
  view : Scene Buffer → IO (Image Buffer)
  score : Compared Buffer → IO (Scores Buffer)

-- ANCHOR: compile
def Programs.compile (device : Runtime.Device) : IO Programs := do
  pure {
    untrained := ← device.compile Model.untrained
    step := ← device.compile (trainingStep (renderTiles imageSize tiles))
    densify := ← device.compile density.apply
    view := ← device.compile Splat.view
    score := ← device.compile Splat.score }
-- ANCHOR_END: compile

--
-- Training
--

-- ANCHOR: advance
/-- One more step for `model`, on one of `shots` at random, and density control if it is due. -/
def Programs.advance
    (programs : Programs)
    (shots : Array (Shot imageSize Buffer))
    (model : Model capacity Buffer)
    (step : Nat)
  : IO (TrainingOutputs capacity Buffer) := do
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
    (gaussians : Gaussians capacity Buffer)
    (held : Array (Shot imageSize Buffer))
  : IO (Float × Float) := do
  let scores ← held.mapM fun shot => do
    let image ← programs.view { gaussians, camera := shot.camera }
    let scores ← programs.score { image := image.pixels, photograph := shot.photograph }
    pure (-10 * Float.log10 (← number scores.squaredError), ← number scores.similarity)
  let mean (values : Array Float) := values.foldl (· + ·) 0 / values.size.toFloat
  pure (mean (scores.map (·.1)), mean (scores.map (·.2)))
-- ANCHOR_END: evaluate

--
-- Pictures
--

/-- Write `images` side by side. -/
def writeStrip
    (path : System.FilePath)
    (images : Array (Buffer .f32 #[imageSize.height, imageSize.width, 3]))
  : IO Unit := do
  let images ← images.mapM fun image => do pure (← image.read).toArray
  let row (y : Nat) := images.flatMap fun image =>
    image.extract (y * imageSize.width * 3) ((y + 1) * imageSize.width * 3)
  let channels := (Array.range imageSize.height).flatMap row
  let strip : Raster.Image :=
    { width := imageSize.width * images.size, height := imageSize.height, format := .rgb
      data := ⟨channels.map fun channel => (channel * 255 + 0.5).toUInt8⟩ }
  strip.save path.toString

/-- What `camera` sees of `gaussians`. -/
def picture
    (programs : Programs)
    (gaussians : Gaussians capacity Buffer)
    (camera : Camera Buffer)
  : IO (Buffer .f32 #[imageSize.height, imageSize.width, 3]) := do
  pure (← programs.view { gaussians, camera }).pixels

/-- `count` of `items`, evenly spread through them. -/
def spread {α : Type} (items : Array α) (count : Nat) : Array α :=
  (Array.range count).filterMap fun i => items[i * items.size / count]?

end Splat

open Splat in
-- ANCHOR: main
def main (args : List String) : IO Unit := do
  if args == ["plan"] then
    let step := trainingStep (n := capacity) (renderTiles imageSize tiles)
    IO.println (← IO.ofExcept (Program.stage step))
    return
  let steps := (args.findSome? String.toNat?).getD 3000
  let out : System.FilePath := (args.find? (·.toNat?.isNone)).getD "out"
  IO.FS.createDirAll out
  let device ← Runtime.Device.create
  IO.println s!"running on {← device.name}"
  let capture ← Capture.load device imageSize captured
  -- ANCHOR: held
  let (held, shots) := capture.shots.zipIdx.partition (·.2 % 8 == 0)
  let held := held.map (·.1)
  let shots := shots.map (·.1)
  -- ANCHOR_END: held
  let some first := held[0]? | throw (.userError "there are no photographs")
  IO.println s!"{shots.size} photographs to train on, and {held.size} held out"
  writeStrip (out / "photographs.png") ((spread shots 4).map (·.photograph))
  let start ← IO.monoMsNow
  let programs ← Programs.compile device
  IO.println s!"staged and compiled in {(← IO.monoMsNow) - start} ms"
  IO.setRandSeed 7
  let start ← IO.monoMsNow
  -- ANCHOR: start
  let mut model ← programs.untrained (← capture.gaussians device)
  -- ANCHOR_END: start
  let mut progress := #[← picture programs model.gaussians first.camera]
  -- ANCHOR: loop
  for step in [1:steps + 1] do
    let after ← programs.advance shots model step
    model := after.model
    if step % checkpoint == 0 || step == steps then
      let alive := aliveRows (← model.gaussians.opacities.read).toArray
      IO.println (s!"step {step}: loss {← number after.loss}, " ++
        s!"{alive.size} Gaussians ({(← IO.monoMsNow) - start} ms)")
      writePly (out / s!"step-{step}.ply") model.gaussians
      progress := progress.push (← picture programs model.gaussians first.camera)
  -- ANCHOR_END: loop
  writeStrip (out / "first.png") (progress.extract 0 1)
  writeStrip (out / "progress.png") (progress.push first.photograph)
  let (psnr, similarity) ← evaluate programs model.gaussians held
  IO.println s!"held-out views: PSNR {psnr} dB, SSIM {similarity}"
  let few := spread held 4
  writeStrip (out / "held-out.png") (← few.mapM (picture programs model.gaussians ·.camera))
  writeStrip (out / "held-out-truth.png") (few.map (·.photograph))
-- ANCHOR_END: main

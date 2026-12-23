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
/-- Where `examples/fetch-truck.sh` leaves the capture, and how large it makes the photographs. -/
def captured : System.FilePath := "data/truck"
def frame : Frame := { width := 256, height := 144 }

def tiles : Tiles := { size := 8, capacity := 512 }

/-- How many Gaussians the device has rows for, and how many of them training starts with. -/
def capacity : Nat := 24576
def initial : Nat := 8192

def density : Density := {}

/-- How many rounds of `density.every` steps the device takes before the Gaussians come back. -/
def rounds : Nat := 10
def checkpoint : Nat := rounds * density.every
-- ANCHOR_END: setup

/-- The leaf whose `n` rows are each `row` of its number. -/
private def withRows {shape : Shape} (n : Nat) (row : Nat → Array Float) : HostData .f32 shape :=
  let width := shape.numel / n
  let rows := (Array.range n).map row
  Vector.ofFn fun i => (rows[i.val / width]!)[i.val % width]!.toFloat32

-- ANCHOR: initial
/-- What a sigmoid makes `p` from. -/
private def logit (p : Float) : Float :=
  Float.log (p / (1 - p))

/-- How far `camera` is from `point`: the length of where it sees the point. -/
private def distance (camera : Camera HostData) (point : Vec3) : Float :=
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
def Capture.gaussians (capture : Capture) : Gaussians capacity HostData :=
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

def view (scene : Scene Tensor) : Image Tensor :=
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

def score (pair : Compared Tensor) : Scores Tensor :=
  let difference := pair.image - pair.photograph
  { squaredError := (difference * difference).mean, similarity := ssim pair.image pair.photograph }
-- ANCHOR_END: score

/-- The number that a scalar holds. -/
private def number (scalar : Data .f32 #[]) : IO Float := do
  pure (← scalar.read).toArray[0]!.toFloat

/-- The programs that the device runs, each staged and compiled once. -/
structure Programs (photographs : Nat) where
  train :
    RunInputs frame capacity photographs #[rounds, density.every] Data →
      IO (TrainingOutputs capacity Data)
  view : Scene Data → IO (Image Data)
  score : Compared Data → IO (Scores Data)

-- ANCHOR: compile
def Programs.compile {photographs : Nat} (backend : Backend) : IO (Programs photographs) := do
  pure {
    train := ← backend.compile (trainingRounds density (renderTiles frame tiles))
    view := ← backend.compile Splat.view
    score := ← backend.compile Splat.score }
-- ANCHOR_END: compile

--
-- Training
--

-- ANCHOR: training
/-- What training has come to after `step` steps. -/
structure Training where
  step : Nat := 0
  gaussians : Gaussians capacity Data
  state : AdamState (Gaussians capacity) Data := AdamState.init (P := Gaussians capacity)
  /-- The loss at the last step. -/
  loss : Float := 0
  random : StdGen
-- ANCHOR_END: training

-- ANCHOR: advance
/-- `checkpoint` more steps, each on one of `shots` at random. -/
def Training.advance
    {photographs : Nat}
    (training : Training)
    (programs : Programs photographs)
    (shots : Stacked photographs (Shot frame) Data)
  : IO Training := do
  let draw : StateM StdGen Int32 := modifyGet fun random =>
    let (chosen, random) := randNat random 0 (photographs - 1)
    (chosen.toInt32, random)
  let drawAll : StateM StdGen (HostData .i32 #[rounds, density.every]) := Vector.ofFnM fun _ => draw
  let (order, random) := drawAll.run training.random
  let after ← programs.train
    { gaussians := training.gaussians, state := training.state
      before := .host ⟨#[training.step.toInt32], rfl⟩, shots, order }
  pure
    { step := training.step + checkpoint
      gaussians := after.gaussians
      state := after.state
      loss := ← number after.loss
      random }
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
    {photographs : Nat}
    (programs : Programs photographs)
    (gaussians : Gaussians capacity Data)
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

private def floats {shape : Shape} (values : HostData .f32 shape) : Array Float :=
  values.toArray.map (·.toFloat)

/-- Write `images`, each as large as the frame, side by side. -/
def writeStrip (path : System.FilePath) (images : Array (Array Float)) : IO Unit :=
  let row (y : Nat) := images.flatMap fun image =>
    image.extract (y * frame.width * 3) ((y + 1) * frame.width * 3)
  writePng path (frame.width * images.size) frame.height ((Array.range frame.height).flatMap row)

/-- What `camera` sees of `gaussians`. -/
def picture
    {photographs : Nat}
    (programs : Programs photographs)
    (gaussians : Gaussians capacity Data)
    (camera : Camera Data)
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
  let mut training : Training :=
    { gaussians := ← backend.put capture.gaussians, random := mkStdGen 7 }
  let mut progress := #[← picture programs training.gaussians held[0]!.camera]
  let start ← IO.monoMsNow
  -- ANCHOR: put
  let stacked ← backend.put (Stacked.ofParts ⟨shots.map (·.shot frame), rfl⟩)
  -- ANCHOR_END: put
  for _ in [0:(steps + checkpoint - 1) / checkpoint] do
    training ← training.advance programs stacked
    let gaussians ← PyTree.read training.gaussians
    IO.println (s!"step {training.step}: loss {training.loss}, " ++
      s!"{(aliveRows gaussians).size} Gaussians ({(← IO.monoMsNow) - start} ms)")
    writePly (out / s!"step-{training.step}.ply") gaussians
    progress := progress.push (← picture programs training.gaussians held[0]!.camera)
  writeStrip (out / "first.png") (progress.extract 0 1)
  writeStrip (out / "progress.png") (progress.push held[0]!.picture)
  let (psnr, similarity) ← evaluate programs training.gaussians held
  IO.println s!"held-out views: PSNR {psnr} dB, SSIM {similarity}"
  let few := spread held 4
  writeStrip (out / "held-out.png") (← few.mapM (picture programs training.gaussians ·.camera))
  writeStrip (out / "held-out-truth.png") (few.map (·.picture))
-- ANCHOR_END: main

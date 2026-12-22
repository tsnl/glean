import Glean.Lower.Backend
import Splat.Density
import Splat.Png
import Splat.Tiles

open Glean Glean.Std Glean.Lower

namespace Splat

--
-- The scene, and how it is drawn
--

-- ANCHOR: setup
def lens : Lens := { width := 128, height := 128, focal := 180 }

def tiles : Tiles := { size := 8, capacity := 256 }

/-- How many Gaussians the device has rows for, and how many of them training starts with. -/
def capacity : Nat := 4096
def initial : Nat := 1024

def density : Density := {}
-- ANCHOR_END: setup

-- ANCHOR: shots
def Shot.take (pose : Pose) : Shot lens Data :=
  let pixels := Splat.photograph lens pose
  { camera := pose.camera, photograph := Vector.ofFn fun i => pixels[i.val]!.toFloat32 }
-- ANCHOR_END: shots

private def uniform (low high : Float) : StateM StdGen Float32 :=
  modifyGet fun random =>
    let (n, random) := randNat random 0 (2 ^ 24)
    ((low + (high - low) * n.toFloat / (2 ^ 24 : Float)).toFloat32, random)

-- ANCHOR: random
/-- Small Gaussians of random colors at random places in a box around the scene. -/
def randomGaussians : StateM StdGen (Gaussians capacity Data) := do
  pure {
    means := ← Vector.ofFnM fun _ => uniform (-1.2) 1.2
    logScales := Vector.replicate _ (Float.log 0.08).toFloat32
    rotations := Vector.ofFn fun i => if i.val % 4 == 0 then 1 else 0
    opacities := Vector.ofFn fun i => if i.val < initial then -1.5 else unused.toFloat32
    colors := ← Vector.ofFnM fun _ => uniform (-1) 1 }
-- ANCHOR_END: random

--
-- Programs
--

-- ANCHOR: view
structure Scene (F : DType → Shape → Type) where
  gaussians : Gaussians capacity F
  camera : Camera F
deriving PyTree

structure Image (F : DType → Shape → Type) where
  pixels : F .f32 #[lens.height, lens.width, 3]
deriving PyTree

def view (scene : Scene Tensor) : Image Tensor :=
  { pixels := renderTiles lens tiles (project lens scene.camera scene.gaussians) }
-- ANCHOR_END: view

-- ANCHOR: score
structure Compared (F : DType → Shape → Type) where
  image : F .f32 #[lens.height, lens.width, 3]
  photograph : F .f32 #[lens.height, lens.width, 3]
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
private def number (scalar : Data .f32 #[]) : Float :=
  scalar.toArray[0]!.toFloat

/-- The programs that the device runs, each staged and compiled once. -/
structure Programs where
  step : TrainingInputs lens capacity Data → IO (TrainingOutputs capacity Data)
  view : Scene Data → IO (Image Data)
  score : Compared Data → IO (Scores Data)

-- ANCHOR: compile
def Programs.compile (backend : Backend) : IO Programs := do
  pure {
    step := ← backend.compile (trainingStep (renderTiles lens tiles))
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
  state : AdamState (Gaussians capacity) Data := optimizer.init
  /-- The loss at the last step. -/
  loss : Float := 0
  /-- The sum of the pulls on each Gaussian since density control last ran. -/
  pulls : Array Float := Array.replicate capacity 0
  random : StdGen
-- ANCHOR_END: training

-- ANCHOR: control
/-- Density control runs every so often, once training has settled and until its last third. -/
def Training.controlsDensity (training : Training) (steps : Nat) : Bool :=
  training.step % density.every == 0 && 300 < training.step && training.step < steps * 2 / 3

def Training.controlDensity (training : Training) : Training :=
  let pulls := training.pulls.map (· / density.every.toFloat)
  let ((gaussians, state), random) :=
    (density.apply training.gaussians training.state pulls).run training.random
  { training with gaussians, state, random, pulls := Array.replicate capacity 0 }
-- ANCHOR_END: control

-- ANCHOR: advance
/-- One more step of `steps`, on `shot`, and then density control if it is due. -/
def Training.advance
    (training : Training)
    (programs : Programs)
    (shot : Shot lens Data)
    (steps : Nat)
  : IO Training := do
  let after ← programs.step { gaussians := training.gaussians, state := training.state, shot }
  let stepped := { training with
    step := training.step + 1
    gaussians := after.gaussians
    state := after.state
    loss := number after.loss
    pulls := training.pulls.zipWith (fun sum (pull : Float32) => sum + pull.toFloat)
      after.pull.toArray }
  pure (if stepped.controlsDensity steps then stepped.controlDensity else stepped)
-- ANCHOR_END: advance

--
-- Evaluation
--

-- ANCHOR: evaluate
/--
How well `gaussians` show each of `shots`: the mean over them of the peak signal-to-noise ratio,
in decibels, and of the structural similarity.
-/
def evaluate
    {count : Nat}
    (programs : Programs)
    (gaussians : Gaussians capacity Data)
    (shots : Vector (Shot lens Data) count)
  : IO (Float × Float) := do
  let scores ← shots.toArray.mapM fun shot => do
    let image ← programs.view { gaussians, camera := shot.camera }
    let scores ← programs.score { image := image.pixels, photograph := shot.photograph }
    pure (-10 * Float.log10 (number scores.squaredError), number scores.similarity)
  let mean (values : Array Float) := values.foldl (· + ·) 0 / count.toFloat
  pure (mean (scores.map (·.1)), mean (scores.map (·.2)))
-- ANCHOR_END: evaluate

--
-- Pictures
--

private def floats {shape : Shape} (values : Data .f32 shape) : Array Float :=
  values.toArray.map (·.toFloat)

/-- Write `images`, each as large as the lens, side by side. -/
def writeStrip (path : System.FilePath) (images : Array (Array Float)) : IO Unit :=
  let row (y : Nat) := images.flatMap fun image =>
    image.extract (y * lens.width * 3) ((y + 1) * lens.width * 3)
  writePng path (lens.width * images.size) lens.height ((Array.range lens.height).flatMap row)

/-- What the camera of `shot` sees of `gaussians`. -/
def picture (programs : Programs) (gaussians : Gaussians capacity Data) (shot : Shot lens Data)
  : IO (Array Float) := do
  pure (floats (← programs.view { gaussians, camera := shot.camera }).pixels)

end Splat

open Splat in
-- ANCHOR: main
def main (args : List String) : IO Unit := do
  let steps := (args.findSome? String.toNat?).getD 3000
  let out : System.FilePath := (args.find? (·.toNat?.isNone)).getD "out"
  IO.FS.createDirAll out
  let backend := Backend.webgpu (← WebGPU.Device.create)
  IO.println s!"running on {← backend.name}"
  let shots := (Pose.spiral 32 4.5 0).map Shot.take
  let held := (Pose.spiral 8 4.5 1.1).map Shot.take
  writeStrip (out / "photographs.png") ((shots.toArray.extract 0 6).map (floats ·.photograph))
  let start ← IO.monoMsNow
  let programs ← Programs.compile backend
  IO.println s!"staged and compiled in {(← IO.monoMsNow) - start} ms"
  let (gaussians, random) := randomGaussians.run (mkStdGen 7)
  let mut training : Training := { gaussians, random }
  let mut progress := #[]
  let start ← IO.monoMsNow
  for step in [0:steps] do
    if [0, 100, 300, 1000].contains step then
      progress := progress.push (← picture programs training.gaussians held[0])
    training ← training.advance programs shots[step % 32] steps
    if training.step % 100 == 0 then
      IO.println (s!"step {training.step}: loss {training.loss}, " ++
        s!"{aliveCount training.gaussians} Gaussians ({(← IO.monoMsNow) - start} ms)")
  progress := progress.push (← picture programs training.gaussians held[0])
  writeStrip (out / "first.png") (progress.extract 0 1)
  writeStrip (out / "progress.png") (progress.push (floats held[0].photograph))
  let (psnr, similarity) ← evaluate programs training.gaussians held
  IO.println s!"held-out views: PSNR {psnr} dB, SSIM {similarity}"
  let images ← (held.toArray.extract 0 6).mapM (picture programs training.gaussians)
  writeStrip (out / "held-out.png") images
  writeStrip (out / "held-out-truth.png") ((held.toArray.extract 0 6).map (floats ·.photograph))
-- ANCHOR_END: main

import Glean.Next.Compile
import Splat.Colmap
import Splat.Density
import Splat.Ply
import Splat.Tiles

open Glean Glean.Next Glean.Next.Numbers

namespace Splat

--
-- The scene, and how it is drawn
--

-- ANCHOR: setup
/-- Where the capture is, and how large its photographs are made. -/
def captured : System.FilePath := "data/tandt/truck"
def imageSize : ImageSize := { width := 256, height := 144 }

def tiles : Tiles := { size := 8, most := 512, room := 2 ^ 18 }

/-- How many Gaussians the device has rows for, and how many of them training starts with. -/
def capacity : Nat := 24576
def initial : Nat := 8192

def density : Density := {}

/-- How many steps there are from one time that `main` looks at the Gaussians to the next. -/
def checkpoint : Nat := 1000
-- ANCHOR_END: setup

-- ANCHOR: initial
/-- What a sigmoid makes `p` from. -/
private def logit (p : Float) : Float :=
  Float.log (p / (1 - p))

/-- How far a Gaussian reaches at first, for each 1 that it is from the nearest camera. -/
def initialReach : Float := 0.015

/--
A faint round Gaussian at each of `initial` of the points that COLMAP found, of the point's
color, and as small as a pixel or two in the photograph taken nearest to it. No other row has one.
-/
def Capture.gaussians (capture : Capture imageSize) : Vector (Value.ty Gaussian).Host capacity :=
  .ofFn fun row =>
    let { position, color } := capture.points[row % initial * capture.points.size / initial]!
    let distances := capture.eyes.map fun eye => ((eye - position).dot (eye - position)).sqrt
    let reach := Float.log (initialReach * (distances.toList.min?).getD 0)
    -- No number has a sigmoid of 0 or of 1, so the colors are kept a little inside them.
    let color := color.map fun channel => logit (0.01 + 0.98 * channel)
    let unturned : Float × Float × Float × Float := (1, 0, 0, 0)
    ((position.x, position.y, position.z), (reach, reach, reach), unturned,
      if row < initial then logit 0.1 else unused, (color.x, color.y, color.z))
-- ANCHOR_END: initial

--
-- Programs
--

-- ANCHOR: view
/-- What the camera of a shot sees of the model. -/
def view (inputs : Model capacity × Shot imageSize) : Image imageSize :=
  let (model, shot) := inputs
  renderTiles imageSize tiles (model.rows.map (project imageSize shot.camera ·.gaussian))
-- ANCHOR_END: view

-- ANCHOR: score
/-- The mean squared difference of an image from the photograph of a shot, and their similarity. -/
def score (inputs : Image imageSize × Shot imageSize) : f32 × f32 :=
  let (image, { photograph, .. }) := inputs
  let squares := meanOf fun y x =>
    let difference := image[y, x] - photograph[y, x]
    difference * difference
  (squares, ssim image photograph)
-- ANCHOR_END: score

/-- The programs that the device runs, each staged and compiled once. -/
structure Programs where
  untrained : Buffers (Arr capacity Gaussian) → IO (Buffers (Model capacity))
  step : Buffers (Model capacity × Shot imageSize) → IO (Buffers (f32 × Model capacity))
  densify : Buffers (Model capacity) → IO (Buffers (Model capacity))
  view : Buffers (Model capacity × Shot imageSize) → IO (Buffers (Image imageSize))
  score : Buffers (Image imageSize × Shot imageSize) → IO (Buffers (f32 × f32))

-- ANCHOR: compile
def Programs.compile (device : Runtime.Device) : IO Programs := do
  pure {
    untrained := ← device.compileNext Model.untrained
    step := ← device.compileNext (trainingStep (renderTiles imageSize tiles))
    densify := ← device.compileNext density.apply
    view := ← device.compileNext Splat.view
    score := ← device.compileNext Splat.score }
-- ANCHOR_END: compile

--
-- Training
--

-- ANCHOR: advance
/--
One more step for `model`, on one of `shots` at random, and density control if it is due: the loss
before the step, and the model.
-/
def Programs.advance (programs : Programs) (shots : Array (Buffers (Shot imageSize)))
    (model : Buffers (Model capacity)) (step : Nat)
  : IO (Buffers f32 × Buffers (Model capacity)) := do
  let some shot := shots[← IO.rand 0 (shots.size - 1)]?
    | throw (.userError "there are no photographs to train on")
  let after ← programs.step (model.pair shot)
  pure (after.fst, ← if density.due step then programs.densify after.snd else pure after.snd)
-- ANCHOR_END: advance

--
-- Evaluation
--

-- ANCHOR: evaluate
/--
How well `model` shows the photographs that are `held` out: the mean over them of the peak
signal-to-noise ratio, in decibels, and of the structural similarity.
-/
def evaluate (programs : Programs) (model : Buffers (Model capacity))
    (held : Array (Buffers (Shot imageSize)))
  : IO (Float × Float) := do
  let scores ← held.mapM fun shot => do
    let image ← programs.view (model.pair shot)
    let (squares, similarity) : Float × Float ← (← programs.score (image.pair shot)).get
    pure (-10 * Float.log10 squares, similarity)
  let mean (values : Array Float) := values.foldl (· + ·) 0 / values.size.toFloat
  pure (mean (scores.map (·.1)), mean (scores.map (·.2)))
-- ANCHOR_END: evaluate

--
-- Pictures
--

/-- An image on the host. -/
abbrev Picture : Type :=
  Vector (Vector (Float × Float × Float) imageSize.width) imageSize.height

/-- Write `images` side by side. -/
def writeStrip (path : System.FilePath) (images : Array Picture) : IO Unit := do
  let byte (channel : Float) : UInt8 := (channel * 255 + 0.5).toUInt8
  let row (y : Nat) := images.flatMap fun image =>
    image[y]!.toArray.flatMap fun (red, green, blue) => #[byte red, byte green, byte blue]
  let strip : Raster.Image :=
    { width := imageSize.width * images.size, height := imageSize.height, format := .rgb
      data := ⟨(Array.range imageSize.height).flatMap row⟩ }
  strip.save path.toString

def photograph (shot : Buffers (Shot imageSize)) : IO Picture := do
  let (_, photograph) ← shot.get
  pure photograph

/-- `count` of `items`, evenly spread through them. -/
def spread {α : Type} (items : Array α) (count : Nat) : Array α :=
  (Array.range count).filterMap fun i => items[i * items.size / count]?

end Splat

open Splat in
-- ANCHOR: main
def main (args : List String) : IO Unit := do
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
  writeStrip (out / "photographs.png") (← (spread shots 4).mapM photograph)
  let start ← IO.monoMsNow
  let programs ← Programs.compile device
  IO.println s!"staged and compiled in {(← IO.monoMsNow) - start} ms"
  IO.setRandSeed 7
  let start ← IO.monoMsNow
  -- ANCHOR: start
  let mut model ← programs.untrained (← device.put capture.gaussians)
  -- ANCHOR_END: start
  let picture (model : Buffers (Model capacity)) (shot : Buffers (Shot imageSize))
    : IO Picture := do
    (← programs.view (model.pair shot)).get
  let mut progress := #[← picture model first]
  -- ANCHOR: loop
  for step in [1:steps + 1] do
    let (loss, after) ← programs.advance shots model step
    model := after
    if step % checkpoint == 0 || step == steps then
      let loss : Float ← loss.get
      let alive := Model.alive (← model.get)
      IO.println (s!"step {step}: loss {loss}, {alive.size} Gaussians " ++
        s!"({(← IO.monoMsNow) - start} ms)")
      writePly (out / s!"step-{step}.ply") alive
      progress := progress.push (← picture model first)
  -- ANCHOR_END: loop
  writeStrip (out / "first.png") (progress.extract 0 1)
  writeStrip (out / "progress.png") (progress.push (← photograph first))
  let (psnr, similarity) ← evaluate programs model held
  IO.println s!"held-out views: PSNR {psnr} dB, SSIM {similarity}"
  let few := spread held 4
  writeStrip (out / "held-out.png") (← few.mapM (picture model))
  writeStrip (out / "held-out-truth.png") (← few.mapM photograph)
-- ANCHOR_END: main

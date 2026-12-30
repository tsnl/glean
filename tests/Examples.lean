import Glean.Next.Std.Image
import Next
import Splat.Colmap
import Splat.Density
import Splat.Ply
import Splat.Tiles

open Glean Glean.Next Glean.Next.Numbers

namespace NextTests

/-! Tests of `Glean.Next.Std`, and of the splat example, which is written with it. -/

private def expect (what : String) (holds : Bool) : IO Unit :=
  unless holds do throw (.userError s!"not so: {what}")

private def isNear (tolerance : Float) (found wanted : List Float) : Bool :=
  found.length == wanted.length && (found.zipWith (· - ·) wanted).all (·.abs ≤ tolerance)

private def expectNear (what : String) (tolerance : Float) (found wanted : List Float) : IO Unit :=
  unless isNear tolerance found wanted do
    throw (.userError s!"{what}: {found}, not {wanted}")

/-- What `device` makes of `f`. -/
private def onDevice {α β : Type} [Next.Value α] [Next.Value β] (device : Runtime.Device)
    (f : α → β) (x : (Value.ty α).Host)
  : IO (Value.ty β).Host := do
  (← (← device.compileNext f) (← device.put x)).get

--
-- The library
--

private def checkLibrary (device : Runtime.Device) : IO Unit := do
  for (n, bits) in [(1, 8), (40, 5), (3000, 31)] do
    let keys : Vector Int32 n := random n (someInts n (2 ^ bits))
    let places := ((List.range n).mergeSort fun i j => keys[i]! ≤ keys[j]!).toArray.map Nat.toInt32
    let sorted : Vector Int32 n ← onDevice device (argsort (n := n) bits) keys
    expect s!"argsort puts {n} keys of {bits} bits in order" (sorted.toArray == places)
  -- Which numbers divide which, with room for all of them and with too little.
  let divides (room : Nat) (_ : i32) : Rows 20 room i32 :=
    Rows.of (m := 50) room fun i k => lt (k % (i + 1)) 1
  for room in [400, 100] do
    let made : Vector Int32 20 × Vector Int32 20 × Vector Int32 room ←
      onDevice device (divides room) (0 : Int32)
    let (first, count, all) := made
    let wanted := (List.range 20).flatMap fun i => (List.range 50).filter (· % (i + 1) == 0)
    let found := (List.range 20).flatMap fun i =>
      (List.range count[i]!.toInt.toNat).map fun k => all[first[i]!.toInt.toNat + k]!.toInt.toNat
    expect s!"the rows are those that hold, as far as there is room for {room}"
      (found == wanted.take room)
  -- Adam's first step moves each number by its rate, against its slope.
  let adam (x : f32[3] × f32[3]) : f32[3] :=
    let zero : f32[3] := for _i => 0
    (Adam.step { mean := zero, square := zero } (for i => 0.1 * cast .f32 (i + 1)) 0 x.1 x.2).1
  let given : Vector Float 3 × Vector Float 3 := (#v[1, 2, 3], #v[5, -0.01, 700])
  let moved : Vector Float 3 ← onDevice device adam given
  expectNear "a step of Adam" 1e-4 moved.toList [0.9, 2.2, 2.7]

/--
The mean structural similarity of two images of one channel, by its definition: around each pixel,
a loop over the 11 by 11 pixels there, of which those past an edge count as 0.
-/
private def similarityOnHost (size : Nat) (a b : Nat → Nat → Float) : Float :=
  let offsets := (List.range 11).map fun i => (i : Int) - 5
  let bell (offset : Int) := Float.exp (-(Float.ofInt (offset * offset)) / 4.5)
  let total := (offsets.map bell).foldl (· + ·) 0
  let pixel (image : Nat → Nat → Float) (y x : Int) : Float :=
    if 0 ≤ y && y < size && 0 ≤ x && x < size then image y.toNat x.toNat else 0
  let blurred (value : Int → Int → Float) (y x : Int) : Float :=
    (offsets.flatMap fun dy => offsets.map fun dx =>
      bell dy * bell dx / (total * total) * value (y + dy) (x + dx)).foldl (· + ·) 0
  let around (y x : Int) : Float :=
    let (meanA, meanB) := (blurred (pixel a) y x, blurred (pixel b) y x)
    let product (a b : Nat → Nat → Float) := blurred (fun y x => pixel a y x * pixel b y x) y x
    let (varianceA, varianceB) := (product a a - meanA * meanA, product b b - meanB * meanB)
    (2 * meanA * meanB + 0.0001) / (meanA * meanA + meanB * meanB + 0.0001) *
      ((2 * (product a b - meanA * meanB) + 0.0009) / (varianceA + varianceB + 0.0009))
  let pixels := (List.range size).flatMap fun y => (List.range size).map fun x => around y x
  pixels.foldl (· + ·) 0 / pixels.length.toFloat

private def square : Splat.ImageSize := { width := 12, height := 12 }

/-- An image that is grey, `value` at each place. -/
private def grey (value : Nat → Nat → Float) : (Value.ty (Splat.Image square)).Host :=
  Vector.ofFn fun y => Vector.ofFn fun x => (value y x, value y x, value y x)

private def checkLoss (device : Runtime.Device) : IO Unit := do
  let speckled (seed y x : Nat) : Float := (((y * 12 + x) * 7919 + seed) % 101).toFloat / 100
  let (a, b) := (speckled 0, speckled 50)
  let differences := (List.range 144).map fun i => (a (i / 12) (i % 12) - b (i / 12) (i % 12)).abs
  let loss : Float ← onDevice device
    (fun x : Splat.Image square × Splat.Image square => Splat.imageLoss x.1 x.2) (grey a, grey b)
  expectNear "the loss of two images" 1e-5 [loss]
    [0.8 * (differences.foldl (· + ·) 0 / 144) + 0.2 * (1 - similarityOnHost 12 a b)]

--
-- Splats
--

private def splatSize : Splat.ImageSize := { width := 32, height := 32 }

-- What a `Gaussian`, a `Camera` and a `Model` are on the host.
private abbrev Three : Type := Float × Float × Float
private abbrev GaussianHost : Type := Three × Three × (Float × Three) × Float × Three
private abbrev CameraHost : Type := (Three × Three × Three) × Three × Float × Float × Float × Float
private abbrev ModelHost (n : Nat) : Type :=
  Vector (GaussianHost × (GaussianHost × GaussianHost) × Float) n × Int32 × Int32

/-- A camera turned about the world's y axis, which sees the origin 4 ahead and off its centre. -/
private def splatCamera : CameraHost :=
  let rows : Three × Three × Three := ((0.8, 0, -0.6), (0, 1, 0), (0.6, 0, 0.8))
  let translation : Three := (0.3, 0.2, 4)
  let rest : Float × Float × Float × Float := (48, 50, 16, 15)
  (rows, translation, rest)

private def gaussianOf (mean logScale : Three) (rotation : Float × Three) (opacity : Float)
    (color : Three)
  : GaussianHost :=
  (mean, logScale, rotation, opacity, color)

/-- Six Gaussians near the origin, each a few pixels wide to a camera 4 away. -/
private def splatGaussians (seed : Nat) : Vector GaussianHost 6 :=
  random seed ((Vector.replicate 6 ()).mapM fun _ => do
    let between (low high : Float) : RandomM Float :=
      return low + (high - low) * (← below (2 ^ 30)).toFloat / (2 ^ 30 : Nat).toFloat
    let three (low high : Float) : RandomM Three :=
      return (← between low high, ← between low high, ← between low high)
    return gaussianOf (← three (-0.6) 0.6) (← three (-1.9) (-0.9))
      (← between (-1) 1, ← three (-1) 1) (← between (-1) 1.5) (← three (-1.5) 1.5))

private def noise (size : Splat.ImageSize) (seed : Nat) : (Value.ty (Splat.Image size)).Host :=
  random seed (someFloats _)

/-- Tiles that each have room for every splat, though few splats reach every tile. -/
private def splatTiles : Splat.Tiles := { size := 8, most := 6, room := 96 }

private def tiled : Splat.Renderer splatSize 6 := Splat.renderTiles splatSize splatTiles

private def checkProjection (device : Runtime.Device) : IO Unit := do
  -- Two small round Gaussians that the camera sees 3 to its right and 0.2 down: one a tenth ahead,
  -- and one a tenth behind.
  let small (mean : Three) : GaussianHost :=
    let reach := Float.log 0.01
    gaussianOf mean (reach, reach, reach) (1, 0, 0, 0) 0 (0, 0, 0)
  let see (x : Arr 2 Splat.Gaussian × Splat.Camera) : Arr 2 (Vec3 f32 × Vec3 f32) :=
    x.1.map fun gaussian =>
      let splat := Splat.project splatSize x.2 gaussian
      (⟨splat.x, splat.y, splat.reachX⟩, ⟨splat.depth, splat.opacity, 0⟩)
  let gaussians : Vector GaussianHost 2 := #v[small (-0.18, 0, -4.74), small (-0.3, 0, -4.9)]
  let seen : Vector (Three × Three) 2 ← onDevice device see (gaussians, splatCamera)
  let ((x, y, reach), depth, opacity, _) := seen[0]
  let (_, behind, unseen, _) := seen[1]
  expectNear "the depths of the splats" 1e-5 [depth, behind] [0.1, -0.1]
  expectNear "their opacities, which are 0 behind the camera" 1e-6 [opacity, unseen] [0.5, 0]
  -- The perspective's Jacobian is held: left alone, it would stretch that splat over 432 pixels.
  expectNear "where the one ahead is, and how far it reaches" 0.01 [x, y, reach] [1456, 115, 15.78]
  -- One pixel that a red splat covers, and a blue one nearer the camera, each half opaque: half of
  -- blue, then half of the red behind it, then a quarter of the white background.
  let covered (_ : f32) : Splat.Image { width := 1, height := 1 } :=
    let splat (depth : f32) (color : Vec3 f32) : Splat.Footprint :=
      { x := 0.5, y := 0.5, a := 1, b := 0, c := 1, opacity := 0.5, color, depth
        reachX := 0, reachY := 0 }
    let both : Arr 2 Splat.Footprint := for i =>
      choose (lt (i : i32) 1) (splat 2 ⟨1, 0, 0⟩) (splat 1 ⟨0, 0, 1⟩)
    Splat.render _ both
  let pixel : Vector (Vector Three 1) 1 ← onDevice device covered (0 : Float)
  let (red, green, blue) := pixel[0][0]
  expectNear "red behind blue" 1e-6 [red, green, blue] [0.5, 0.25, 0.75]

private def numbersOf (α : Type) [Next.Value α] (x : (Value.ty α).Host) : List Float :=
  ((Value.ty α).floats x).toList

private def length (xs : List Float) : Float :=
  (xs.foldl (fun sum x => sum + x * x) 0).sqrt

/--
The tiled renderer draws what the dense one does, but for the little that a splat adds past its box,
and so do the slopes of the loss through either. Training brings the loss down.
-/
private def checkRendering (device : Runtime.Device) : IO Unit := do
  let gaussians := splatGaussians 1
  let shot : (Value.ty (Splat.Shot splatSize)).Host := (splatCamera, noise splatSize 5)
  let draw (render : Splat.Renderer splatSize 6) (x : Arr 6 Splat.Gaussian × Splat.Shot splatSize)
    : Splat.Image splatSize :=
    render (x.1.map (Splat.project splatSize x.2.camera))
  let inputs : (Value.ty (Arr 6 Splat.Gaussian × Splat.Shot splatSize)).Host := (gaussians, shot)
  let dense := numbersOf _ (← onDevice device (draw (Splat.render splatSize)) inputs)
  let inTiles := numbersOf _ (← onDevice device (draw tiled) inputs)
  let difference := (dense.zipWith (fun x y => (x - y).abs) inTiles).foldl max 0
  expect s!"the tiled image is near the dense one, and not {difference} from it"
    (difference < 0.002)
  let slopes (render : Splat.Renderer splatSize 6)
      (x : Arr 6 Splat.Gaussian × Splat.Shot splatSize) : Arr 6 Splat.Gaussian :=
    grad (Splat.shotLoss render x.2) x.1
  let throughDense := numbersOf _ (← onDevice device (slopes (Splat.render splatSize)) inputs)
  let throughTiles := numbersOf _ (← onDevice device (slopes tiled) inputs)
  expect "the gradient through tiles is near that through none"
    (length (throughDense.zipWith (· - ·) throughTiles) < 0.01 * length throughDense)
  -- Against noise, so that no pixel is near the kink of the loss, where it has no slope.
  let tiny : Splat.ImageSize := { width := 8, height := 6 }
  checkSlopes "the loss of a shot"
    (fun x : Arr 6 Splat.Gaussian × Splat.Shot tiny =>
      let camera := { x.2.camera with centreX := 4, centreY := 3 }
      Splat.shotLoss (Splat.render tiny) { x.2 with camera } x.1)
    (gaussians, splatCamera, noise tiny 5)

private def checkTraining (device : Runtime.Device) : IO Unit := do
  let gaussians := splatGaussians 1
  let step ← device.compileNext (Splat.trainingStep tiled)
  let untrained : ModelHost 6 ← onDevice device Splat.Model.untrained gaussians
  let shot : (Value.ty (Splat.Shot splatSize)).Host := (splatCamera, noise splatSize 5)
  let slopes : Vector GaussianHost 6 ← onDevice device
    (fun x : Arr 6 Splat.Gaussian × Splat.Shot splatSize => grad (Splat.shotLoss tiled x.2) x.1)
    (gaussians, shot)
  let after (taken : Int32) : IO (ModelHost 6) := do
    let (rows, _, _) := untrained
    let rows := rows.map fun (gaussian, adam, _) => (gaussian, adam, (1 : Float))
    let start : ModelHost 6 := (rows, taken, (2 : Int32))
    let inputs ← device.put (α := Splat.Model 6 × Splat.Shot splatSize) (start, shot)
    let (_, model) ← (← step inputs).get
    pure model
  -- A step adds to each Gaussian's pull so far the length of the slopes by its centre, times how
  -- far ahead the camera sees it.
  let (rows, taken, pulls) ← after 0
  expect "a step counts itself" (taken == (1 : Int32) && pulls == (3 : Int32))
  let pull := (gaussians.zip slopes).toList.map fun (((x, _, z), _), ((a, b, c), _)) =>
    1 + length [a, b, c] * (0.6 * x + 0.8 * z + 4)
  expectNear "the pulls after a step" 1e-5 (rows.toList.map (·.2.2)) pull
  -- Adam's first step moves a number by its rate, which for the centres is 0.001.
  let across (rows : Vector (GaussianHost × (GaussianHost × GaussianHost) × Float) 6)
    : List Float :=
    (rows.zip gaussians).toList.map fun ((((x, _), _), _), ((x', _), _)) => (x - x').abs
  expectNear "how far the centres move" 1e-6 (across rows) (.replicate 6 0.001)
  -- A photograph of other Gaussians, so that there are some for training to find.
  let truth ← device.compileNext fun x : Arr 6 Splat.Gaussian × Splat.Camera =>
    ({ camera := x.2, photograph := tiled (x.1.map (Splat.project splatSize x.2)) }
      : Splat.Shot splatSize)
  let shot ← truth (← device.put (splatGaussians 3, splatCamera))
  let mut model ← device.put untrained
  let mut losses : List Float := []
  for _ in [0:200] do
    let made ← step (model.pair shot)
    model := made.snd
    let loss : Float ← made.fst.get
    losses := losses ++ [loss]
  let (first, last) := (losses.head!, losses.getLast!)
  expect s!"training brings the loss down, from {first} to {last}" (last < 0.4 * first)
  IO.println s!"Splat: a loss of {first} at the first step is {last} at the 200th"

/--
Rows for density control to work on: a small Gaussian, a large one and two more small ones, a row
that holds none, and a faint one.
-/
private def crowd : Vector GaussianHost 6 :=
  .ofFn fun row =>
    let small := Float.log 0.005
    let scales : Three :=
      if row.val == 1 then (Float.log 0.2, Float.log 0.1, Float.log 0.05) else (small, small, small)
    let at_ := row.val.toFloat
    gaussianOf (3 * at_, 3 * at_ + 1, 3 * at_ + 2) scales
      (1, 0, 0, if row.val == 1 then 1 else 0) (#v[2, 2, 2, 2, -20, -6][row])
      (at_, at_ + 1, at_ + 2)

private def checkDensity (device : Runtime.Device) : IO Unit := do
  let control ← device.compileNext (Splat.Density.apply (n := 6) {})
  let ones : (Value.ty (Adam Splat.Gaussian)).Host :=
    Id.run ((Value.ty (Adam Splat.Gaussian)).mapFloats (fun _ => pure 1) (Value.ty _).zero)
  -- Each Gaussian had these pulls on average over 4 steps, and the optimizer has a state of ones.
  let crowdAfter (pulls : Vector Float 6) : IO (ModelHost 6) := do
    let rows := crowd.zipWith (fun gaussian pull => (gaussian, ones, 4 * pull)) pulls
    let model : ModelHost 6 := (rows, (0 : Int32), (4 : Int32))
    (← control (← device.put model)).get
  let gaussian (x : GaussianHost) : List Float := numbersOf Splat.Gaussian x
  let before (row : Nat) : List Float := gaussian crowd[row]!
  let isRow (found : List Float) (row : Nat) : Bool := isNear 1e-5 found (before row)
  -- Three Gaussians that the loss pulls, and two rows to put more in, one of them the faint one's:
  -- the first small one is cloned and the large one is split, and the last stays as it is.
  let (rows, _, pulls) ← crowdAfter #v[0.0006, 1, 0.0004, 1, 0, 0]
  let after (row : Nat) : List Float := gaussian rows[row]!.1
  expect "a small Gaussian is cloned" (isRow (after 0) 0 && isRow (after 4) 0)
  expect "the others stay" (isRow (after 2) 2 && isRow (after 3) 3)
  -- The halves are on either side of the whole, which is at 3, 4, 5. It reaches 0.2, 0.1 and 0.05,
  -- and a quarter turn takes the first of those to the second axis and the second to minus the
  -- first.
  for (row, side) in [(1, 1), (5, -1)] do
    expectNear s!"where the half in row {row} is" 1e-5 ((after row).take 3)
      [3 - side * 0.1, 4 + side * 0.2, 5 + side * 0.05]
    expectNear s!"how large the half in row {row} is" 1e-5 (((after row).drop 3).take 3)
      (((before 1).drop 3).take 3 |>.map (· - Float.log 1.6))
    expectNear s!"what else the half in row {row} is" 1e-5 ((after row).drop 6) ((before 1).drop 6)
  let isFresh := rows.toList.map fun (_, adam, _) =>
    (numbersOf (Adam Splat.Gaussian) adam).all (· == 0)
  expect "the optimizer starts afresh on the clone and on both halves"
    (isFresh == [false, true, false, false, true, true])
  expect "the pulls are counted from 0 again" (rows.all (·.2.2 == 0) && pulls == (0 : Int32))
  let thinned ← crowdAfter #v[1, 0, 0, 0, 0, 1]
  expect "one clone takes the row that held nothing" (isRow (gaussian thinned.1[4]!.1) 0)
  expect "a faint Gaussian is dropped, hard as the loss pulls it"
    ((Splat.Model.alive thinned).size == 5 && thinned.1[5]!.1.2.2.2.1 == Splat.unused)

#guard (List.range 3000).filter (Splat.Density.due { every := 5, first := 20, last := 35 }) ==
  [25, 30]

--
-- Reading a capture
--

/-- `number` in `width` bytes, its lowest first. -/
private def lowestFirst (width : Nat) (number : Nat) : ByteArray :=
  ⟨(Array.range width).map fun i => (number >>> (8 * i)).toUInt8⟩

private def joined (parts : List ByteArray) : ByteArray :=
  parts.foldl (· ++ ·) .empty

private def reals (values : List Float) : ByteArray :=
  joined (values.map fun value => lowestFirst 8 value.toBits.toNat)

/--
What COLMAP writes of two photographs, each 8 by 4 to it. `b` is taken from the world's origin, and
`a` from 4 behind it, turned a quarter of the way round the way it looks. Both show the one point.
`a` is a PNG, already half as large as that, and `b` a JPEG of one color, which is not.
-/
private def writeCapture (directory : System.FilePath) : IO Unit := do
  let sparse := directory / "sparse" / "0"
  let natural := lowestFirst
  let half := Float.sqrt 0.5
  IO.FS.createDirAll sparse
  IO.FS.createDirAll (directory / "images")
  IO.FS.writeBinFile (sparse / "cameras.bin") (joined [
    natural 8 1,
    natural 4 1, natural 4 1, natural 8 8, natural 8 4, reals [10, 12, 4, 2]])
  IO.FS.writeBinFile (sparse / "images.bin") (joined [
    natural 8 2,
    natural 4 1, reals [1, 0, 0, 0], reals [0, 0, 0], natural 4 1, "b.jpg".toUTF8, natural 1 0,
    natural 8 1, reals [1, 1], natural 8 1,
    natural 4 2, reals [half, 0, 0, half], reals [0, 0, 4], natural 4 1, "a.png".toUTF8,
    natural 1 0, natural 8 0])
  IO.FS.writeBinFile (sparse / "points3D.bin") (joined [
    natural 8 1,
    natural 8 1, reals [1, 2, -2], ⟨#[255, 0, 51]⟩, reals [0.5],
    natural 8 2, natural 4 1, natural 4 0, natural 4 2, natural 4 0])
  let a : Raster.Image :=
    { width := 4, height := 2, format := .rgb, data := ⟨(Array.range 24).map (·.toUInt8)⟩ }
  a.save (directory / "images" / "a.png").toString
  let b := Raster.Image.create 8 4 .rgb [200, 100, 50]
  b.save (directory / "images" / "b.jpg").toString (.jpeg 100)

/--
`Capture.load` reads that as two cameras 1 either side of 0, `a` first, with the focal lengths and
centre of images of 4 by 2, and moves and scales the point as it does the cameras.
-/
private def checkCapture (device : Runtime.Device)
  : IO Unit := IO.FS.withTempDir fun directory => do
  writeCapture directory
  let size : Splat.ImageSize := { width := 4, height := 2 }
  let capture ← Splat.Capture.load device size directory
  let #[a, b] ← capture.shots.mapM (·.get)
    | throw (.userError s!"capture: {capture.shots.size} photographs, not 2")
  let camera (x : CameraHost) := numbersOf Splat.Camera x
  expectNear "the camera of a" 1e-6 (camera a.1) [0, -1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 5, 6, 2, 1]
  expectNear "the rotation and the translation of b" 1e-6 ((camera b.1).take 12)
    [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, -1]
  let pixels (x : (Value.ty (Splat.Image size)).Host) := numbersOf (Splat.Image size) x
  expectNear "the pixels of a" 1e-6 (pixels a.2) ((List.range 24).map (·.toFloat / 255))
  expectNear "the pixels of b" 0.01 (pixels b.2)
    ((List.range 8).flatMap fun _ => [200 / 255, 100 / 255, 50 / 255])
  let places := (capture.eyes ++ capture.points.map (·.position)).toList.flatMap (·.toList)
  expectNear "where b, a and the point are" 1e-6 places [0, 0, 1, 0, 0, -1, 0.5, 1, 0]
  expectNear "the point's color" 1e-6 (capture.points.toList.flatMap (·.color.toList)) [1, 0, 0.2]

/--
`writePly` writes a Gaussian under the names that viewers look for. A color of 0.5 is a harmonic of
0, and one of 1 is half of 1 over the constant harmonic.
-/
private def checkPly : IO Unit := IO.FS.withTempDir fun directory => do
  let path := directory / "one.ply"
  Splat.writePly path #[gaussianOf (1, 2, 3) (-4, -5, -6) (1, 0, 0, 2) 0.25 (0, 100, -100)]
  let names := ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1",
    "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
  let header := "ply\nformat binary_little_endian 1.0\nelement vertex 1\n" ++
    String.join (names.map (s!"property float {·}\n")) ++ "end_header\n"
  let bytes ← IO.FS.readBinFile path
  expect "ply: the header is the one that viewers look for"
    (bytes.extract 0 header.utf8ByteSize == header.toUTF8)
  let body := bytes.extract header.utf8ByteSize bytes.size
  let float (i : Nat) : Float :=
    (Float32.ofBits ((List.range 4).foldr (init := 0) fun k word =>
      word <<< 8 ||| (body.get! (4 * i + k)).toUInt32)).toFloat
  expectNear "ply: the Gaussian" 1e-5 ((List.range (body.size / 4)).map float)
    [1, 2, 3, 0, 1.7724539, -1.7724539, 0.25, -4, -5, -6, 1, 0, 0, 2]

/-- Check the library and the splat example. -/
def checkExamples (device : Runtime.Device) : IO Unit := do
  checkLibrary device
  checkLoss device
  checkProjection device
  checkRendering device
  checkTraining device
  checkDensity device
  checkCapture device
  checkPly

end NextTests

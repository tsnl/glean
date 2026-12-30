import Glean.Next.Compile
import Glean.Next.Grad
import Glean.Next.Std.Train

open Glean Glean.Next Glean.Next.Numbers

--
-- Model
--

/-- MNIST's 28 × 28 digits, average-pooled 2 × 2. -/
def pixels : Nat := 14 * 14
def hiddenDim : Nat := 64
def classes : Nat := 10

structure Linear (inputs outputs : Nat) where
  weight : f32[inputs, outputs]
  bias : f32[outputs]
deriving Next.Value

def Linear.forward {inputs outputs : Nat} (layer : Linear inputs outputs) (x : f32[inputs])
  : f32[outputs] :=
  for o => sum (for i => x[i] * layer.weight[i, o]) + layer.bias[o]

structure Mlp where
  inner : Linear pixels hiddenDim
  outer : Linear hiddenDim classes
deriving Next.Value

/-- A score for each digit that `image` may show. -/
def Mlp.forward (model : Mlp) (image : f32[pixels]) : f32[classes] :=
  let features := model.inner.forward image
  model.outer.forward (for i => maximum features[i] 0)

structure Batch (count : Nat) where
  images : f32[count, pixels]
  digits : i32[count]
deriving Next.Value

/-- How far the scores are from 1 for the digit that an image shows, and from 0 for the others. -/
def meanSquaredError {count : Nat} (batch : Batch count) (model : Mlp) : f32 :=
  let ofEach : f32[count] := for i =>
    let scores := model.forward batch.images[i]
    let wanted : f32[classes] := oneHot batch.digits[i] 1
    sum (for c => (scores[c] - wanted[c]) * (scores[c] - wanted[c]))
  sum ofEach / .float count.toFloat

/-- A step of training: the loss, and the model and its velocity after it. -/
def step {count : Nat} (inputs : (Mlp × Mlp) × Batch count) : f32 × Mlp × Mlp :=
  let ((model, velocity), batch) := inputs
  let loss := meanSquaredError batch
  (loss model, momentum 0.05 0.9 model (grad loss model) velocity)

/-- How many of the images `model` scores highest for the digit that they show. -/
def countCorrect {count : Nat} (inputs : Mlp × Batch count) : i32 :=
  let (model, batch) := inputs
  let better : Folding (f32 × i32) :=
    { empty := (-1 / 0, 0), both := fun best next => choose (lt best.1 next.1) next best }
  sum (for i =>
    let scores := model.forward batch.images[i]
    let scored : Arr classes (f32 × i32) := for c => (scores[c], (c : i32))
    let best := fold better scored
    let digit := batch.digits[i]
    1 - lt best.2 digit - lt digit best.2)

--
-- Data
--

/-- An MNIST split as its raw IDX files: 16 header bytes before the images, 8 before the labels. -/
structure Split where
  images : ByteArray
  labels : ByteArray

def Split.count (split : Split) : Nat :=
  split.labels.size - 8

def loadSplit (path : String) : IO Split := do
  let images ← IO.FS.readBinFile s!"{path}-images-idx3-ubyte"
  let labels ← IO.FS.readBinFile s!"{path}-labels-idx1-ubyte"
  let split : Split := { images, labels }
  unless images.size == 16 + split.count * 28 * 28 do
    throw (.userError s!"{path}: image and label files disagree; run examples/fetch-mnist.sh")
  pure split

private def Split.pooledPixel (split : Split) (image pixel : Nat) : Float :=
  let row := pixel / 14 * 2
  let col := pixel % 14 * 2
  let byte (r c : Nat) := (split.images.get! (16 + image * 28 * 28 + r * 28 + c)).toNat
  let total := byte row col + byte row (col + 1) + byte (row + 1) col + byte (row + 1) (col + 1)
  total.toFloat / (4 * 255)

/-- The first `count` images of `split`. -/
def Split.batch (split : Split) (device : Runtime.Device) (count : Nat)
  : IO (Buffers (Batch count)) :=
  let images : Vector (Vector Float pixels) count :=
    .ofFn fun image => .ofFn fun pixel => split.pooledPixel image pixel
  let digits : Vector Int32 count :=
    .ofFn fun image => (split.labels.get! (8 + image)).toNat.toInt32
  device.put (images, digits)

--
-- Training and evaluation
--

private def uniform (bound : Float) : StateM StdGen Float :=
  modifyGet fun gen =>
    let (n, gen) := randNat gen 0 (2 ^ 24)
    ((n.toFloat / (2 ^ 24 : Float) * 2 - 1) * bound, gen)

/-- PyTorch's default for a linear layer: weights from `U(-1/√inputs, 1/√inputs)`, but no bias. -/
private def initialLinear (inputs outputs : Nat)
  : StateM StdGen (Vector (Vector Float outputs) inputs × Vector Float outputs) := do
  let weight ← Vector.ofFnM fun _ => Vector.ofFnM fun _ => uniform (1 / inputs.toFloat.sqrt)
  pure (weight, .replicate _ 0)

def initialModel (device : Runtime.Device) : IO (Buffers (Mlp × Mlp)) :=
  let model : StateM StdGen (Value.ty Mlp).Host := do
    pure (← initialLinear pixels hiddenDim, ← initialLinear hiddenDim classes)
  device.put ((model.run (mkStdGen 42)).1, (Value.ty Mlp).zero)

/-- `steps` steps on the first `count` images of `split`, whose loss was read after the last. -/
def train (device : Runtime.Device) (split : Split) (count steps : Nat) : IO (Buffers Mlp) := do
  let step ← device.compileNext (step (count := count))
  let batch ← split.batch device count
  let mut model ← initialModel device
  let mut loss : Buffers f32 ← device.put (0 : Float)
  let start ← IO.monoMsNow
  for _ in [0:steps] do
    let after ← step (model.pair batch)
    loss := after.fst
    model := after.snd
  let last : Float ← loss.get
  IO.println s!"loss {last} after {steps} steps ({(← IO.monoMsNow) - start} ms)"
  pure model.fst

/-- `mnist [steps]` trains on 8192 images, and prints how many of the test images it gets right. -/
def main (args : List String) : IO Unit := do
  let steps := (args.findSome? String.toNat?).getD 500
  let trainSplit ← loadSplit "data/mnist/train"
  let test ← loadSplit "data/mnist/t10k"
  let device ← Runtime.Device.create
  IO.println s!"running on {← device.name}"
  let model ← train device trainSplit 8192 steps
  let count ← device.compileNext (countCorrect (count := test.count))
  let correct : Int32 ← (← count (model.pair (← test.batch device test.count))).get
  IO.println s!"test accuracy: {Int32.toFloat correct / test.count.toFloat}"

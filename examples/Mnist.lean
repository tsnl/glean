import Glean.Std.NN
import Glean.Lower.Compile

open Glean Glean.Std Glean.Lower

variable {Γ : Context}

--
-- Model
--

/-- MNIST's 28 × 28 digits, average-pooled 2 × 2. -/
def pixels : Nat := 14 * 14
def hiddenDim : Nat := 64
def classes : Nat := 10
def batchSize : Nat := 32

structure Mlp (F : DType → Shape → Type) where
  hidden : Linear .f32 pixels hiddenDim F
  output : Linear .f32 hiddenDim classes F
deriving PyTree

def Mlp.forward
    {batch : Nat}
    (model : Mlp (Tensor Γ))
    (images : Tensor Γ Float32 #[batch, pixels])
  : Tensor Γ Float32 #[batch, classes] :=
  model.output.forward (model.hidden.forward images).relu

structure Batch (count : Nat) (F : DType → Shape → Type) where
  images : F .f32 #[count, pixels]
  labels : F .f32 #[count, classes]
deriving PyTree

def meanSquaredError
    {count : Nat}
    (model : Mlp (Tensor Γ))
    (batch : Batch count (Tensor Γ))
  : Scalar Γ Float32 :=
  Scalar.lit (1 / count.toFloat32) * sumSquaredError (model.forward batch.images) batch.labels

structure Inference (F : DType → Shape → Type) where
  model : Mlp F
  images : F .f32 #[batchSize, pixels]
deriving PyTree

structure Logits (F : DType → Shape → Type) where
  logits : F .f32 #[batchSize, classes]
deriving PyTree

def infer
    (inputs : Inference (Tensor Γ))
  : Logits (Tensor Γ) :=
  { logits := inputs.model.forward inputs.images }

--
-- Data
--

/-- An MNIST split as its raw IDX files: 16 header bytes before the images, 8 before the labels. -/
structure Split where
  images : ByteArray
  labels : ByteArray

def Split.count (split : Split) : Nat :=
  split.labels.size - 8

def Split.label (split : Split) (image : Nat) : Nat :=
  (split.labels.get! (8 + image)).toNat

def loadSplit (path : String) : IO Split := do
  let images ← IO.FS.readBinFile s!"{path}-images-idx3-ubyte"
  let labels ← IO.FS.readBinFile s!"{path}-labels-idx1-ubyte"
  let split : Split := { images, labels }
  unless images.size == 16 + split.count * 28 * 28 do
    throw (.userError s!"{path}: image and label files disagree; run examples/fetch-mnist.sh")
  pure split

private def Split.pooledPixel (split : Split) (image pixel : Nat) : Float32 :=
  let row := pixel / 14 * 2
  let col := pixel % 14 * 2
  let byte (r c : Nat) := (split.images.get! (16 + image * 28 * 28 + r * 28 + c)).toNat
  let total := byte row col + byte row (col + 1) + byte (row + 1) col + byte (row + 1) (col + 1)
  total.toFloat32 / (4 * 255)

def Split.imageBatch (split : Split) (count first : Nat) : Value Float32 #[count, pixels] :=
  Vector.ofFn fun flat => split.pooledPixel (first + flat.val / pixels) (flat.val % pixels)

def Split.labelBatch (split : Split) (count first : Nat) : Value Float32 #[count, classes] :=
  Vector.ofFn fun flat =>
    if split.label (first + flat.val / classes) == flat.val % classes then 1 else 0

def Split.batch (split : Split) (device : Runtime.Device) (count first : Nat)
  : IO (Batch count Buffer) := do
  pure {
    images := ← device.upload (split.imageBatch count first)
    labels := ← device.upload (split.labelBatch count first) }

--
-- Training and evaluation
--

private def argmax (score : Nat → Float32) : Nat :=
  (List.range classes).foldl (fun best c => if score c > score best then c else best) 0

def countCorrect
    (split : Split)
    (first : Nat)
    (logits : Value Float32 #[batchSize, classes])
  : Nat :=
  (List.range batchSize).countP fun i =>
    argmax (fun c => logits.toArray[i * classes + c]!) == split.label (first + i)

def accuracy
    (device : Runtime.Device)
    (model : Mlp Buffer)
    (split : Split)
  : IO Float := do
  let run ← device.compile (O := Logits) infer
  let batches := split.count / batchSize
  let correct ← (List.range batches).foldlM (init := 0) fun correct b => do
    let first := b * batchSize
    let out ← run { model, images := ← device.upload (split.imageBatch batchSize first) }
    pure (correct + countCorrect split first (← out.logits.read))
  pure (correct.toFloat / (batches * batchSize).toFloat)

def optimizer : Optimizer Γ Mlp (MomentumState Mlp) :=
  momentum 0.05 0.9

def initialModel (device : Runtime.Device) : IO (Mlp Buffer) :=
  let leaves : StateT StdGen IO (Mlp Buffer) := PyTree.generateM fun d shape _ => do
    device.upload (← modifyGet (initFanIn d shape))
  leaves.run' (mkStdGen 42)

/--
`steps` steps on the first `count` images of `split`, in one run: the training loop is staged, so
the model and the optimizer's state stay on the device, and only the word that says whether to go on
comes back between steps.
-/
def train (device : Runtime.Device) (split : Split) (count : Nat) (steps : Int32)
  : IO (Mlp Buffer) := do
  let begin ← device.compile fun (_ : NoState (Tensor _)) => optimizer.init
  let run ← device.compile (Optimizer.train optimizer (meanSquaredError (count := count)))
  let inputs :=
    { params := ← initialModel device
      state := ← begin {}
      batch := ← split.batch device count 0
      steps := ← device.upload #v[steps] }
  let start ← IO.monoMsNow
  let out ← run inputs
  let loss ← out.loss.read
  IO.println s!"loss {loss[0]} after {steps} steps ({(← IO.monoMsNow) - start} ms)"
  pure out.params

/-- `mnist [steps]` trains on 8192 images, and prints how many of the test images it gets right. -/
def main (args : List String) : IO Unit := do
  let steps := (args.findSome? String.toNat?).getD 500
  let trainSplit ← loadSplit "data/mnist/train"
  let test ← loadSplit "data/mnist/t10k"
  let device ← Runtime.Device.create
  IO.println s!"running on {← device.name}"
  let model ← train device trainSplit 8192 steps.toInt32
  IO.println s!"test accuracy: {← accuracy device model test}"

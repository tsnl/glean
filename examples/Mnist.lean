import Glean.Std.NN
import Glean.Lower.Backend

open Glean Glean.Std Glean.Lower

--
-- Model
--

/-- MNIST's 28 × 28 digits, average-pooled 2 × 2 to keep the CPU interpreter's work small. -/
def pixels : Nat := 14 * 14
def hiddenDim : Nat := 64
def classes : Nat := 10
def batchSize : Nat := 32

structure Mlp (F : DType → Shape → Type) where
  hidden : Linear .f32 pixels hiddenDim F
  output : Linear .f32 hiddenDim classes F
deriving PyTree

def Mlp.forward
    {σ : Type}
    {batch : Nat}
    (model : Mlp (Tensor σ))
    (images : Tensor σ Float32 #[batch, pixels])
  : Stage σ (Tensor σ Float32 #[batch, classes]) := do
  let hidden ← (← model.hidden.forward images).relu
  model.output.forward hidden

structure Batch (count : Nat) (F : DType → Shape → Type) where
  images : F .f32 #[count, pixels]
  labels : F .f32 #[count, classes]
deriving PyTree

def meanSquaredError
    {σ : Type}
    {count : Nat}
    (model : Mlp (Tensor σ))
    (batch : Batch count (Tensor σ))
  : Stage σ (Scalar σ Float32) := do
  let sse ← sumSquaredError (← model.forward batch.images) batch.labels
  let scale ← Scalar.lit (1 / count.toFloat32)
  scale * sse

structure Inference (F : DType → Shape → Type) where
  model : Mlp F
  images : F .f32 #[batchSize, pixels]
deriving PyTree

structure Logits (F : DType → Shape → Type) where
  logits : F .f32 #[batchSize, classes]
deriving PyTree

def infer
    {σ : Type}
    (inputs : Inference (Tensor σ))
  : Stage σ (Logits (Tensor σ)) := do
  pure { logits := ← inputs.model.forward inputs.images }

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

def Split.batch (split : Split) (count first : Nat) : Batch count Data where
  images := split.imageBatch count first
  labels := Vector.ofFn fun flat =>
    if split.label (first + flat.val / classes) == flat.val % classes then 1 else 0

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
    (run : Inference Data → IO (Logits Data))
    (model : Mlp Data)
    (split : Split)
  : IO Float := do
  let batches := split.count / batchSize
  let correct ← (List.range batches).foldlM (init := 0) fun correct b => do
    let first := b * batchSize
    let out ← run { model, images := split.imageBatch batchSize first }
    pure (correct + countCorrect split first out.logits)
  pure (correct.toFloat / (batches * batchSize).toFloat)

def optimizer : Optimizer Mlp (MomentumState Mlp) :=
  momentum 0.05 0.9

def initialModel : Mlp Data :=
  Id.run ((PyTree.generateM fun d shape _ => initFanIn d shape).run' (mkStdGen 42))

/--
How many images each batch holds, how many steps one run takes on each, and how many batches to
train on.
-/
structure Schedule where
  images : Nat
  stepsPerBatch : Nat
  batches : Nat

/--
Train on `batches` batches in turn and report the test accuracy. Each batch is one run of a staged
training loop, so the model and the optimizer's state stay where `backend` runs it for
`stepsPerBatch` steps, and only the word that says whether to go on comes back between them.
-/
def train (backend : Backend) (trainSplit test : Split) (schedule : Schedule) : IO Unit := do
  IO.println s!"running on {← backend.name}"
  let trainer ← backend.compile
    (optimizer.train (meanSquaredError (count := schedule.images)))
  let inferrer ← backend.compile (O := Logits) infer
  let steps : Int32 := schedule.stepsPerBatch.toInt32
  let start ← IO.monoMsNow
  let (params, _) ← (List.range schedule.batches).foldlM (init := (initialModel, optimizer.init))
    fun (params, state) i => do
      let first := i % (trainSplit.count / schedule.images) * schedule.images
      let batch := trainSplit.batch schedule.images first
      let out ← trainer { params, state, batch, steps := ⟨#[steps], rfl⟩ }
      if (i + 1) % 25 == 0 || i + 1 == schedule.batches then
        let elapsed := (← IO.monoMsNow) - start
        IO.println (s!"step {(i + 1) * schedule.stepsPerBatch} on {schedule.images} images: " ++
          s!"loss {out.loss.toArray[0]!} ({elapsed} ms)")
      pure (out.params, out.state)
  IO.println s!"test accuracy: {← accuracy inferrer params test}"

/--
`mnist [steps]` trains on the CPU interpreter, one step on each batch of 32; `mnist device [steps]`
runs every step on one batch of 8192 on a WebGPU device.
-/
def main (args : List String) : IO Unit := do
  let steps := args.findSome? String.toNat?
  let trainSplit ← loadSplit "data/mnist/train"
  let test ← loadSplit "data/mnist/t10k"
  if args.contains "device" then
    let backend := .webgpu (← WebGPU.Device.create)
    train backend trainSplit test { images := 8192, stepsPerBatch := steps.getD 500, batches := 1 }
  else
    let batches := steps.getD (trainSplit.count / batchSize)
    train .cpu trainSplit test { images := batchSize, stepsPerBatch := 1, batches }

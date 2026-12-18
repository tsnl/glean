import Glean.Std.NN
import Glean.Lower.Fuse
import Glean.Lower.Interp
import Glean.Lower.Program
import Glean.Lower.WebGPU

open Glean Glean.Std Glean.Lower

--
-- Model
--

/-- MNIST's 28 × 28 digits, average-pooled 2 × 2 to keep the CPU interpreter's work small. -/
def pixels : Nat := 14 * 14
def hiddenDim : Nat := 64
def classes : Nat := 10
def batchSize : Nat := 32
/-- The images a loop on the device trains on, all of them at every step. -/
def deviceBatchSize : Nat := 8192

structure Mlp (F : Shape → Type) where
  hidden : Linear pixels hiddenDim F
  output : Linear hiddenDim classes F
deriving PyTree

def Mlp.forward
    {σ : Type}
    {batch : Nat}
    (model : Mlp (Tensor σ Float32))
    (images : Tensor σ Float32 #[batch, pixels])
  : Stage σ (Tensor σ Float32 #[batch, classes]) := do
  let hidden ← (← model.hidden.forward images).relu
  model.output.forward hidden

structure Batch (count : Nat) (F : Shape → Type) where
  images : F #[count, pixels]
  labels : F #[count, classes]
deriving PyTree

def meanSquaredError
    {σ : Type}
    {count : Nat}
    (model : Mlp (Tensor σ Float32))
    (batch : Batch count (Tensor σ Float32))
  : Stage σ (Scalar σ Float32) := do
  let sse ← sumSquaredError (← model.forward batch.images) batch.labels
  let scale ← Scalar.lit (1 / count.toFloat32)
  scale * sse

structure Inference (F : Shape → Type) where
  model : Mlp F
  images : F #[batchSize, pixels]
deriving PyTree

structure Logits (F : Shape → Type) where
  logits : F #[batchSize, classes]
deriving PyTree

def infer
    {σ : Type}
    (inputs : Inference (Tensor σ Float32))
  : Stage σ (Logits (Tensor σ Float32)) := do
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

def Split.batch (split : Split) (count first : Nat) : Batch count (Value Float32) where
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
    (run : Inference (Value Float32) → IO (Logits (Value Float32)))
    (model : Mlp (Value Float32))
    (split : Split)
  : IO Float := do
  let batches := split.count / batchSize
  let correct ← (List.range batches).foldlM (init := 0) fun correct b => do
    let first := b * batchSize
    let out ← run { model, images := split.imageBatch batchSize first }
    pure (correct + countCorrect split first out.logits)
  pure (correct.toFloat / (batches * batchSize).toFloat)

def optimizer : Optimizer Float32 Mlp (MomentumState Mlp) :=
  momentum (0.05 : Float32) 0.9

def initialModel : Mlp (Value Float32) :=
  Id.run ((PyTree.generateM fun shape _ => initFanIn shape).run' (mkStdGen 42))

/-- Stage the training step once and run it on each batch via `Interp`. -/
def trainOnCpu (steps : Option Nat) : IO Unit := do
  let train ← loadSplit "data/mnist/train"
  let steps := steps.getD (train.count / batchSize)
  let test ← loadSplit "data/mnist/t10k"
  let stepProgram ← IO.ofExcept (Program.stage (optimizer.step meanSquaredError))
  let inferProgram ← IO.ofExcept (Program.stage (O := Logits) infer)
  let mut params := initialModel
  let mut state := optimizer.init
  let start ← IO.monoMsNow
  for i in [0:steps] do
    let first := i % (train.count / batchSize) * batchSize
    let out ← IO.ofExcept
      (Interp.run stepProgram { params, state, batch := train.batch batchSize first })
    params := out.params
    state := out.state
    if (i + 1) % 25 == 0 then
      let elapsed := (← IO.monoMsNow) - start
      IO.println s!"step {i + 1}: loss {out.loss.toArray[0]!} ({elapsed} ms)"
  let run inputs := IO.ofExcept (Interp.run inferProgram inputs)
  IO.println s!"test accuracy: {← accuracy run params test}"

/--
Stage the whole training loop and run it once on a WebGPU device. The model and the optimizer's
state go up before the first step and come back after the last; in between, each step updates
them where they are, and the device hands back only the word that says whether to go on.
-/
def trainOnDevice (steps : Option Nat) : IO Unit := do
  let train ← loadSplit "data/mnist/train"
  let steps := steps.getD 500
  let test ← loadSplit "data/mnist/t10k"
  let device ← WebGPU.Device.create
  IO.println s!"WebGPU device: {← device.name}"
  let trainProgram ← IO.ofExcept
    (Program.stage (optimizer.train (meanSquaredError (count := deviceBatchSize))))
  let trainer ← WebGPU.compile device trainProgram.fuse
  let inferProgram ← IO.ofExcept (Program.stage (O := Logits) infer)
  let inferrer ← WebGPU.compile device inferProgram.fuse
  let batch := train.batch deviceBatchSize 0
  let start ← IO.monoMsNow
  let out ← trainer.run
    { params := initialModel, state := optimizer.init, batch, steps := ⟨#[steps.toFloat32], rfl⟩ }
  let elapsed := (← IO.monoMsNow) - start
  IO.println (s!"{steps} steps on {deviceBatchSize} images in one run: " ++
    s!"loss {out.loss.toArray[0]!} ({elapsed} ms)")
  IO.println s!"test accuracy: {← accuracy inferrer.run out.params test}"

/-- `mnist [steps]` trains on the CPU interpreter, and `mnist device [steps]` on a WebGPU device. -/
def main (args : List String) : IO Unit :=
  let steps := args.findSome? String.toNat?
  if args.contains "device" then trainOnDevice steps else trainOnCpu steps

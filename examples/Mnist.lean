import Glean

open Glean.Tensor Glean.Transforms Glean.ML

--
-- Model
--

/-- MNIST's 28 × 28 digits, average-pooled 2 × 2 to keep the CPU backend's work small. -/
def pixels : Nat := 14 * 14
def hiddenDim : Nat := 64
def classes : Nat := 10
def batchSize : Nat := 32

structure Mlp (F : Shape → Type) where
  hidden : Linear pixels hiddenDim F
  output : Linear hiddenDim classes F
deriving Pytree

def Mlp.forward
    {S : Shape → Type}
    {M : Type → Type}
    [Backend S Float32 M]
    {batch : Nat}
    (model : Mlp (Tensor S))
    (images : Tensor S #[batch, pixels])
  : Backend.Run S (Tensor S #[batch, classes]) := do
  let hidden ← (← model.hidden.forward images).relu
  model.output.forward hidden

structure Batch (F : Shape → Type) where
  images : F #[batchSize, pixels]
  labels : F #[batchSize, classes]
deriving Pytree

def meanSquaredError
    {S : Shape → Type}
    {M : Type → Type}
    [Backend S Float32 M]
    (model : Mlp (Tensor S))
    (batch : Batch (Tensor S))
  : Backend.Run S (Tensor S #[]) := do
  let sse ← sumSquaredError (← model.forward batch.images) batch.labels
  (1 / batchSize.toFloat32) * sse

structure Inference (F : Shape → Type) where
  model : Mlp F
  images : F #[batchSize, pixels]
deriving Pytree

structure Logits (F : Shape → Type) where
  logits : F #[batchSize, classes]
deriving Pytree

def infer
    {S : Shape → Type}
    {M : Type → Type}
    [Backend S Float32 M]
    (inputs : Inference S)
  : Backend.Run S (Logits (Tensor S)) := do
  pure { logits := ← (Pytree.tensors inputs.model).forward (.ofStorage inputs.images) }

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

def Split.imageBatch (split : Split) (first : Nat) : Value Float32 #[batchSize, pixels] :=
  Vector.ofFn fun flat => split.pooledPixel (first + flat.val / pixels) (flat.val % pixels)

def Split.batch (split : Split) (first : Nat) : Batch (Value Float32) where
  images := split.imageBatch first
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

/-- The eager CPU backend. Lazy mode replays traced programs on it too. -/
abbrev Cpu := Value Float32

def accuracy
    (infer : Inference Cpu → Backend.Run Cpu (Logits (Tensor Cpu)))
    (model : Mlp Cpu)
    (split : Split)
  : IO Float := do
  let batches := split.count / batchSize
  let correct ← (List.range batches).foldlM (init := 0) fun correct b => do
    let first := b * batchSize
    let out ← IO.ofExcept ((infer { model, images := split.imageBatch first }).run' ())
    pure (correct + countCorrect split first out.logits.value)
  pure (correct.toFloat / (batches * batchSize).toFloat)

/-- `mnist [steps] [--lazy]`: train eagerly, or replay a traced training step on each batch. -/
def main (args : List String) : IO Unit := do
  let lazy := args.contains "--lazy"
  let train ← loadSplit "data/mnist/train"
  let steps := (args.findSome? String.toNat?).getD (train.count / batchSize)
  let test ← loadSplit "data/mnist/t10k"
  let opt := momentum (0.05 : Float32) 0.9
  let stepProgram ← IO.ofExcept (Program.stage (opt.step meanSquaredError))
  let inferProgram ← IO.ofExcept (Program.stage (O := Logits) infer)
  let step := if lazy then stepProgram.run else opt.step meanSquaredError
  let infer := if lazy then inferProgram.run else infer
  let mut params : Mlp Cpu :=
    Id.run ((Pytree.generateM fun shape _ => initFanIn shape).run' (mkStdGen 42))
  let mut state : Slots 1 Mlp Cpu := Slots.zeros
  let start ← IO.monoMsNow
  for i in [0:steps] do
    let first := i % (train.count / batchSize) * batchSize
    let out ← IO.ofExcept ((step { params, state, batch := train.batch first }).run' ())
    params := Pytree.map (fun _ t => t.value) out.params
    state := Pytree.map (P := Slots 1 Mlp) (fun _ t => t.value) out.state
    if (i + 1) % 25 == 0 then
      let elapsed := (← IO.monoMsNow) - start
      IO.println s!"step {i + 1}: loss {out.loss.value.toArray[0]!} ({elapsed} ms)"
  IO.println s!"test accuracy: {← accuracy infer params test}"

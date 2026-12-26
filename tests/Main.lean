import Glean.Std.Image
import Glean.Std.NN
import Glean.Std.Sort
import Glean.Lower.Compile
import Splat.Colmap
import Splat.Density
import Splat.Ply
import Splat.Tiles

open Glean Glean.Std Glean.Lower

variable {Γ : Context}

--
-- Helpers
--

private abbrev Values (d : DType) (shape : Shape) : Type :=
  Value d.Host shape

/-- The elements of a leaf, as many as there turn out to be. -/
private abbrev Elements (d : DType) (_ : Shape) : Type :=
  Array d.Host

private structure Leaf (d : DType) (shape : Shape) (F : DType → Shape → Type) where
  leaf : F d shape
deriving PyTree

private structure Pair (d : DType) (s t : Shape) (F : DType → Shape → Type) where
  first : F d s
  second : F d t
deriving PyTree

private structure Args (P C : (DType → Shape → Type) → Type) (F : DType → Shape → Type) where
  params : P F
  consts : C F
deriving PyTree

private structure Solution
    (d : DType)
    (P : (DType → Shape → Type) → Type)
    (F : DType → Shape → Type)
  where
  loss : F d #[]
  grads : P F
deriving PyTree

private def detInt32 (shape : Shape) (seed : Nat) : Value Int32 shape :=
  Vector.ofFn fun i =>
    let x : Int := Int.ofNat ((i.val * 37 + seed * 13 + 7) % 19) - 9
    Int32.ofInt x

private def detFloat32 (shape : Shape) (seed : Nat) : Value Float32 shape :=
  Vector.ofFn fun i =>
    let x : Int := Int.ofNat ((i.val * 37 + seed * 13 + 7) % 19) - 9
    x.toFloat.toFloat32 * (0.125 : Float32)

private def expect (what : String) (holds : Bool) : IO Unit :=
  unless holds do throw (.userError s!"not so: {what}")

/-- Expect each of `found` within `tolerance` of the one of `wanted` in its place. -/
private def expectClose (label : String) (tolerance : Float) (found : Array Float32)
    (wanted : Array Float) : IO Unit := do
  let close := (found.zip wanted).all fun (found, wanted) =>
    (found.toFloat - wanted).abs ≤ tolerance
  unless found.size == wanted.size && close do
    throw (.userError s!"{label}: {found}, not {wanted}")

/-- The bytes of each leaf of `tree`, which tell apart `-0` and each NaN. -/
private def leafBytes
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (tree : P Elements)
  : List (Array UInt8) :=
  PyTree.toList (fun d _ elements => (encodeData d elements).data) tree

private def leafValues
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (tree : P Elements)
  : List (Array Float) :=
  PyTree.toList (fun _ _ elements => elements.map Datatype.toFloat) tree

/-- Expect the leaves of `found` to be those of `wanted`, bit for bit. -/
private def expectSame
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (label : String)
    (found wanted : P Elements)
  : IO Unit :=
  unless leafBytes found == leafBytes wanted do
    throw (.userError s!"{label}: {leafValues found}, not {leafValues wanted}")

private def put
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (device : Runtime.Device)
    (tree : P Values)
  : IO (P Buffer) :=
  PyTree.mapM (fun _ _ values => device.upload values) tree

private def read {P : (DType → Shape → Type) → Type} [PyTree P] (tree : P Buffer)
  : IO (P Elements) :=
  PyTree.mapM (fun _ _ buffer => do pure (← buffer.read).toArray) tree

private def run
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (device : Runtime.Device)
    (f : I (Tensor (ProgramScope I)) → O (Tensor (ProgramScope I)))
    (inputs : I Values)
  : IO (O Elements) := do
  let compiled ← device.compile f
  read (← compiled (← put device inputs))

/--
What every lowered program must be: each step loads only buffers that an earlier step makes or
that are parameters of its block or an earlier one, and none that it makes itself; and no dispatch
binds more buffers than WebGPU allows a shader stage by default.
-/
private def checkWellFormed
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (label : String)
    (program : Program I O)
  : IO Unit := do
  let mut made : Array BufferId := #[]
  for (block, index) in program.blocks.zipIdx do
    made := made ++ block.params
    for step in program.blockSteps index do
      for buffer in step.loadBuffers do
        unless made.contains buffer && !step.made.contains buffer do
          throw (.userError s!"{label}: a step loads buffer {buffer} before anything makes it")
      made := made ++ step.made
  for op in (Plan.ofProgram program).ops do
    if let .dispatch _ attachments _ := op then
      unless attachments.size ≤ 8 do
        throw (.userError s!"{label}: a dispatch binds {attachments.size} buffers")

/--
Compile `f` once, and expect of it, for the inputs of each case, the outputs beside them. It runs
twice on the same buffers, which the first run must leave as they are for the second.
-/
private def check
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (device : Runtime.Device)
    (label : String)
    (f : I (Tensor (ProgramScope I)) → O (Tensor (ProgramScope I)))
    (cases : List (I Values × O Elements))
  : IO Unit := do
  checkWellFormed label (← IO.ofExcept (Program.stage f))
  let compiled ← device.compile f
  for ((inputs, wanted), index) in cases.zipIdx do
    let given ← put device inputs
    for _ in [0:2] do
      expectSame s!"{label} (case {index})" (← read (← compiled given)) wanted

--
-- Operations
--

private def reluBias
    (inputs : Pair .i32 #[2, 2] #[2] (Tensor Γ))
  : Tensor Γ Int32 #[2, 2] :=
  let b : Tensor Γ Int32 #[2, 2] := inputs.second.broadcast #[2]
  (inputs.first + b).relu

private def reluBiasInputs : Pair .i32 #[2, 2] #[2] Values :=
  ⟨⟨#[1, -3, 2, 0], rfl⟩, ⟨#[-1, 2], rfl⟩⟩

private def reluBiasLeaf
    (inputs : Pair .i32 #[2, 2] #[2] (Tensor Γ))
  : Leaf .i32 #[2, 2] (Tensor Γ) :=
  ⟨reluBias inputs⟩

private def reluBiasTransposedLeaf
    (inputs : Pair .i32 #[2, 2] #[2] (Tensor Γ))
  : Leaf .i32 (Shape.swapAxes #[2, 2] 0 1) (Tensor Γ) :=
  ⟨(reluBias inputs).swapAxes 0 1⟩

/-- Reducing `max` over an empty axis fails, unless lowering prunes it as undemanded. -/
private def failingMax : Tensor Γ Int32 (Shape.eraseAxis #[0] 0) :=
  let empty : Tensor Γ Int32 #[0] := literal ⟨#[], rfl⟩
  empty.reduce .max 0

#guard (Program.stage (O := Leaf .i32 _) fun (_ : Leaf .i32 #[] (Tensor _)) =>
  ⟨failingMax⟩).toOption.isNone

private def unusedFailingMax
    (inputs : Pair .i32 #[2, 2] #[2] (Tensor Γ))
  : Leaf .i32 #[2, 2] (Tensor Γ) :=
  let _ : Tensor Γ _ _ := failingMax
  ⟨reluBias inputs⟩

/-- Statements the result does not depend on are pruned before lowering, whatever their dtype. -/
private def unusedMixedDType
    (inputs : Pair .i32 #[2, 2] #[2] (Tensor Γ))
  : Leaf .i32 #[2, 2] (Tensor Γ) :=
  let _ : Scalar Γ .u32 := 7
  ⟨reluBias inputs⟩

mutual
  /-- How many ops a block binds, with those in its lazy values, arms and bodies. -/
  private partial def Glean.Block.ops {Γ : Context} {outs : List Ty} : Glean.Block Γ outs → Nat
    | .return _ => 0
    | .let_ op rest => 1 + op.inside + rest.ops
    | .lazy value rest => value.ops + rest.ops

  private partial def Glean.Op.inside {Γ : Context} {made : List Ty}
    : Op Var Glean.Block Γ made → Nat
    | .branch _ ifNonzero ifZero => ifNonzero.ops + ifZero.ops
    | .loop _ _ body => body.ops
    | _ => 0
end

/-- How many of the ops of a block are in its arms and bodies. -/
private def Glean.Block.opsInside {Γ : Context} {outs : List Ty} : Glean.Block Γ outs → Nat
  | .return _ => 0
  | .let_ op rest => op.inside + rest.opsInside
  | .lazy value rest => value.opsInside + rest.opsInside

/-- How many ops each lazy value of a block has. -/
private def Glean.Block.lazies {Γ : Context} {outs : List Ty} : Glean.Block Γ outs → List Nat
  | .return _ => []
  | .let_ _ rest => rest.lazies
  | .lazy value rest => value.ops :: rest.lazies

/-- One op applied to one operand twice, and then to its result twice, is two ops. -/
private def squareOfDouble (x : Leaf .i32 #[2] (Tensor Γ)) : Leaf .i32 #[2] (Tensor Γ) :=
  ⟨(x.leaf + x.leaf) * (x.leaf + x.leaf)⟩

#guard (graphOf squareOfDouble).map (·.ops) == some 2

private def matmulLeaf
    {d : DType}
    {m k n : Nat}
    (inputs : Pair d #[m, k] #[k, n] (Tensor Γ))
  : Leaf d #[m, n] (Tensor Γ) :=
  ⟨matmul inputs.first inputs.second⟩

private def bmatmulLeaf
    (inputs : Pair .i32 (#[2] ++ #[1, 2]) (#[2] ++ #[2, 1]) (Tensor Γ))
  : Leaf .i32 (#[2] ++ #[1, 1]) (Tensor Γ) :=
  ⟨bmatmul inputs.first inputs.second⟩

private def matmulIntInputs : Pair .i32 #[2, 2] #[2, 2] Values :=
  ⟨⟨#[1, 2, 3, 4], rfl⟩, ⟨#[5, 6, 7, 8], rfl⟩⟩

private def matmulF32Inputs : Pair .f32 #[1, 2] #[2, 2] Values :=
  ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩

private def matmulF16Inputs : Pair .f16 #[2, 3] #[3, 2] Values :=
  ⟨⟨#[1.5, -2.0, 0.25, 0.1, 3.0, -0.5], rfl⟩,
   ⟨#[2.0, 0.5, -1.0, 3.0, 4.0, -0.25], rfl⟩⟩

private def bmatmulIntInputs : Pair .i32 (#[2] ++ #[1, 2]) (#[2] ++ #[2, 1]) Values :=
  ⟨⟨#[1, 2, 5, 6], rfl⟩, ⟨#[3, 4, 7, 8], rfl⟩⟩

private def elemSuite
    {d : DType}
    (inputs : Pair d #[4] #[4] (Tensor Γ))
  : Leaf d #[4] (Tensor Γ) :=
  let a := inputs.first
  let b := inputs.second
  let sum := a + b
  let diff := a - b
  let prod := sum * diff
  let absB := Tensor.select (b.lt 0) (-b) b
  let quot := prod / (absB + 1)
  let negA := -a
  let below := Tensor.select (negA.lt 0) (-1) 0
  let signNegA := Tensor.select (Tensor.lt 0 negA) 1 below
  ⟨(quot.relu) + signNegA⟩

private def reluLeaf
    {d : DType}
    {shape : Shape}
    (inputs : Leaf d shape (Tensor Γ))
  : Leaf d shape (Tensor Γ) :=
  ⟨inputs.leaf.relu⟩

private def reluEdges : Leaf .f32 #[5] Values :=
  ⟨⟨#[(-1.0 : Float32) / 0.0, -1.5, -0.0, 2.5, (1.0 : Float32) / 0.0], rfl⟩⟩

private def elemF16Inputs : Pair .f16 #[4] #[4] Values :=
  ⟨⟨#[0.1, -1.5, 3.25, 0.0], rfl⟩, ⟨#[0.2, 0.3, -2.5, 1.0], rfl⟩⟩

private def lessThan
    {d : DType}
    (inputs : Pair d #[4] #[4] (Tensor Γ))
  : Leaf .i32 #[4] (Tensor Γ) :=
  ⟨inputs.first.lt inputs.second⟩

private def lessThanInputs
    {d : DType}
    [OfNat d.Host 0]
    [OfNat d.Host 2]
    [OfNat d.Host 5]
  : Pair d #[4] #[4] Values :=
  ⟨⟨#[0, 2, 5, 2], rfl⟩, ⟨#[2, 2, 0, 5], rfl⟩⟩

private def matmulBiasReluLeaf
    {d : DType}
    (inputs : Args (Pair d #[2, 3] #[3, 2]) (Leaf d #[2]) (Tensor Γ))
  : Leaf d #[2, 2] (Tensor Γ) :=
  let bias : Tensor Γ d #[2, 2] := inputs.consts.leaf.broadcast #[2]
  ⟨((matmul inputs.params.first inputs.params.second) + bias).relu⟩

private def matmulBiasReluF16Inputs :
    Args (Pair .f16 #[2, 3] #[3, 2]) (Leaf .f16 #[2]) Values :=
  { params := matmulF16Inputs, consts := ⟨⟨#[-1.0, 6.0], rfl⟩⟩ }

private def matmulTransposedLeaf
    {d : DType}
    (inputs : Pair d #[2, 3] #[3, 2] (Tensor Γ))
  : Leaf d (Shape.swapAxes #[2, 2] 0 1) (Tensor Γ) :=
  ⟨(matmul inputs.first inputs.second).swapAxes 0 1⟩

private def reducedRows (operator : ReduceOp) (x : Leaf .i32 #[2, 3] (Tensor Γ))
  : Leaf .i32 (Shape.eraseAxis #[2, 3] 1) (Tensor Γ) :=
  ⟨x.leaf.reduce operator 1⟩

private def reducedOverNothing (x : Leaf .f32 #[0, 2] (Tensor Γ))
  : Pair .f32 (Shape.eraseAxis #[0, 2] 0) (Shape.eraseAxis #[0, 2] 0) (Tensor Γ) :=
  ⟨x.leaf.reduce .add 0, x.leaf.reduce .mul 0⟩

private def checkOperations (device : Runtime.Device) : IO Unit := do
  let moreReluBiasInputs : Pair .i32 #[2, 2] #[2] Values :=
    ⟨⟨#[-5, 4, 0, -1], rfl⟩, ⟨#[10, -2], rfl⟩⟩
  check device "reluBias" reluBiasLeaf
    [(reluBiasInputs, ⟨#[0, 0, 1, 2]⟩), (moreReluBiasInputs, ⟨#[5, 2, 10, 0]⟩)]
  check device "reluBiasTransposed" reluBiasTransposedLeaf
    [(reluBiasInputs, ⟨#[0, 1, 0, 2]⟩), (moreReluBiasInputs, ⟨#[5, 10, 2, 0]⟩)]
  check device "unusedFailingMax" unusedFailingMax [(reluBiasInputs, ⟨#[0, 0, 1, 2]⟩)]
  check device "unusedMixedDType" unusedMixedDType [(reluBiasInputs, ⟨#[0, 0, 1, 2]⟩)]
  check device "matmulInt32" (matmulLeaf (d := .i32)) [(matmulIntInputs, ⟨#[19, 22, 43, 50]⟩)]
  check device "matmulFloat32" (matmulLeaf (d := .f32)) [(matmulF32Inputs, ⟨#[4, 6]⟩)]
  check device "matmulFloat16" (matmulLeaf (d := .f16))
    [(matmulF16Inputs, ⟨#[6, -5.3125, -4.80078125, 9.171875]⟩)]
  check device "matmulBiasReluFloat16" (matmulBiasReluLeaf (d := .f16))
    [(matmulBiasReluF16Inputs, ⟨#[5, 0.6875, 0, 15.171875]⟩)]
  check device "matmulTransposedFloat16" (matmulTransposedLeaf (d := .f16))
    [(matmulF16Inputs, ⟨#[6, -4.80078125, -5.3125, 9.171875]⟩)]
  check device "bmatmulInt32" bmatmulLeaf [(bmatmulIntInputs, ⟨#[11, 83]⟩)]
  check device "elemFloat16" (elemSuite (d := .f16))
    [(elemF16Inputs, ⟨#[-1, 2.662109375, 0.232421875, 0]⟩)]
  -- `select` keeps `-inf` out of the product that `x * (0 < x)` would make a NaN.
  check device "reluEdges" (reluLeaf (d := .f32))
    [(reluEdges, ⟨#[0, 0, 0, 2.5, (1.0 : Float32) / 0.0]⟩)]
  check device "lessThanInt32" (lessThan (d := .i32)) [(lessThanInputs, ⟨#[1, 0, 0, 1]⟩)]
  -- An unsigned difference wraps, so `lt` is a comparison and not the sign of one.
  check device "lessThanUInt32" (lessThan (d := .u32)) [(lessThanInputs, ⟨#[1, 0, 0, 1]⟩)]
  check device "lessThanFloat32" (lessThan (d := .f32)) [(lessThanInputs, ⟨#[1, 0, 0, 1]⟩)]
  check device "lessThanFloat16" (lessThan (d := .f16)) [(elemF16Inputs, ⟨#[1, 1, 0, 1]⟩)]
  let reductions : List (String × ReduceOp × Array Int32) :=
    [ ("sums", .add, #[9, 2]), ("products", .mul, #[24, -20])
    , ("maxima", .max, #[4, 5]), ("minima", .min, #[2, -4]) ]
  for (name, operator, wanted) in reductions do
    check device s!"the {name} of rows" (reducedRows operator)
      [(⟨⟨#[2, 3, 4, -4, 5, 1], rfl⟩⟩, ⟨wanted⟩)]
  check device "reducedOverNothing" reducedOverNothing [(⟨⟨#[], rfl⟩⟩, ⟨#[0, 0], #[1, 1]⟩)]
  -- More elements than one dispatch dimension of 64-wide workgroups covers.
  let many := detInt32 #[65535 * 64 + 1000] 24
  check device "flatDispatchSpill" (reluLeaf (d := .i32)) [(⟨many⟩, ⟨many.toArray.map (max 0 ·)⟩)]

--
-- Gradients
--

private def solve
    {d : DType}
    {P C : (DType → Shape → Type) → Type}
    [PyTree P]
    [PyTree C]
    (f : Loss P C d)
    (args : Args P C (Tensor Γ))
  : Solution d P (Tensor Γ) :=
  let (loss, grads) := valueAndGrad f args.params args.consts
  { loss, grads }

private structure Mlp (d : DType) (F : DType → Shape → Type) where
  x : F d #[2, 2]
  wEnc : F d #[2, 2]
  bEnc : F d #[2]
  wProj : F d #[2, 2]
  wOut : F d #[2, 1]
  bOut : F d #[1]
deriving PyTree

private def mlpLoss
    (m : Mlp .i32 (Tensor Γ))
    (y : Leaf .i32 #[2, 1] (Tensor Γ))
  : Scalar Γ Int32 :=
  let bEnc : Tensor Γ Int32 #[2, 2] := m.bEnc.broadcast #[2]
  let enc := ((matmul m.x m.wEnc) + bEnc).relu
  let proj := matmul enc m.wProj
  let bOut : Tensor Γ Int32 #[2, 1] := m.bOut.broadcast #[2]
  let diff := ((matmul proj m.wOut) + bOut) - y.leaf
  (diff * diff).sum

private def mlpInputs : Args (Mlp .i32) (Leaf .i32 #[2, 1]) Values := {
  params := {
    x := ⟨#[1, 1, 0, -1], rfl⟩
    wEnc := ⟨#[1, -1, 2, 1], rfl⟩
    bEnc := ⟨#[0, -2], rfl⟩
    wProj := ⟨#[1, 1, 0, 2], rfl⟩
    wOut := ⟨#[3, -1], rfl⟩
    bOut := ⟨#[1], rfl⟩ }
  consts := ⟨⟨#[4, 0], rfl⟩⟩ }

private def sharedLoss
    (params : Pair .i32 #[2] #[2] (Tensor Γ))
    (c : Leaf .i32 #[2] (Tensor Γ))
  : Scalar Γ Int32 :=
  let x := params.first
  ((x * x) + (x * c.leaf)).sum

private def sharedInputs : Args (Pair .i32 #[2] #[2]) (Leaf .i32 #[2]) Values :=
  { params := ⟨⟨#[3, -2], rfl⟩, ⟨#[5, 5], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def matmulLoss
    {d : DType}
    (params : Pair d #[1, 2] #[2, 2] (Tensor Γ))
    (c : Leaf d #[1, 2] (Tensor Γ))
  : Scalar Γ d :=
  ((matmul params.first params.second) * c.leaf).sum

private def matmulLossInputs
  : Args (Pair .f32 #[1, 2] #[2, 2]) (Leaf .f32 #[1, 2]) Values :=
  { params := ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def matmulLossF16Inputs
  : Args (Pair .f16 #[1, 2] #[2, 2]) (Leaf .f16 #[1, 2]) Values :=
  { params := ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def emptyLoss
    (x : Leaf .i32 #[3, 0] (Tensor Γ))
    (_ : Leaf .i32 #[] (Tensor Γ))
  : Scalar Γ Int32 :=
  x.leaf.sum

private def emptyInputs : Args (Leaf .i32 #[3, 0]) (Leaf .i32 #[]) Values :=
  { params := ⟨⟨#[], rfl⟩⟩, consts := ⟨⟨#[0], rfl⟩⟩ }

/-- A comparison is flat wherever it is defined, so it passes no gradient to its operands. -/
private def maskedLoss
    (params : Pair .i32 #[2] #[2] (Tensor Γ))
    (c : Leaf .i32 #[2] (Tensor Γ))
  : Scalar Γ Int32 :=
  (params.first * (params.first.lt c.leaf)).sum

private def productLoss (x : Leaf .i32 #[3] (Tensor Γ)) (_ : Leaf .i32 #[] (Tensor Γ))
  : Scalar Γ .i32 :=
  x.leaf.reduce .mul 0

private def mlpGrads : Mlp .i32 Elements where
  x := #[12, 24, 0, 0]
  wEnc := #[12, 0, 12, 0]
  bEnc := #[12, 0]
  wProj := #[54, -18, 0, 0]
  wOut := #[18, 18]
  bOut := #[8]

/-- The gradient of a loss that is itself a gradient: `6 * x`, by way of `3 * x * x`. -/
private def curveOfCube
    (x : Leaf .f32 #[] (Tensor Γ))
    (rest : Leaf .f32 #[] (Tensor Γ))
  : Scalar Γ .f32 :=
  let (_, slope) := valueAndGrad (fun x _ => x.leaf * x.leaf * x.leaf) x rest
  slope.leaf

-- A loss reads what it is given and nothing else, such as a parameter of a loss around it.
#guard_msgs (drop all) in
#check_failure fun x : Leaf .f32 #[] (Tensor Γ) =>
  valueAndGrad (B := Leaf .f32 #[]) (fun y _ => y.leaf * x.leaf) x x

private def checkGradients (device : Runtime.Device) : IO Unit := do
  check device "mlpGrad" (solve mlpLoss) [(mlpInputs, ⟨#[10], mlpGrads⟩)]
  check device "curveOfCube" (solve curveOfCube)
    [({ params := ⟨⟨#[5], rfl⟩⟩, consts := ⟨⟨#[0], rfl⟩⟩ }, ⟨#[75], ⟨#[30]⟩⟩)]
  check device "sharedGrad" (solve sharedLoss) [(sharedInputs, ⟨#[14], #[7, -3], #[0, 0]⟩)]
  check device "matmulGrad" (solve (d := .f32) matmulLoss)
    [(matmulLossInputs, ⟨#[10], #[2, 3.5], #[1.5, 1.5, 2, 2]⟩)]
  check device "matmulGradFloat16" (solve (d := .f16) matmulLoss)
    [(matmulLossF16Inputs, ⟨#[10], #[2, 3.5], #[1.5, 1.5, 2, 2]⟩)]
  check device "emptyGrad" (solve emptyLoss) [(emptyInputs, ⟨#[0], ⟨#[]⟩⟩)]
  check device "productGrad" (solve productLoss)
    [({ params := ⟨⟨#[2, 3, 4], rfl⟩⟩, consts := ⟨⟨#[0], rfl⟩⟩ }, ⟨#[24], ⟨#[12, 8, 6]⟩⟩)]
  check device "maskedGrad" (solve maskedLoss) [(sharedInputs, ⟨#[-2], #[0, 1], #[0, 0]⟩)]

--
-- Views and scatter
--

private def picked
    {d : DType}
    {shape out : Shape}
    (t : Tensor Γ d shape)
    (axis : Fin shape.size)
    (index : Nat)
    (inRange : index < shape[axis] := by decide)
    (same : shape.eraseAxis axis = out := by simp [Shape.eraseAxis_eq])
  : Tensor Γ d out :=
  (same ▸ (t.pick axis index inRange))

private def six : Leaf .i32 #[6] Values :=
  ⟨⟨#[10, 20, 30, 40, 50, 60], rfl⟩⟩

private def twoByThree : Leaf .i32 #[2, 3] Values :=
  ⟨⟨#[1, 2, 3, 4, 5, 6], rfl⟩⟩

private def weights3 : Leaf .i32 #[3] Values :=
  ⟨⟨#[1, 2, 3], rfl⟩⟩

/-- Every other element from the second, and four from the third. -/
private def slices
    (x : Leaf .i32 #[6] (Tensor Γ))
  : Pair .i32 #[3] #[4] (Tensor Γ) :=
  ⟨x.leaf.slice #v[3] fun | 0 => { start := 1, step := 2 },
    x.leaf.slice #v[4] fun | 0 => { start := 2 }⟩

/-- A slice of a slice reads the buffer at both offsets and both steps together. -/
private def sliceOfSlice
    (x : Leaf .i32 #[6] (Tensor Γ))
  : Leaf .i32 #[2] (Tensor Γ) :=
  let inner : Tensor Γ Int32 #[5] := x.leaf.slice #v[5] fun | 0 => { start := 1 }
  ⟨inner.slice #v[2] fun | 0 => { start := 1, step := 2 }⟩

/-- A slice of two axes at once: the second row, and every other column of it. -/
private def sliceOfBothAxes
    (x : Leaf .i32 #[2, 3] (Tensor Γ))
  : Leaf .i32 #[1, 2] (Tensor Γ) :=
  ⟨x.leaf.slice #v[1, 2] fun | 0 => { start := 1 } | 1 => { step := 2 }⟩

private def rowAndColumn
    (x : Leaf .i32 #[2, 3] (Tensor Γ))
  : Pair .i32 #[3] #[2] (Tensor Γ) :=
  ⟨picked x.leaf 0 1, picked x.leaf 1 2⟩

/-- Slices from the last element back, along one axis or both. -/
private def backwards
    (x : Leaf .i32 #[2, 3] (Tensor Γ))
  : Pair .i32 #[2, 3] #[2, 2] (Tensor Γ) :=
  ⟨x.leaf.slice #v[2, 3] fun | 0 => {} | 1 => { start := 2, step := -1 },
    x.leaf.slice #v[2, 2] fun | 0 => { start := 1, step := -1 } | 1 => { start := 2, step := -2 }⟩

/-- A slice of a slice that goes backwards: every other element, from the last but one. -/
private def sliceOfBackwards
    (x : Leaf .i32 #[6] (Tensor Γ))
  : Leaf .i32 #[3] (Tensor Γ) :=
  let backwards : Tensor Γ Int32 #[6] := x.leaf.slice #v[6] fun | 0 => { start := 5, step := -1 }
  ⟨backwards.slice #v[3] fun | 0 => { start := 1, step := 2 }⟩

/-- Backwards twice is the tensor itself. -/
private def backwardsTwice
    (x : Leaf .i32 #[6] (Tensor Γ))
  : Leaf .i32 #[6] (Tensor Γ) :=
  let backwards (x : Tensor Γ Int32 #[6]) : Tensor Γ Int32 #[6] :=
    x.slice #v[6] fun | 0 => { start := 5, step := -1 }
  ⟨backwards (backwards x.leaf)⟩

/-- A reduction along an axis that is read backwards, whose kernel steps down. -/
private def backwardsProduct
    (x : Leaf .i32 #[2, 3] (Tensor Γ))
  : Leaf .i32 #[2] (Tensor Γ) :=
  let backwards : Tensor Γ Int32 #[2, 3] :=
    x.leaf.slice #v[2, 3] fun | 0 => { start := 1, step := -1 } | 1 => { start := 2, step := -1 }
  ⟨(by simp [Shape.eraseAxis_eq] : Shape.eraseAxis #[2, 3] 1 = #[2]) ▸
    (backwards * (x.leaf + 1)).reduce .add 1⟩

/-- `t` at the elements of a `raw`-shaped tensor that `slices` says, and 0 elsewhere. -/
private def spreadOver
    {d : DType}
    (raw : Shape)
    {counts : Vector Nat raw.size}
    (slices : (i : Fin raw.size) → Slice raw[i] counts[i])
    (t : Tensor Γ d counts.toArray)
  : Tensor Γ d raw :=
  t.scatterAdd ((View.id raw).narrow counts slices) ((View.InRange.id raw).narrow counts slices)

/-- `t` at every other of six elements from the second, and 0 elsewhere. -/
private def onEveryOther (t : Tensor Γ .i32 #[3]) : Tensor Γ .i32 #[6] :=
  spreadOver #[6] (counts := #v[3]) (fun | 0 => { start := 1, step := 2 }) t

/-- The view of a 2 × 2 matrix's diagonal: both of its axes step along the view's one. -/
private def diagonal : View #[2] :=
  { offset := 0, strides := #v[3] }

private theorem diagonal_inRange : diagonal.InRange #[2, 2] := by
  intro coord inside
  have below : coord 0 < 2 := inside 0
  have address : diagonal.address coord = 0 + ∑ i : Fin 1, coord i * 3 := rfl
  simp [address, Shape.numel]
  omega

private def onDiagonal (x : Tensor Γ .i32 #[2, 2]) : Tensor Γ .i32 #[2] :=
  x.through diagonal diagonal_inRange

/--
A scatter puts each element where a view reads it and 0 elsewhere, and adds up what a view reads
at one element: the columns, through a view that repeats a row.
-/
private def scatters
    (x : Pair .i32 #[3] #[2, 3] (Tensor Γ))
  : Pair .i32 #[6] #[3] (Tensor Γ) :=
  let columns : View #[2, 3] := (View.id #[3]).rename fun _ => 1
  ⟨onEveryOther x.first, x.second.scatterAdd columns ((View.InRange.id #[3]).rename (by decide))⟩

private def scattersInputs : Pair .i32 #[3] #[2, 3] Values :=
  ⟨⟨#[1, 2, 3], rfl⟩, twoByThree.leaf⟩

/-- Two scatters in one kernel: the even elements from one operand, the odd from the other. -/
private def interleaved
    (x : Pair .i32 #[3] #[3] (Tensor Γ))
  : Leaf .i32 #[6] (Tensor Γ) :=
  ⟨spreadOver #[6] (counts := #v[3]) (fun | 0 => { step := 2 }) x.first + onEveryOther x.second⟩

/-- Scatters from the last element back: of a vector, and of a matrix along both of its axes. -/
private def spreadBackwards
    (x : Pair .i32 #[3] #[2, 3] (Tensor Γ))
  : Pair .i32 #[6] #[3, 5] (Tensor Γ) :=
  ⟨spreadOver #[6] (counts := #v[3]) (fun | 0 => { start := 4, step := -2 }) x.first,
    spreadOver #[3, 5] (counts := #v[2, 3])
      (fun | 0 => { start := 2, step := -2 } | 1 => { start := 3, step := -1 }) x.second⟩

/-- A scatter forwards of what a view reads backwards. -/
private def spreadOfBackwards
    (x : Leaf .i32 #[3] (Tensor Γ))
  : Leaf .i32 #[6] (Tensor Γ) :=
  ⟨onEveryOther (x.leaf.slice #v[3] fun | 0 => { start := 2, step := -1 })⟩

private def interleavedInputs : Pair .i32 #[3] #[3] Values :=
  ⟨⟨#[1, 2, 3], rfl⟩, ⟨#[10, 20, 30], rfl⟩⟩

/-- A scatter of a tensor with no elements is 0 everywhere, and loads nothing. -/
private def scatterOfEmpty
    (x : Leaf .i32 #[3] (Tensor Γ))
  : Leaf .i32 #[2] (Tensor Γ) :=
  let empty : Tensor Γ Int32 #[0] := x.leaf.slice #v[0] fun | 0 => {}
  ⟨spreadOver #[2] (counts := #v[0]) (fun | 0 => {}) (empty * empty)⟩

/--
A shifted scatter folded into the body of a sum, whose first iteration is at the constant
coordinate 0, below the scatter's offset.
-/
private def shiftedSum
    (x : Leaf .i32 #[3] (Tensor Γ))
  : Leaf .i32 #[] (Tensor Γ) :=
  ⟨(spreadOver #[4] (counts := #v[3]) (fun | 0 => { start := 1 }) x.leaf).sum⟩

/-- The gradient through two views of one parameter: each element gets its neighbour. -/
private def neighbourLoss
    (params : Leaf .i32 #[6] (Tensor Γ))
    (_ : Leaf .i32 #[3] (Tensor Γ))
  : Scalar Γ Int32 :=
  let odds : Tensor Γ Int32 #[3] := params.leaf.slice #v[3] fun | 0 => { start := 1, step := 2 }
  let evens : Tensor Γ Int32 #[3] := params.leaf.slice #v[3] fun | 0 => { step := 2 }
  (odds * evens).sum

private def oneToSix : Leaf .i32 #[6] Values :=
  ⟨⟨#[1, 2, 3, 4, 5, 6], rfl⟩⟩

/-- The gradient of a view is the scatter through it: 0 at what the loss never read. -/
private def stridedLoss
    (params : Leaf .i32 #[6] (Tensor Γ))
    (c : Leaf .i32 #[3] (Tensor Γ))
  : Scalar Γ Int32 :=
  (params.leaf.slice #v[3] (fun | 0 => { start := 1, step := 2 }) * c.leaf).sum

/-- The gradient of a slice that goes backwards along one axis is a scatter that does. -/
private def backwardsLoss
    (params : Leaf .i32 #[2, 3] (Tensor Γ))
    (c : Leaf .i32 #[2, 2] (Tensor Γ))
  : Scalar Γ Int32 :=
  let backwards : Tensor Γ Int32 #[2, 2] :=
    params.leaf.slice #v[2, 2] fun | 0 => {} | 1 => { start := 2, step := -2 }
  (backwards * c.leaf).sum

/-- A view may read one axis of the view along two of its buffer: the gradient is on them. -/
private def diagonalLoss
    (params : Leaf .i32 #[2, 2] (Tensor Γ))
    (c : Leaf .i32 #[2] (Tensor Γ))
  : Scalar Γ Int32 :=
  (onDiagonal params.leaf * c.leaf).sum

private def diagonalInputs : Args (Leaf .i32 #[2, 2]) (Leaf .i32 #[2]) Values :=
  { params := ⟨⟨#[1, 2, 3, 4], rfl⟩⟩, consts := ⟨⟨#[5, 7], rfl⟩⟩ }

private def rowLoss
    (params : Leaf .i32 #[2, 3] (Tensor Γ))
    (c : Leaf .i32 #[3] (Tensor Γ))
  : Scalar Γ Int32 :=
  let row : Tensor Γ Int32 #[3] := picked params.leaf 0 1
  (row * c.leaf).sum

/-- The gradient of a scatter is the view through it. -/
private def scatterLoss
    (params : Leaf .i32 #[3] (Tensor Γ))
    (c : Leaf .i32 #[6] (Tensor Γ))
  : Scalar Γ Int32 :=
  (onEveryOther params.leaf * c.leaf).sum

private theorem swapAxes2D (a b : Nat) : Shape.swapAxes #[a, b] 0 1 = #[b, a] := by
  apply Array.ext
  · simp [Shape.swapAxes, Shape.permute]
  · intro i hi₁ hi₂
    simp only [Shape.swapAxes, Shape.permute, Perm.swap, Array.getElem_ofFn]
    have hlt : i < 2 := by simpa using hi₂
    match i, hlt with
    | 0, _ => rfl
    | 1, _ => rfl

/--
The adjoint of a sum is one number at every element, so the scatter's rule reads a view of a
view, which lowering copies first.
-/
private def summedScatterLoss
    (params : Leaf .i32 #[3] (Tensor Γ))
    (_ : Leaf .i32 #[6] (Tensor Γ))
  : Scalar Γ Int32 :=
  (onEveryOther params.leaf).sum

private def flippedProduct
    (params : Leaf .i32 #[2, 2] (Tensor Γ))
    (_ : Leaf .i32 #[] (Tensor Γ))
  : Scalar Γ Int32 :=
  let flipped : Tensor Γ Int32 #[2, 2] := swapAxes2D 2 2 ▸ params.leaf.swapAxes 0 1
  (flipped * params.leaf).sum

/-- The gradient of a loss that views its parameters, which are a slice with gaps. -/
private def gradOfColumns
    (x : Leaf .i32 #[2, 3] (Tensor Γ))
  : Leaf .i32 #[2, 2] (Tensor Γ) :=
  let columns := x.leaf.slice #v[2, 2] fun | 0 => {} | 1 => { step := 2 }
  (valueAndGrad flippedProduct ⟨columns⟩ ⟨0⟩).2

/-- A branch on one element of a tensor, which is not the first in its buffer. -/
private def pickedFlag (x : Leaf .i32 #[3] (Tensor Γ)) : Leaf .i32 #[] (Tensor Γ) :=
  branch (picked x.leaf 0 1) ⟨1⟩ ⟨2⟩

/-- Two views of a loop's state, which is itself a view with gaps, and is copied once. -/
private def viewsOfSlicedState [Loops Γ] (x : Leaf .i32 #[2, 3] (Tensor Γ))
  : Leaf .i32 #[2] (Tensor Γ) :=
  let columns : Tensor Γ Int32 #[2, 2] := x.leaf.slice #v[2, 2] fun | 0 => {} | 1 => { step := 2 }
  let state := loop columns fun state => .break state
  ⟨picked state 0 0 - picked state 0 1⟩

/-- A slice's bounds are proved at any size, and of shapes that are not known. -/
example {m n : Nat} (x : Tensor Γ .i32 #[640, m + n]) : Tensor Γ .i32 #[480, m] :=
  x.slice #v[480, m] fun | 0 => { start := 500, step := -1 } | 1 => {}

-- A view is dense if its elements are one after another from address 0 on, whatever it views.
#guard ((View.id #[6]).narrow #v[3] fun | 0 => {}).dense
#guard !((View.id #[6]).narrow #v[3] fun | 0 => { start := 1 }).dense
#guard !((View.id #[6]).narrow #v[6] fun | 0 => { start := 5, step := -1 }).dense

private def checkViews (device : Runtime.Device) : IO Unit := do
  check device "slices" slices [(six, ⟨#[20, 40, 60], #[30, 40, 50, 60]⟩)]
  check device "sliceOfSlice" sliceOfSlice [(six, ⟨#[30, 50]⟩)]
  check device "sliceOfBothAxes" sliceOfBothAxes [(twoByThree, ⟨#[4, 6]⟩)]
  check device "backwards" backwards [(twoByThree, ⟨#[3, 2, 1, 6, 5, 4], #[6, 4, 3, 1]⟩)]
  check device "sliceOfBackwards" sliceOfBackwards [(six, ⟨#[50, 30, 10]⟩)]
  check device "backwardsTwice" backwardsTwice [(six, ⟨#[10, 20, 30, 40, 50, 60]⟩)]
  check device "backwardsProduct" backwardsProduct [(twoByThree, ⟨#[43, 34]⟩)]
  check device "rowAndColumn" rowAndColumn [(twoByThree, ⟨#[4, 5, 6], #[3, 6]⟩)]
  check device "scatters" scatters [(scattersInputs, ⟨#[0, 1, 0, 2, 0, 3], #[5, 7, 9]⟩)]
  check device "interleaved" interleaved [(interleavedInputs, ⟨#[1, 10, 2, 20, 3, 30]⟩)]
  check device "spreadBackwards" spreadBackwards
    [(scattersInputs, ⟨#[3, 0, 2, 0, 1, 0], #[0, 6, 5, 4, 0, 0, 0, 0, 0, 0, 0, 3, 2, 1, 0]⟩)]
  check device "spreadOfBackwards" spreadOfBackwards [(weights3, ⟨#[0, 3, 0, 2, 0, 1]⟩)]
  check device "scatterOfEmpty" scatterOfEmpty [(weights3, ⟨#[0, 0]⟩)]
  check device "shiftedSum" shiftedSum [(weights3, ⟨#[6]⟩)]
  check device "viewsOfSlicedState" viewsOfSlicedState [(twoByThree, ⟨#[-3, -3]⟩)]
  check device "pickedFlag" pickedFlag
    [(⟨⟨#[0, 1, 0], rfl⟩⟩, ⟨#[1]⟩), (⟨⟨#[1, 0, 1], rfl⟩⟩, ⟨#[2]⟩)]
  check device "gradOfColumns" gradOfColumns [(twoByThree, ⟨#[2, 8, 6, 12]⟩)]
  check device "neighbourLoss" (solve neighbourLoss)
    [({ params := oneToSix, consts := weights3 }, ⟨#[44], ⟨#[2, 1, 4, 3, 6, 5]⟩⟩)]
  check device "backwardsLoss" (solve backwardsLoss)
    [({ params := twoByThree, consts := ⟨⟨#[1, 2, 3, 4], rfl⟩⟩ },
      ⟨#[39], ⟨#[2, 0, 1, 4, 0, 3]⟩⟩)]
  check device "stridedLoss" (solve stridedLoss)
    [({ params := six, consts := weights3 }, ⟨#[280], ⟨#[0, 1, 0, 2, 0, 3]⟩⟩)]
  check device "diagonalLoss" (solve diagonalLoss) [(diagonalInputs, ⟨#[33], ⟨#[5, 0, 0, 7]⟩⟩)]
  check device "rowLoss" (solve rowLoss)
    [({ params := twoByThree, consts := weights3 }, ⟨#[32], ⟨#[0, 0, 0, 1, 2, 3]⟩⟩)]
  check device "scatterLoss" (solve scatterLoss)
    [({ params := weights3, consts := six }, ⟨#[280], ⟨#[20, 40, 60]⟩⟩)]
  check device "summedScatterLoss" (solve summedScatterLoss)
    [({ params := weights3, consts := six }, ⟨#[6], ⟨#[1, 1, 1]⟩⟩)]

--
-- Math and conversions
--

private def expAndSqrt {d : DType} (x : Leaf d #[4] (Tensor Γ)) : Pair d #[4] #[4] (Tensor Γ) :=
  ⟨x.leaf.exp, x.leaf.sqrt⟩

private def expAndSqrtInputs : Leaf .f32 #[4] Values :=
  ⟨⟨#[0, 0.25, 1, 2.25], rfl⟩⟩

/-- None has an exponential or a root next to a whole number, where a device's last bit decides. -/
private def expAndSqrtInts : Leaf .i32 #[4] Values :=
  ⟨⟨#[2, 3, 5, 10], rfl⟩⟩

private def roots (x : Leaf .i32 #[4] (Tensor Γ)) : Leaf .i32 #[4] (Tensor Γ) :=
  ⟨x.leaf.sqrt⟩

private structure Converted (F : DType → Shape → Type) where
  signed : F .i32 #[6]
  unsigned : F .u32 #[6]
  bits : F .u32 #[6]
  back : F .f32 #[6]
deriving PyTree

/-- A cast keeps the value, toward zero and no further than its range; a bitcast keeps the bits. -/
private def converted (x : Leaf .f32 #[6] (Tensor Γ)) : Converted (Tensor Γ) where
  signed := x.leaf.cast .i32
  unsigned := x.leaf.cast .u32
  bits := x.leaf.bitcast .u32
  back := (x.leaf.bitcast .u32).bitcast .f32

private def convertedInputs : Leaf .f32 #[6] Values :=
  ⟨⟨#[0, 1.75, -1.75, 3e9, -3e9, 5e9], rfl⟩⟩

private structure ConvertedInts (F : DType → Shape → Type) where
  floats : F .f32 #[4]
  halves : F .f16 #[4]
  unsigned : F .u32 #[4]
  bits : F .u32 #[4]
  saturated : F .i32 #[4]
deriving PyTree

private def convertedInts (x : Leaf .i32 #[4] (Tensor Γ)) : ConvertedInts (Tensor Γ) where
  floats := x.leaf.cast .f32
  halves := x.leaf.cast .f16
  unsigned := x.leaf.cast .u32
  bits := x.leaf.bitcast .u32
  saturated := (x.leaf.bitcast .u32).cast .i32

private def convertedIntsInputs : Leaf .i32 #[4] Values :=
  ⟨⟨#[-7, 0, 7, 1000], rfl⟩⟩

private structure Halves (F : DType → Shape → Type) where
  halves : F .f16 #[4]
  bits : F .u32 #[4]
  back : F .f16 #[4]
deriving PyTree

/-- The bits of a 16-bit float are the low bits of a word. -/
private def halves (x : Leaf .f32 #[4] (Tensor Γ)) : Halves (Tensor Γ) :=
  let halves := x.leaf.cast .f16
  { halves, bits := halves.bitcast .u32, back := (halves.bitcast .u32).bitcast .f16 }

private def halvesInputs : Leaf .f32 #[4] Values :=
  ⟨⟨#[0.5, -1.5, 3.25, 1000.5], rfl⟩⟩

private structure Arithmetic (F : DType → Shape → Type) where
  magnitudes : F .i32 #[4]
  greater : F .i32 #[4]
  lesser : F .i32 #[4]
  remainders : F .i32 #[4]
  mean : F .i32 #[]
  trailing : F .i32 #[4, 2]
deriving PyTree

private def arithmetic (x : Pair .i32 #[4] #[4] (Tensor Γ)) : Arithmetic (Tensor Γ) where
  magnitudes := x.first.abs
  greater := x.first.maximum x.second
  lesser := x.first.minimum x.second
  remainders := x.first % x.second
  mean := x.first.mean
  trailing := x.first.broadcastTrailing #[2]

private def arithmeticInputs : Pair .i32 #[4] #[4] Values :=
  ⟨⟨#[7, -7, 9, -1], rfl⟩, ⟨#[2, 2, -4, -4], rfl⟩⟩

private def unsignedRemainders (x : Pair .u32 #[2] #[2] (Tensor Γ)) : Leaf .u32 #[2] (Tensor Γ) :=
  ⟨x.first % x.second⟩

private def unsignedRemaindersInputs : Pair .u32 #[2] #[2] Values :=
  ⟨⟨#[7, 4000000000], rfl⟩, ⟨#[4, 7], rfl⟩⟩

private def sigmoids (x : Leaf .f32 #[3] (Tensor Γ)) : Leaf .f32 #[3] (Tensor Γ) :=
  ⟨x.leaf.sigmoid⟩

/-- `exp` is its own derivative, and the derivative of `sqrt` is half its reciprocal. -/
private def expSqrtLoss
    (x : Pair .f32 #[2] #[2] (Tensor Γ))
    (c : Leaf .f32 #[2] (Tensor Γ))
  : Scalar Γ .f32 :=
  (x.first.exp * c.leaf + x.second.sqrt).sum

private def expSqrtInputs : Args (Pair .f32 #[2] #[2]) (Leaf .f32 #[2]) Values :=
  { params := ⟨⟨#[0, 0], rfl⟩, ⟨#[4, 0.25], rfl⟩⟩, consts := ⟨⟨#[3, 5], rfl⟩⟩ }

/-- A cast between floats passes its cotangent back as a cast, and one to an integer passes none. -/
private def castLoss
    (x : Pair .f32 #[2] #[2] (Tensor Γ))
    (c : Leaf .f16 #[2] (Tensor Γ))
  : Scalar Γ .f16 :=
  ((x.first.cast .f16 + (x.second.cast .i32).cast .f16) * c.leaf).sum

private def castInputs : Args (Pair .f32 #[2] #[2]) (Leaf .f16 #[2]) Values :=
  { params := ⟨⟨#[1.5, 2], rfl⟩, ⟨#[4, 0.25], rfl⟩⟩, consts := ⟨⟨#[3, -0.5], rfl⟩⟩ }

private def checkMath (device : Runtime.Device) : IO Unit := do
  let expAndRoot ← run device expAndSqrt expAndSqrtInputs
  expectClose "exp" 1e-5 expAndRoot.first (#[0, 0.25, 1, 2.25].map Float.exp)
  expectClose "sqrt" 1e-6 expAndRoot.second #[0, 0.5, 1, 1.5]
  check device "expAndSqrtFloat16" (expAndSqrt (d := .f16))
    [(⟨⟨#[0, 0.25, 1, 2.25], rfl⟩⟩, ⟨#[1, 1.2841796875, 2.71875, 9.484375], #[0, 0.5, 1, 1.5]⟩)]
  -- An integer's are those of the value as an `f32`, toward zero.
  check device "expAndSqrtInt32" expAndSqrt
    [(expAndSqrtInts, ⟨#[7, 20, 148, 22026], #[1, 1, 2, 3]⟩)]
  -- Past where an `f32` holds every whole number, and none with a root next to a whole one.
  check device "rootsOfLargeInts" roots
    [(⟨⟨#[16793700, 123456789, 1073800000, 2147483647], rfl⟩⟩, ⟨#[4098, 11111, 32768, 46340]⟩)]
  let floats := convertedInputs.leaf.toArray
  check device "converted" converted
    [(convertedInputs, {
      signed := #[0, 1, -1, 2147483647, -2147483648, 2147483647]
      unsigned := #[0, 1, 0, 3000000000, 0, 4294967295]
      bits := floats.map Float32.toBits
      back := floats })]
  check device "convertedInts" convertedInts
    [(convertedIntsInputs, {
      floats := #[-7, 0, 7, 1000], halves := #[-7, 0, 7, 1000], unsigned := #[0, 0, 7, 1000]
      bits := #[4294967289, 0, 7, 1000], saturated := #[2147483647, 0, 7, 1000] })]
  check device "halves" halves
    [(halvesInputs, {
      halves := #[0.5, -1.5, 3.25, 1000.5], bits := #[0x3800, 0xbe00, 0x4280, 0x63d1]
      back := #[0.5, -1.5, 3.25, 1000.5] })]
  check device "arithmetic" arithmetic
    [(arithmeticInputs, {
      magnitudes := #[7, 7, 9, 1], greater := #[7, 2, 9, -1], lesser := #[2, -7, -4, -4]
      -- A remainder has the sign of what is divided, as the division rounds toward zero.
      remainders := #[1, -1, 1, -1]
      mean := #[2], trailing := #[7, 7, -7, -7, 9, 9, -1, -1] })]
  check device "unsignedRemainders" unsignedRemainders [(unsignedRemaindersInputs, ⟨#[3, 3]⟩)]
  let sigmoids ← run device sigmoids ⟨⟨#[0, 20, -20], rfl⟩⟩
  expectClose "sigmoid" 1e-6 sigmoids.leaf #[0.5, 1, 0]
  let expSqrt ← run device (solve expSqrtLoss) expSqrtInputs
  expectClose "the loss of exp and sqrt" 1e-5 expSqrt.loss #[10.5]
  expectClose "the gradient of exp" 1e-5 expSqrt.grads.first #[3, 5]
  expectClose "the gradient of sqrt" 1e-6 expSqrt.grads.second #[0.25, 1]
  check device "castLoss" (solve castLoss) [(castInputs, ⟨#[15.5], #[3, -0.5], #[0, 0]⟩)]

--
-- Indexed reads and writes
--

/-- A transpose, as a gather: element (i, j) is the matrix's element (j, i). -/
private def transposedByGather (x : Leaf .i32 #[2, 3] (Tensor Γ)) : Leaf .i32 #[3, 2] (Tensor Γ) :=
  ⟨x.leaf.gather (coordinate #[3, 2] 1 * 3 + coordinate #[3, 2] 0)⟩

/-- A gather reads 0 at an index outside the tensor, and reads a view in the view's own order. -/
private def gathers (x : Pair .i32 #[2, 3] #[5] (Tensor Γ)) : Pair .i32 #[5] #[5] (Tensor Γ) :=
  ⟨x.first.gather x.second, (x.first.swapAxes 0 1).gather x.second⟩

private def gathersInputs : Pair .i32 #[2, 3] #[5] Values :=
  ⟨twoByThree.leaf, ⟨#[5, 0, 6, -1, 2], rfl⟩⟩

/-- A scatter adds up the elements that share an index, and drops one whose index is outside. -/
private def scatteredAt
    {d : DType}
    {n : Nat}
    (raw : Shape)
    (x : Args (Leaf d #[n]) (Leaf .i32 #[n]) (Tensor Γ))
  : Leaf d raw (Tensor Γ) :=
  ⟨x.params.leaf.scatterAddAt raw x.consts.leaf⟩

private def scatteredAtInputs {d : DType} : Args (Leaf d #[6]) (Leaf .i32 #[6]) Values :=
  { params := ⟨Vector.ofFn fun i => Datatype.ofFloat ((i.val + 1) * 10).toFloat⟩
    consts := ⟨⟨#[3, 0, 3, 4, -1, 1], rfl⟩⟩ }

/-- The cotangent of a gather is scattered to the elements it read. -/
private def gatherLoss
    (x : Leaf .i32 #[4] (Tensor Γ))
    (c : Pair .i32 #[5] #[5] (Tensor Γ))
  : Scalar Γ .i32 :=
  (x.leaf.gather c.first * c.second).sum

private def gatherLossInputs : Args (Leaf .i32 #[4]) (Pair .i32 #[5] #[5]) Values :=
  { params := ⟨⟨#[1, 2, 3, 4], rfl⟩⟩
    consts := ⟨⟨#[3, 0, 3, 7, 1], rfl⟩, ⟨#[1, 10, 100, 1000, 10000], rfl⟩⟩ }

/-- The cotangent of a scatter is gathered from the elements it added to. -/
private def scatterAtLoss
    (x : Leaf .i32 #[5] (Tensor Γ))
    (c : Pair .i32 #[5] #[4] (Tensor Γ))
  : Scalar Γ .i32 :=
  (x.leaf.scatterAddAt #[4] c.first * c.second).sum

private def scatterAtLossInputs : Args (Leaf .i32 #[5]) (Pair .i32 #[5] #[4]) Values :=
  { params := ⟨⟨#[1, 2, 3, 4, 5], rfl⟩⟩
    consts := ⟨⟨#[3, 0, 3, 7, 1], rfl⟩, ⟨#[1, 10, 100, 1000], rfl⟩⟩ }

/-- The sums, at each of `count` places, of the `values` whose place it is. -/
private def sumsAt {α : Type} [Add α] [OfNat α 0] (count : Nat) (values : Array α)
    (places : Array Int32) : Array α :=
  (values.zip places).foldl (init := Array.replicate count 0) fun sums (value, place) =>
    if place < 0 then sums else sums.modify place.toNatClampNeg (· + value)

private def checkIndexed (device : Runtime.Device) : IO Unit := do
  check device "transposedByGather" transposedByGather [(twoByThree, ⟨#[1, 4, 2, 5, 3, 6]⟩)]
  check device "gathers" gathers [(gathersInputs, ⟨#[6, 1, 0, 0, 3], #[6, 1, 0, 0, 2]⟩)]
  -- Each dtype, of which a kernel sums 16-bit floats as `f32`.
  for d in [DType.i32, .u32, .f32, .f16] do
    check device s!"scatteredAt {repr d}" (scatteredAt (d := d) #[2, 2])
      [(scatteredAtInputs, ⟨#[20, 60, 0, 40].map Datatype.ofFloat⟩)]
  -- Thousands of elements to each of a few sums, which a device adds in no set order. The floats
  -- are whole numbers of eighths, so that every order gives one sum.
  let places := detInt32 #[40000] 3
  let ints := detInt32 #[40000] 5
  let floats := detFloat32 #[40000] 5
  check device "manyToEachInt32" (scatteredAt #[4, 4])
    [({ params := ⟨ints⟩, consts := ⟨places⟩ }, ⟨sumsAt 16 ints.toArray places.toArray⟩)]
  check device "manyToEachFloat32" (scatteredAt #[4, 4])
    [({ params := ⟨floats⟩, consts := ⟨places⟩ }, ⟨sumsAt 16 floats.toArray places.toArray⟩)]
  check device "gatherLoss" (solve gatherLoss)
    [(gatherLossInputs, ⟨#[20414], ⟨#[10, 10000, 0, 101]⟩⟩)]
  check device "scatterAtLoss" (solve scatterAtLoss)
    [(scatterAtLossInputs, ⟨#[4052], ⟨#[1000, 1, 1000, 0, 10]⟩⟩)]

--
-- Scans, sorts and compaction
--

private def shifted (x : Leaf .i32 #[6] (Tensor Γ)) : Pair .i32 #[6] #[6] (Tensor Γ) :=
  ⟨x.leaf.shift 0 2 9, x.leaf.shift 0 7 9⟩

private structure Scans (F : DType → Shape → Type) where
  sums : F .i32 #[2, 3]
  downward : F .i32 #[2, 3]
  products : F .i32 #[2, 3]
  maxima : F .i32 #[2, 3]
  minima : F .i32 #[2, 3]
  sumsBefore : F .i32 #[2, 3]
deriving PyTree

private def scans (x : Leaf .i32 #[2, 3] (Tensor Γ)) : Scans (Tensor Γ) where
  sums := x.leaf.scan .add 1
  downward := x.leaf.scan .add 0
  products := x.leaf.scan .mul 1
  maxima := x.leaf.scan .max 1
  minima := x.leaf.scan .min 1
  sumsBefore := x.leaf.scanBefore .add 1 100

private def scansInputs : Leaf .i32 #[2, 3] Values :=
  ⟨⟨#[3, 1, 2, -4, 5, 0], rfl⟩⟩

private def prefixSums {n : Nat} (x : Leaf .i32 #[n] (Tensor Γ)) : Leaf .i32 #[n] (Tensor Γ) :=
  ⟨x.leaf.scan .add 0⟩

private def sortKeys (x : Leaf .f32 #[7] (Tensor Γ)) : Leaf .u32 #[7] (Tensor Γ) :=
  ⟨x.leaf.sortKey⟩

private def sortKeysInputs : Leaf .f32 #[7] Values :=
  ⟨⟨#[(-1.0 : Float32) / 0.0, -2.5, -0.0, 0.0, 1e-30, 1, (1.0 : Float32) / 0.0], rfl⟩⟩

/-- `take` reads whole entries along the first axis, and 0 where an index names none. -/
private def taken (x : Pair .i32 #[3, 2] #[6] (Tensor Γ)) : Pair .i32 #[2, 2, 2] #[3] (Tensor Γ) :=
  ⟨x.first.take (literal (d := .i32) (shape := #[2, 2]) ⟨#[2, 0, 5, -1], rfl⟩),
   x.second.take (literal (d := .i32) (shape := #[3]) ⟨#[5, 0, 6], rfl⟩)⟩

private def takenInputs : Pair .i32 #[3, 2] #[6] Values :=
  ⟨⟨#[1, 2, 3, 4, 5, 6], rfl⟩, six.leaf⟩

private def stacked (x : Leaf .i32 #[3] (Tensor Γ)) : Pair .i32 #[3, 2] #[2, 3] (Tensor Γ) :=
  ⟨stack #v[x.leaf, x.leaf * 10] 1, stack #v[x.leaf, x.leaf * 10] 0⟩

/-- Where the nonzero elements of each row are, as many as are asked for, and then -1. -/
private def nonzeros (mask : Leaf .i32 #[2, 5] (Tensor Γ)) : Pair .i32 #[2, 2] #[2, 4] (Tensor Γ) :=
  ⟨mask.leaf.nonzeroIndices 2, mask.leaf.nonzeroIndices 4⟩

private def nonzerosInputs : Leaf .i32 #[2, 5] Values :=
  ⟨⟨#[0, 1, 1, 0, 7, 0, 0, 0, 1, 0], rfl⟩⟩

/-- A running product's cotangent reaches each element before it, and a maximum's the greatest. -/
private def scanLoss
    (op : ReduceOp)
    (x : Leaf .i32 #[6] (Tensor Γ))
    (_ : Leaf .i32 #[] (Tensor Γ))
  : Scalar Γ .i32 :=
  (x.leaf.scan op 0).sum

private def scanLossInputs (values : Values .i32 #[6])
  : Args (Leaf .i32 #[6]) (Leaf .i32 #[]) Values :=
  { params := ⟨values⟩, consts := ⟨⟨#[0], rfl⟩⟩ }

/-- An entry taken twice gets both cotangents, and an index that names none gets none. -/
private def takeLoss
    (x : Leaf .i32 #[6] (Tensor Γ))
    (c : Pair .i32 #[4] #[4] (Tensor Γ))
  : Scalar Γ .i32 :=
  let taken : Tensor Γ .i32 #[4] := x.leaf.take c.first
  (taken * c.second).sum

private def takeLossInputs : Args (Leaf .i32 #[6]) (Pair .i32 #[4] #[4]) Values :=
  { params := ⟨⟨#[1, 2, 3, 4, 5, 6], rfl⟩⟩
    consts := ⟨⟨#[5, 0, 5, 9], rfl⟩, ⟨#[1, 10, 100, 1000], rfl⟩⟩ }

private def stackLoss
    (x : Leaf .i32 #[3] (Tensor Γ))
    (c : Leaf .i32 #[3, 2] (Tensor Γ))
  : Scalar Γ .i32 :=
  let stacked : Tensor Γ .i32 #[3, 2] := stack #v[x.leaf, x.leaf * x.leaf] 1
  (stacked * c.leaf).sum

private def stackLossInputs : Args (Leaf .i32 #[3]) (Leaf .i32 #[3, 2]) Values :=
  { params := weights3, consts := ⟨⟨#[1, 2, 1, 2, 1, 2], rfl⟩⟩ }

/-- The order that a stable sort on the host puts `keys` in. -/
private def stableOrder {α : Type} [Inhabited α] (keys : Array α) (le : α → α → Bool)
  : Array Int32 :=
  ((List.range keys.size).mergeSort fun i j => le keys[i]! keys[j]!).toArray.map (·.toInt32)

private def floatOrder {n : Nat} (x : Leaf .f32 #[n] (Tensor Γ)) : Leaf .i32 #[n] (Tensor Γ) :=
  ⟨argsort x.leaf.sortKey⟩

private def wordOrder {n : Nat} (keys : Leaf .u32 #[n] (Tensor Γ)) : Leaf .i32 #[n] (Tensor Γ) :=
  ⟨argsort keys.leaf⟩

private def checkScans (device : Runtime.Device) : IO Unit := do
  check device "shifted" shifted [(six, ⟨#[9, 9, 10, 20, 30, 40], #[9, 9, 9, 9, 9, 9]⟩)]
  check device "scans" scans
    [(scansInputs, {
      sums := #[3, 4, 6, -4, 1, 1], downward := #[3, 1, 2, -1, 6, 2]
      products := #[3, 3, 6, -4, -20, 0], maxima := #[3, 3, 3, -4, 5, 5]
      minima := #[3, 1, 1, -4, -4, -4], sumsBefore := #[100, 103, 104, 100, 96, 101] })]
  -- A scan of `n` elements is their running fold, whether `n` and its halves are odd or even.
  for n in List.range 14 ++ [64, 1000] do
    let values := detInt32 #[n] n
    let sums := values.toArray.foldl (fun sums x => sums.push (sums.back?.getD 0 + x)) #[]
    check device s!"prefixSums of {n}" prefixSums [(⟨values⟩, ⟨sums⟩)]
  -- Keys rise as the floats do, from -∞ to ∞, and that of -0 is below that of 0.
  let keys := (← run device sortKeys sortKeysInputs).leaf
  expect "sort keys rise" ((keys.zip (keys.extract 1)).all fun (low, high) => low < high)
  check device "taken" taken [(takenInputs, ⟨#[5, 6, 1, 2, 0, 0, 0, 0], #[60, 10, 0]⟩)]
  check device "stacked" stacked [(weights3, ⟨#[1, 10, 2, 20, 3, 30], #[1, 2, 3, 10, 20, 30]⟩)]
  check device "nonzeros" nonzeros
    [(nonzerosInputs, ⟨#[1, 2, 3, -1], #[1, 2, 4, -1, 3, -1, -1, -1]⟩)]
  check device "productsLoss" (solve (scanLoss .mul))
    [(scanLossInputs ⟨#[1, 2, 3, 4, 5, 6], rfl⟩, ⟨#[873], ⟨#[873, 436, 290, 216, 168, 120]⟩⟩)]
  check device "maximaLoss" (solve (scanLoss .max))
    [(scanLossInputs ⟨#[3, 1, 5, 2, 4, 0], rfl⟩, ⟨#[26], ⟨#[2, 0, 4, 0, 0, 0]⟩⟩)]
  check device "takeLoss" (solve takeLoss) [(takeLossInputs, ⟨#[616], ⟨#[10, 0, 0, 0, 0, 101]⟩⟩)]
  check device "stackLoss" (solve stackLoss) [(stackLossInputs, ⟨#[34], ⟨#[5, 9, 13]⟩⟩)]
  -- Floats, many of them equal, and words whose every digit differs.
  for n in [1, 5, 40, 1000] do
    let floats := detFloat32 #[n] n
    check device s!"floatOrder of {n}" floatOrder
      [(⟨floats⟩, ⟨stableOrder floats.toArray (· ≤ ·)⟩)]
  let words : Values .u32 #[300] := Vector.ofFn fun i => (i.val * 2654435761).toUInt32
  check device "wordOrder" wordOrder [(⟨words⟩, ⟨stableOrder words.toArray (· ≤ ·)⟩)]

--
-- Images
--

private def convolved (x : Leaf .i32 #[2, 3] (Tensor Γ)) : Pair .i32 #[2, 3] #[2, 3] (Tensor Γ) :=
  ⟨x.leaf.convolve 1 #[1, 10, 100], x.leaf.convolve 0 #[1, 10, 100]⟩

private def convolveLoss
    (x : Leaf .i32 #[6] (Tensor Γ))
    (c : Leaf .i32 #[6] (Tensor Γ))
  : Scalar Γ .i32 :=
  (x.leaf.convolve 0 #[1, 10, 100] * c.leaf).sum

private def convolveLossInputs : Args (Leaf .i32 #[6]) (Leaf .i32 #[6]) Values :=
  { params := six, consts := ⟨⟨#[1, 0, 0, 0, 0, 1], rfl⟩⟩ }

private def similarity
    {height width : Nat}
    (x : Pair .f32 #[height, width, 1] #[height, width, 1] (Tensor Γ))
  : Leaf .f32 #[] (Tensor Γ) :=
  ⟨ssim x.first x.second⟩

/--
The mean structural similarity of two images of one channel, by its definition: around each pixel,
a loop over the 11 by 11 pixels there, of which those past an edge count as 0.
-/
private def similarityOnHost
    {height width : Nat}
    (a b : Values .f32 #[height, width, 1])
  : Float :=
  let offsets := (List.range 11).map fun i => (i : Int) - 5
  let bell (offset : Int) := Float.exp (-(Float.ofInt (offset * offset)) / 4.5)
  let total := (offsets.map bell).foldl (· + ·) 0
  let pixel (image : Values .f32 #[height, width, 1]) (y x : Int) : Float :=
    if 0 ≤ y && y < height && 0 ≤ x && x < width then
      image.toArray[y.toNat * width + x.toNat]!.toFloat
    else 0
  let blurred (value : Int → Int → Float) (y x : Int) : Float :=
    (offsets.flatMap fun dy => offsets.map fun dx =>
      bell dy * bell dx / (total * total) * value (y + dy) (x + dx)).foldl (· + ·) 0
  let around (y x : Int) : Float :=
    let meanA := blurred (pixel a) y x
    let meanB := blurred (pixel b) y x
    let varianceA := blurred (fun y x => pixel a y x * pixel a y x) y x - meanA * meanA
    let varianceB := blurred (fun y x => pixel b y x * pixel b y x) y x - meanB * meanB
    let covariance := blurred (fun y x => pixel a y x * pixel b y x) y x - meanA * meanB
    (2 * meanA * meanB + 0.0001) / (meanA * meanA + meanB * meanB + 0.0001) *
      ((2 * covariance + 0.0009) / (varianceA + varianceB + 0.0009))
  let pixels := (List.range height).flatMap fun y => (List.range width).map fun x => around y x
  pixels.foldl (· + ·) 0 / pixels.length.toFloat

private def speckled (seed : Nat) : Values .f32 #[12, 12, 1] :=
  Vector.ofFn fun i => (((i.val * 7919 + seed) % 101).toFloat / 100).toFloat32

private def checkImages (device : Runtime.Device) : IO Unit := do
  -- Each element is itself ten times over, the one before it once and the one after it a hundred
  -- times, where there is one.
  check device "convolved" convolved
    [(twoByThree, ⟨#[210, 321, 32, 540, 654, 65], #[410, 520, 630, 41, 52, 63]⟩)]
  check device "convolveLoss" (solve convolveLoss)
    [(convolveLossInputs, ⟨#[2750], ⟨#[10, 100, 0, 0, 1, 10]⟩⟩)]
  -- What the definition gives: of one pixel, all of whose surroundings are past an edge, and of
  -- many.
  let one : Values .f32 #[1, 1, 1] := ⟨#[1], rfl⟩
  let half : Values .f32 #[1, 1, 1] := ⟨#[0.5], rfl⟩
  let ofOnePixel ← run device similarity ⟨one, half⟩
  expectClose "the similarity of one pixel" 1e-5 ofOnePixel.leaf #[similarityOnHost one half]
  let ofMany ← run device similarity ⟨speckled 0, speckled 50⟩
  let onHost := similarityOnHost (speckled 0) (speckled 50)
  expectClose "the similarity of many pixels" 1e-5 ofMany.leaf #[onHost]
  expect "unlike images are not similar" (onHost < 0.5)
  -- An image is as similar to itself as any two can be, and the measure does not tell its operands
  -- apart.
  let ofItself ← run device similarity ⟨speckled 0, speckled 0⟩
  expectClose "the similarity of an image to itself" 1e-5 ofItself.leaf #[1]
  let swapped ← run device similarity ⟨speckled 50, speckled 0⟩
  expectClose "the similarity of the two swapped" 1e-6 swapped.leaf (ofMany.leaf.map (·.toFloat))

--
-- Kernels
--

/--
A reduction and a diagonal of one product: the reduction's kernel adds the diagonal in its
epilogue, so the product stays a buffer and does not move into the reduction's body.
-/
private def rowSumsPlusDiagonal
    (x : Leaf .i32 #[2, 2] (Tensor Γ))
  : Leaf .i32 #[2] (Tensor Γ) :=
  let squares := x.leaf * x.leaf
  let sums : Tensor Γ Int32 #[2] :=
    (by simp [Shape.eraseAxis_eq] : Shape.eraseAxis #[2, 2] 1 = #[2]) ▸ (squares.reduce .add 1)
  let diagonal : Tensor Γ Int32 #[2] :=
    onDiagonal squares
  ⟨sums + diagonal⟩

private def twoByTwo : Leaf .i32 #[2, 2] Values :=
  ⟨⟨#[1, 2, 3, 4], rfl⟩⟩

private structure Eight (shape : Shape) (F : DType → Shape → Type) where
  a : F .i32 shape
  b : F .i32 shape
  c : F .i32 shape
  e : F .i32 shape
  f : F .i32 shape
  g : F .i32 shape
  h : F .i32 shape
  i : F .i32 shape
deriving PyTree

private structure EightAnd (shape extra : Shape) (F : DType → Shape → Type) where
  inputs : Eight shape F
  sum : F .i32 shape
  reduced : F .i32 extra
deriving PyTree

private def eights (shape : Shape) : Eight shape Values :=
  let leaf (value : Int32) : Values .i32 shape := Vector.replicate shape.numel value
  { a := leaf 1, b := leaf 2, c := leaf 3, e := leaf 4, f := leaf 5, g := leaf 6, h := leaf 7,
    i := leaf 8 }

/--
Nine buffers for one chain of sums: eight inputs, all still read after it, and the sum. A kernel
binds eight at most, so the chain is two kernels.
-/
private def sumOfEight
    (x : Eight #[4] (Tensor Γ))
  : EightAnd #[4] #[4] (Tensor Γ) :=
  let sum := ((((((x.a + x.b) + x.c) + x.e) + x.f) + x.g) + x.h) + x.i
  { inputs := x, sum, reduced := sum }

/--
A reduction of a product whose operands something else reads too: only the product moves into its
body, which loads the operands from the kernel that sums them on.
-/
private def cutByReduction
    (x : Eight #[2, 2] (Tensor Γ))
  : EightAnd #[2, 2] #[2] (Tensor Γ) :=
  let left := x.a + x.b
  let right := x.c + x.e
  let reduced : Tensor Γ Int32 #[2] :=
    (by simp [Shape.eraseAxis_eq] : Shape.eraseAxis #[2, 2] 1 = #[2]) ▸
      ((left * right).reduce .add 1)
  let sum := (((left + right) + x.f) + x.g) + x.h
  { inputs := x, sum, reduced }

private structure Hub (F : DType → Shape → Type) where
  small : F .i32 #[2]
  wide : F .i32 #[2, 3]
  wider : F .i32 #[2, 4]
deriving PyTree

/--
Two values over each of three spaces, where fusing the small pair keeps both others apart: its
second value reads the first of each other pair, whose second reads the first small one.
-/
private def hub (x : Hub (Tensor Γ)) : Hub (Tensor Γ) :=
  let across {n : Nat} (t : Tensor Γ .i32 #[2]) : Tensor Γ .i32 #[2, n] :=
    (by simp [Shape.insertAxis] : Shape.insertAxis #[2] 1 n = #[2, n]) ▸ t.insertBroadcast 1 n
  let small := x.small * x.small
  let wide := x.wide * x.wide
  let wider := x.wider * x.wider
  { small := small + picked wide 1 0 + picked wider 1 0
    wide := wide + across small
    wider := wider + across small }

private def hubInputs : Hub Values :=
  ⟨⟨#[1, 2], rfl⟩, ⟨#[1, 2, 3, 4, 5, 6], rfl⟩, ⟨#[1, 2, 3, 4, 5, 6, 7, 8], rfl⟩⟩

private def checkKernels (device : Runtime.Device) : IO Unit := do
  let unchanged {shape : Shape} : Eight shape Elements :=
    PyTree.map (fun _ _ values => values.toArray) (eights shape)
  check device "rowSumsPlusDiagonal" rowSumsPlusDiagonal [(twoByTwo, ⟨#[6, 41]⟩)]
  check device "sumOfEight" sumOfEight
    [(eights _, { inputs := unchanged, sum := #[36, 36, 36, 36], reduced := #[36, 36, 36, 36] })]
  check device "cutByReduction" cutByReduction
    [(eights _, { inputs := unchanged, sum := #[28, 28, 28, 28], reduced := #[42, 42] })]
  check device "hub" hub
    [(hubInputs, ⟨#[3, 45], #[2, 5, 10, 20, 29, 40], #[2, 5, 10, 17, 29, 40, 53, 68]⟩)]

--
-- Optimizers
--

private structure Quadratic (d : DType) (F : DType → Shape → Type) where
  weight : F d #[2]
deriving PyTree

private def quadraticLoss
    {d : DType}
    (params target : Quadratic d (Tensor Γ))
  : Scalar Γ d :=
  sumSquaredError params.weight target.weight

private def quadraticInputs
    {d : DType}
    [OfScientific d.Host]
    [Neg d.Host]
    {State : (DType → Shape → Type) → Type}
    (state : State Values)
  : StepInputs (Quadratic d) (Quadratic d) State Values :=
  { params := ⟨⟨#[3.0, -1.0], rfl⟩⟩, state, batch := ⟨⟨#[1.0, 1.0], rfl⟩⟩ }

private def sgdStep
    {d : DType}
    (rate : Scalar Γ .f32)
    (inputs : StepInputs (Quadratic d) (Quadratic d) NoState (Tensor Γ))
  : StepOutputs d (Quadratic d) NoState (Tensor Γ) :=
  (sgd rate).step quadraticLoss inputs

private def momentumStep
    {d : DType}
    (rate : Scalar Γ .f32)
    (decay : Float)
    (inputs : StepInputs (Quadratic d) (Quadratic d) (MomentumState (Quadratic d)) (Tensor Γ))
  : (StepOutputs d (Quadratic d) (MomentumState (Quadratic d)) (Tensor Γ)) :=
  (momentum rate decay).step quadraticLoss inputs

private structure AdamStep (F : DType → Shape → Type) where
  params : Leaf .f32 #[3] F
  state : AdamState (Leaf .f32 #[3]) F
deriving PyTree

private def adamOptimizer : Optimizer Γ (Leaf .f32 #[3]) (AdamState (Leaf .f32 #[3])) :=
  adam ⟨0.1⟩

private def adamStep (inputs : AdamStep (Tensor Γ)) : AdamStep (Tensor Γ) :=
  let grads : Leaf .f32 #[3] (Tensor Γ) := ⟨literal ⟨#[5, -0.01, 1e-8], rfl⟩⟩
  let (params, state) := adamOptimizer.update inputs.params grads inputs.state
  { params, state }

private def firstAdamStep (params : Leaf .f32 #[3] (Tensor Γ)) : AdamStep (Tensor Γ) :=
  adamStep { params, state := adamOptimizer.init }

private def checkOptimizers (device : Runtime.Device) : IO Unit := do
  -- One definition of a training step, staged and run at two dtypes.
  check device "sgdStep" (sgdStep (d := .f32) 0.25)
    [(quadraticInputs {}, { loss := #[8], params := ⟨#[2, 0]⟩, state := {} })]
  check device "sgdStepFloat16" (sgdStep (d := .f16) 0.25)
    [(quadraticInputs {}, { loss := #[8], params := ⟨#[2, 0]⟩, state := {} })]
  check device "momentumStep" (momentumStep (d := .f32) 0.25 0.5)
    [(quadraticInputs { velocity := ⟨⟨#[2, 0], rfl⟩⟩ },
      { loss := #[8], params := ⟨#[1.75, 0]⟩, state := ⟨⟨#[5, -4]⟩⟩ })]
  check device "momentumStepFloat16" (momentumStep (d := .f16) 0.25 0.5)
    [(quadraticInputs { velocity := ⟨⟨#[2, 0], rfl⟩⟩ },
      { loss := #[8], params := ⟨#[1.75, 0]⟩, state := ⟨⟨#[5, -4]⟩⟩ })]
  check device "momentum's first state" (I := NoState) (O := MomentumState (Quadratic .f32))
    (fun _ => (momentum 0.25 0.5).init) [({}, ⟨⟨#[0, 0]⟩⟩)]
  -- Adam's first step moves each parameter by its rate against the sign of its gradient, however
  -- large that is, unless it is as small as epsilon: then by half of its rate.
  let ones : Leaf .f32 #[3] Values := ⟨⟨#[1, 1, 1], rfl⟩⟩
  let first ← run device firstAdamStep ones
  expectClose "adam's first parameters" 1e-5 first.params.leaf #[0.9, 1.1, 0.95]
  expectClose "adam's first mean" 1e-7 first.state.mean.leaf #[0.5, -0.001, 0]
  expectClose "adam's first mean square" 1e-8 first.state.meanSquare.leaf #[0.025, 1e-7, 0]
  expectClose "adam's first biases" 1e-7 (first.state.meanBias ++ first.state.squareBias)
    #[0.9, 0.999]
  let next ← run device adamStep
    { params := ones
      state := { mean := ones, meanSquare := ones, meanBias := #v[0.9], squareBias := #v[0.999] } }
  expectClose "adam's next parameters" 1e-5 next.params.leaf #[0.967444, 0.978835, 0.978811]
  expectClose "adam's next mean" 1e-6 next.state.mean.leaf #[1.4, 0.899, 0.9]
  expectClose "adam's next mean square" 1e-6 next.state.meanSquare.leaf #[1.024, 0.999, 0.999]
  expectClose "adam's next biases" 1e-6 (next.state.meanBias ++ next.state.squareBias)
    #[0.81, 0.998001]

--
-- Loops
--

section

variable [Loops Γ]

/-- A count of type `i32` beside a value of type `d`. -/
private structure Countdown (d : DType) (shape : Shape) (F : DType → Shape → Type) where
  left : F .i32 #[]
  value : F d shape
deriving PyTree

/-- `left` times `value`: zeros, with `value` added once for each unit of `left`. -/
private def addTimes
    {d : DType}
    {shape : Shape}
    (inputs : Countdown d shape (Tensor Γ))
  : Countdown d shape (Tensor Γ) :=
  let zeros := fill (d := d) shape Datatype.zero
  while_ ({ left := inputs.left, value := zeros } : Countdown d shape (Tensor Γ)) (·.left)
    fun state => { left := state.left - 1, value := state.value + inputs.value }

private def countdown {d : DType} {shape : Shape} (left : Int32) (value : Values d shape)
  : Countdown d shape Values :=
  ⟨⟨#[left], rfl⟩, value⟩

private def addTimesInputs
    {d : DType}
    [OfNat d.Host 1]
    [OfNat d.Host 2]
    [OfNat d.Host 3]
    (left : Int32)
  : Countdown d #[3] Values :=
  ⟨⟨#[left], rfl⟩, ⟨#[1, 2, 3], rfl⟩⟩

/--
`left` rounds, each of which scatters `value` and what the round before it left, the first and the
last of them to one place: a kernel clears what it scatters into every time round.
-/
private def scatterTimes {d : DType} (inputs : Countdown d #[3] (Tensor Γ))
  : Countdown d #[3] (Tensor Γ) :=
  while_ inputs (·.left) fun state =>
    { left := state.left - 1
      value := (state.value + inputs.value).scatterAddAt #[3] (coordinate #[3] 0 % 2) }

/--
What a loop's body computes without its state is bound once, before the loop: here the doubled
value and the literals, which leaves the two ops that read the state, and the branch between them
and the end of the loop.
-/
private def invariantInBody
    (inputs : Countdown .i32 #[3] (Tensor Γ))
  : Countdown .i32 #[3] (Tensor Γ) :=
  while_ inputs (·.left) fun state =>
    { left := state.left - 1
      value := state.value + (inputs.value + inputs.value) }

#guard (graphOf invariantInBody).map (·.opsInside) == some 3

/--
How many times `value` halves before it is 1 or less: the condition compares floats into an
integer mask.
-/
private def halvings
    {d : DType}
    (inputs : Leaf d #[] (Tensor Γ))
  : Leaf .i32 #[] (Tensor Γ) :=
  let start : Countdown d #[] (Tensor Γ) :=
    { left := 0, value := inputs.leaf }
  let last := while_ start
    (fun state => Tensor.lt 1 state.value)
    (fun state =>
      { left := state.left + 1, value := state.value / 2 })
  ⟨last.left⟩

private structure Tally (d : DType) (F : DType → Shape → Type) where
  left : F d #[]
  total : F d #[]
deriving PyTree

/-- `first * second`, counted by a loop over `second` inside a loop over `first`. -/
private def countCells
    (inputs : Pair .i32 #[] #[] (Tensor Γ))
  : Leaf .i32 #[] (Tensor Γ) :=
  let start : Tally .i32 (Tensor Γ) := { left := inputs.first, total := 0 }
  let rows := while_ start (·.left) fun row =>
    let start : Tally .i32 (Tensor (_ :: Γ)) := { left := inputs.second, total := row.total }
    let cells := while_ start (·.left) fun cell =>
      { left := cell.left - 1, total := cell.total + 1 }
    { left := row.left - 1, total := cells.total }
  ⟨rows.total⟩

private def cells (first second : Int32) : Pair .i32 #[] #[] Values :=
  ⟨⟨#[first], rfl⟩, ⟨#[second], rfl⟩⟩

private structure Fibonacci (d : DType) (F : DType → Shape → Type) where
  current : F d #[]
  next : F d #[]
  left : F d #[]
deriving PyTree

/-- The Fibonacci number at `leaf`. Each iteration moves `next` to `current`, so no buffer
keeps its role from one iteration to the next. -/
private def fibonacci
    (inputs : Leaf .i32 #[] (Tensor Γ))
  : Leaf .i32 #[] (Tensor Γ) :=
  let start : Fibonacci .i32 (Tensor Γ) :=
    { current := 0, next := 1, left := inputs.leaf }
  let last := while_ start
    (fun fib => fib.left)
    (fun fib =>
      { current := fib.next, next := fib.current + fib.next, left := fib.left - 1 })
  ⟨last.current⟩

/-- `value` transposed once for each unit of `left`: the next state is a view of this one. -/
private def transposeTimes
    (inputs : Countdown .i32 #[2, 2] (Tensor Γ))
  : Leaf .i32 #[2, 2] (Tensor Γ) :=
  let last := while_ inputs
    (fun state => state.left)
    (fun state =>
      let flipped : Tensor _ Int32 #[2, 2] :=
        (by decide : Shape.swapAxes #[2, 2] 0 1 = #[2, 2]) ▸ (state.value.swapAxes 0 1)
      { left := state.left - 1, value := flipped })
  ⟨last.value⟩

private def transposeInputs (left : Int32) : Countdown .i32 #[2, 2] Values :=
  ⟨⟨#[left], rfl⟩, ⟨#[1, 2, 3, 4], rfl⟩⟩

/--
Values from before a loop outlive it or every iteration of it, whatever buffers its own values
reuse: `limit` is read by the condition, `doubled` by the body, and `tripled` only afterwards.
-/
private def loopInvariants
    (inputs : Countdown .i32 #[3] (Tensor Γ))
  : Leaf .i32 #[3] (Tensor Γ) :=
  let doubled := inputs.value + inputs.value
  let tripled := doubled + inputs.value
  let limit := inputs.left + inputs.left
  let start : Countdown .i32 #[3] (Tensor Γ) :=
    { left := 0, value := inputs.value }
  let last := while_ start
    (fun state => state.left.lt limit)
    (fun state =>
      let sum := state.value + doubled
      let twice := sum + sum
      { left := state.left + 1, value := twice - sum })
  ⟨last.value + tripled⟩

/-- An inner loop reads a value from before the outer loop, and one from the outer iteration. -/
private def nestedInvariants
    (inputs : Countdown .i32 #[3] (Tensor Γ))
  : Leaf .i32 #[3] (Tensor Γ) :=
  let doubled := inputs.value + inputs.value
  let rows := while_ inputs
    (fun row => row.left)
    (fun row =>
      let shifted := row.value + doubled
      let start : Countdown .i32 #[3] (Tensor (_ :: Γ)) :=
        { left := inputs.left, value := row.value }
      let cells := while_ start
        (fun cell => cell.left)
        (fun cell =>
          let sum := cell.value + shifted
          { left := cell.left - 1, value := sum + doubled })
      { left := row.left - 1, value := cells.value - shifted })
  ⟨rows.value⟩

/-- Each innermost iteration adds the counter of the loop around it: 4 × 3 × (0 + 1). -/
private def nestedCounters
    (inputs : Leaf .i32 #[] (Tensor Γ))
  : Leaf .i32 #[] (Tensor Γ) :=
  ⟨for_ 4 inputs.leaf fun _ total =>
    for_ 2 total fun middle total => for_ 3 total fun _ total => total + middle⟩

/--
The second variable of the inner loop's state starts as the outer loop's counter, but nothing reads
it. Without it the inner loop is the same in every round, so it runs once, before the outer one.
-/
private def unreadCounter
    (inputs : Countdown .i32 #[] (Tensor Γ))
  : Leaf .i32 #[] (Tensor Γ) :=
  let { left, value } := inputs
  ⟨for_ left value fun round sum =>
    let start : Scalar (_ :: Γ) .i32 × Scalar (_ :: Γ) .i32 := (value, round)
    let (doubled, _) := for_ 3 start fun _ (doubled, unread) => (doubled + doubled, unread + 1)
    sum + doubled⟩

-- The inner loop with its flag, branch, count and doubling, and the literal 3.
#guard (graphOf unreadCounter).map (·.lazies) == some [6]

/-- An inner loop reads `step` as it stops: it is computed once, however often that is. -/
private def invariantAtStop
    (inputs : Countdown .f32 #[] (Tensor Γ))
  : Leaf .f32 #[] (Tensor Γ) :=
  let step := inputs.value.exp
  ⟨for_ inputs.left (0 : Scalar Γ .f32) fun _ total => loop total fun sum =>
    branch (sum.lt 10) (.recur (sum + 1)) (.break (sum + step))⟩

/-- Two loops, one after the other, that each double `value` in the scope of their own body. -/
private def writtenInTwoLoops
    (inputs : Countdown .i32 #[3] (Tensor Γ))
  : Leaf .i32 #[3] (Tensor Γ) :=
  let { left, value } := inputs
  let double {Δ : Context} (x : Tensor Δ .i32 #[3]) : Tensor Δ .i32 #[3] := x + x
  let sum := for_ left value fun _ sum => sum + double (value : Tensor (_ :: Γ) .i32 #[3])
  ⟨for_ left sum fun _ sum => sum - double (value : Tensor (_ :: Γ) .i32 #[3])⟩

#guard (graphOf writtenInTwoLoops).map (·.lazies) == some [1]

private structure Twins (d : DType) (F : DType → Shape → Type) where
  left : F d #[]
  first : F d #[3]
  second : F d #[3]
deriving PyTree

/-- One value starts two variables of a loop's state, and one value is the next of both. -/
private def sharedState
    (inputs : Countdown .i32 #[3] (Tensor Γ))
  : Pair .i32 #[3] #[3] (Tensor Γ) :=
  let start := inputs.value + inputs.value
  let start : Twins .i32 (Tensor Γ) := { left := inputs.left, first := start, second := start }
  let last := while_ start
    (fun twins => twins.left)
    (fun twins =>
      let sum := twins.first + twins.second
      { left := twins.left - 1, first := sum, second := sum })
  ⟨last.first, last.second⟩

private def twins (left : Int32) : Twins .i32 Values :=
  ⟨⟨#[left], rfl⟩, ⟨#[1, 2, 3], rfl⟩, ⟨#[10, 20, 30], rfl⟩⟩

/-- Two loops in a row: the second starts from the first's state, and `sum` outlives both. -/
private def loopsInARow
    (inputs : Twins .i32 (Tensor Γ))
  : Pair .i32 #[3] #[3] (Tensor Γ) :=
  let sum := inputs.first + inputs.second
  let once := while_ { inputs with first := sum }
    (fun state => state.left)
    (fun state =>
      { state with left := state.left - 1, first := state.first + state.second })
  let twice := while_ { once with left := inputs.left, second := once.first }
    (fun state => state.left)
    (fun state =>
      let sum := state.first + state.second
      { left := state.left - 1, first := sum, second := state.first })
  ⟨twice.first + sum, twice.second⟩

/-- The next state comes from outside the loop: a value from before it, and a literal. -/
private def resetState
    (inputs : Twins .i32 (Tensor Γ))
  : Twins .i32 (Tensor Γ) :=
  let doubled := inputs.first + inputs.first
  let sevens := fill (d := Int32) #[3] 7
  while_ inputs
    (fun state => state.left)
    (fun state => { left := state.left - 1, first := doubled, second := sevens })

private structure Counted (d : DType) (F : DType → Shape → Type) where
  seen : F d #[]
  count : F d #[]
  value : F d #[3]
deriving PyTree

/-- The condition is a comparison of what the body counted, and not a variable of the state. -/
private def countUntil
    (inputs : Countdown .i32 #[3] (Tensor Γ))
  : Leaf .i32 #[3] (Tensor Γ) :=
  let start : Counted .i32 (Tensor Γ) := { seen := 0, count := 0, value := inputs.value }
  let last := while_ start
    (fun state => (state.seen + 1).lt inputs.left)
    (fun state =>
      let count := state.count + 1
      { seen := count, count, value := state.value + inputs.value })
  ⟨last.value⟩

private structure Rows (d : DType) (F : DType → Shape → Type) where
  left : F d #[]
  matrix : F d #[3, 3]
  sums : F d #[3]
deriving PyTree

/-- A reduction's kernel updates a variable of the state, and the next matrix views this one. -/
private def sumRows
    (inputs : Rows .i32 (Tensor Γ))
  : Pair .i32 #[3] #[3, 3] (Tensor Γ) :=
  let last := while_ inputs
    (fun state => state.left)
    (fun state =>
      let rowSums : Tensor _ Int32 #[3] :=
        (by simp [Shape.eraseAxis_eq] : Shape.eraseAxis #[3, 3] 1 = #[3]) ▸
          (state.matrix.reduce .add 1)
      let flipped : Tensor _ Int32 #[3, 3] :=
        (by decide : Shape.swapAxes #[3, 3] 0 1 = #[3, 3]) ▸ (state.matrix.swapAxes 0 1)
      let spread : Tensor _ Int32 #[3, 3] := state.sums.broadcast #[3]
      { left := state.left - 1, matrix := flipped + spread,
             sums := rowSums + state.sums })
  ⟨last.sums, last.matrix⟩

private def rows (left : Int32) : Rows .i32 Values :=
  ⟨⟨#[left], rfl⟩, ⟨#[1, 2, 3, 4, 5, 6, 7, 8, 9], rfl⟩, ⟨#[1, 0, -1], rfl⟩⟩

/-- A loop nothing reads is no part of the graph, even one that would never stop. -/
private def unusedEndlessLoop
    (inputs : Pair .i32 #[2, 2] #[2] (Tensor Γ))
  : Leaf .i32 #[2, 2] (Tensor Γ) :=
  let _ := while_ (1 : Scalar Γ .i32) id id
  ⟨reluBias inputs⟩

/-- How many times `first` doubles before it reaches `second`. -/
private def doublingsBelow
    (inputs : Pair .i32 #[] #[] (Tensor Γ))
  : Leaf .i32 #[] (Tensor Γ) :=
  let (count, _) := loop ((0 : Scalar Γ .i32), inputs.first) fun (count, value) =>
    branch (value.lt inputs.second) (.recur (count + 1, value + value)) (.break (count, value))
  ⟨count⟩

/-- `first * second` as in `countCells`, with the inner loop in an arm of the outer one's body. -/
private def countCellsInArm
    (inputs : Pair .i32 #[] #[] (Tensor Γ))
  : Leaf .i32 #[] (Tensor Γ) :=
  let (_, total) := loop (inputs.first, (0 : Scalar Γ .i32)) fun (row, total) =>
    let counted := for_ inputs.second total fun _ total => total + 1
    branch row (.recur (row - 1, counted)) (.break (row, total))
  ⟨total⟩

/--
`value` added once for each unit of `left` from 3 up. Below 3 the next state is without it: a
branch that makes a state, inside a branch that says whether to go round.
-/
private def addTimesFromThree
    (inputs : Countdown .i32 #[3] (Tensor Γ))
  : Countdown .i32 #[3] (Tensor Γ) :=
  let zeros := fill (d := Int32) #[3] 0
  loop ({ left := inputs.left, value := zeros } : Countdown .i32 #[3] (Tensor Γ)) fun state =>
    let left := state.left - 1
    branch state.left
      (.recur (branch (state.left.lt 3)
        { state with left }
        { left, value := state.value + inputs.value }))
      (.break state)

private def checkLoops (device : Runtime.Device) : IO Unit := do
  check device "addTimesInt32" (addTimes (d := .i32))
    [ (addTimesInputs 4, ⟨#[0], #[4, 8, 12]⟩), (addTimesInputs 0, ⟨#[0], #[0, 0, 0]⟩)
    , (addTimesInputs 1, ⟨#[0], #[1, 2, 3]⟩) ]
  check device "addTimesUInt32" (addTimes (d := .u32))
    [(addTimesInputs 3, ⟨#[0], #[3, 6, 9]⟩), (addTimesInputs 0, ⟨#[0], #[0, 0, 0]⟩)]
  check device "addTimesFloat32" (addTimes (d := .f32)) [(addTimesInputs 3, ⟨#[0], #[3, 6, 9]⟩)]
  check device "addTimesFloat16" (addTimes (d := .f16)) [(addTimesInputs 2, ⟨#[0], #[2, 4, 6]⟩)]
  check device "scatterTimesInt32" (scatterTimes (d := .i32))
    [ (addTimesInputs 5, ⟨#[0], #[24, 12, 0]⟩), (addTimesInputs 0, ⟨#[0], #[1, 2, 3]⟩)
    , (addTimesInputs 2, ⟨#[0], #[12, 6, 0]⟩) ]
  check device "scatterTimesFloat32" (scatterTimes (d := .f32))
    [(addTimesInputs 3, ⟨#[0], #[16, 8, 0]⟩)]
  check device "invariantInBody" invariantInBody [(addTimesInputs 2, ⟨#[0], #[5, 10, 15]⟩)]
  -- No comparison with a NaN holds, so a loop on one stops at once.
  check device "halvingsFloat32" (halvings (d := .f32))
    [(⟨⟨#[10], rfl⟩⟩, ⟨#[4]⟩), (⟨⟨#[0.5], rfl⟩⟩, ⟨#[0]⟩), (⟨⟨#[0.0 / 0.0], rfl⟩⟩, ⟨#[0]⟩)]
  check device "halvingsFloat16" (halvings (d := .f16)) [(⟨⟨#[10], rfl⟩⟩, ⟨#[4]⟩)]
  check device "countCells" countCells
    [(cells 3 4, ⟨#[12]⟩), (cells 0 4, ⟨#[0]⟩), (cells 3 0, ⟨#[0]⟩), (cells 5 5, ⟨#[25]⟩)]
  check device "fibonacci" fibonacci
    [(⟨⟨#[10], rfl⟩⟩, ⟨#[55]⟩), (⟨⟨#[0], rfl⟩⟩, ⟨#[0]⟩), (⟨⟨#[1], rfl⟩⟩, ⟨#[1]⟩)]
  check device "transposeTimes" transposeTimes
    [ (transposeInputs 3, ⟨#[1, 3, 2, 4]⟩), (transposeInputs 2, ⟨#[1, 2, 3, 4]⟩)
    , (transposeInputs 0, ⟨#[1, 2, 3, 4]⟩) ]
  check device "loopInvariants" loopInvariants
    [ (addTimesInputs 2, ⟨#[12, 24, 36]⟩), (addTimesInputs 0, ⟨#[4, 8, 12]⟩)
    , (addTimesInputs 5, ⟨#[24, 48, 72]⟩) ]
  check device "nestedInvariants" nestedInvariants
    [ (addTimesInputs 2, ⟨#[22, 44, 66]⟩), (addTimesInputs 0, ⟨#[1, 2, 3]⟩)
    , (addTimesInputs 4, ⟨#[1446, 2892, 4338]⟩) ]
  check device "nestedCounters" nestedCounters [(⟨⟨#[0], rfl⟩⟩, ⟨#[12]⟩), (⟨⟨#[5], rfl⟩⟩, ⟨#[17]⟩)]
  check device "unreadCounter" unreadCounter [(countdown 2 #v[1], ⟨#[17]⟩)]
  check device "invariantAtStop" invariantAtStop
    [(⟨⟨#[3], rfl⟩, ⟨#[0], rfl⟩⟩, ⟨#[13]⟩), (⟨⟨#[0], rfl⟩, ⟨#[0], rfl⟩⟩, ⟨#[0]⟩)]
  check device "writtenInTwoLoops" writtenInTwoLoops [(addTimesInputs 2, ⟨#[1, 2, 3]⟩)]
  check device "sharedState" sharedState
    [ (addTimesInputs 3, ⟨#[16, 32, 48], #[16, 32, 48]⟩)
    , (addTimesInputs 0, ⟨#[2, 4, 6], #[2, 4, 6]⟩) ]
  check device "loopsInARow" loopsInARow
    [ (twins 1, ⟨#[53, 106, 159], #[21, 42, 63]⟩), (twins 0, ⟨#[22, 44, 66], #[11, 22, 33]⟩)
    , (twins 4, ⟨#[419, 838, 1257], #[255, 510, 765]⟩) ]
  check device "resetState" resetState
    [(twins 2, ⟨#[0], #[2, 4, 6], #[7, 7, 7]⟩), (twins 0, ⟨#[0], #[1, 2, 3], #[10, 20, 30]⟩)]
  check device "countUntil" countUntil
    [ (addTimesInputs 3, ⟨#[3, 6, 9]⟩), (addTimesInputs 0, ⟨#[1, 2, 3]⟩)
    , (addTimesInputs 1, ⟨#[1, 2, 3]⟩) ]
  check device "sumRows" sumRows
    [ (rows 1, ⟨#[7, 15, 23], #[2, 4, 6, 3, 5, 7, 4, 6, 8]⟩)
    , (rows 0, ⟨#[1, 0, -1], #[1, 2, 3, 4, 5, 6, 7, 8, 9]⟩)
    , (rows 4, ⟨#[196, 240, 284], #[101, 127, 153, 114, 140, 166, 127, 153, 179]⟩) ]
  check device "unusedEndlessLoop" unusedEndlessLoop [(reluBiasInputs, ⟨#[0, 0, 1, 2]⟩)]
  check device "doublingsBelow" doublingsBelow
    [(cells 1 10, ⟨#[4]⟩), (cells 10 10, ⟨#[0]⟩), (cells 3 1000, ⟨#[9]⟩)]
  check device "countCellsInArm" countCellsInArm
    [(cells 3 4, ⟨#[12]⟩), (cells 0 4, ⟨#[0]⟩), (cells 3 0, ⟨#[0]⟩)]
  check device "addTimesFromThree" addTimesFromThree
    [(addTimesInputs 5, ⟨#[0], #[3, 6, 9]⟩), (addTimesInputs 2, ⟨#[0], #[0, 0, 0]⟩)]

end

--
-- Branches
--

/-- The square of `value` where `left` is nonzero, and its double where it is zero. -/
private def squareOrDouble
    {d : DType}
    (inputs : Countdown d #[3] (Tensor Γ))
  : Leaf d #[3] (Tensor Γ) :=
  branch inputs.left ⟨inputs.value * inputs.value⟩ ⟨inputs.value + inputs.value⟩

/--
A sum that passes through a loop that stops at once, and is then read by a reduction and by a
product: the reduction leaves the sum's kernel to write it for the product.
-/
private def passedThrough [Loops Γ]
    (inputs : Pair .i32 #[2] #[2] (Tensor Γ))
  : Pair .i32 (Shape.eraseAxis #[2] 0) #[2] (Tensor Γ) :=
  let sum := inputs.first + inputs.second
  let passed := loop sum fun state => .break state
  ⟨passed.reduce .add 0, passed * passed⟩

private def passedThroughInputs : Pair .i32 #[2] #[2] Values :=
  ⟨⟨#[1, 2], rfl⟩, ⟨#[3, 4], rfl⟩⟩

-- Each arm computes its own value, inside the branch.
#guard (graphOf (O := Leaf .i32 #[3]) (squareOrDouble (d := .i32))).map (·.opsInside) == some 2

/-- The steps `start` takes down to zero: about four billion from below it. -/
private def stepsDown [Loops Γ] (start : Scalar Γ .i32) : Scalar Γ .i32 :=
  let (_, steps) := loop (start, (0 : Scalar Γ .i32)) fun (left, steps) =>
    branch left (.recur (left - 1, steps + 1)) (.break (left, steps))
  steps

/--
The steps `leaf` takes down to zero where it is above zero, and zero elsewhere: a `leaf` below zero
never starts the loop, wherever it is written.
-/
private def stepsToZero [Loops Γ]
    (inputs : Leaf .i32 #[] (Tensor Γ))
  : Leaf .i32 #[] (Tensor Γ) :=
  let steps := stepsDown inputs.leaf
  ⟨branch (Tensor.lt 0 inputs.leaf) steps 0⟩

/-- `stepsToZero`, three times over: the arm is in a loop, and reads one from outside both. -/
private def stepsInLoop [Loops Γ]
    (inputs : Leaf .i32 #[] (Tensor Γ))
  : Leaf .i32 #[] (Tensor Γ) :=
  ⟨for_ 3 (0 : Scalar Γ .i32) fun _ total =>
    branch (Tensor.lt 0 inputs.leaf) (total + stepsDown inputs.leaf) (total - 1)⟩

/--
Of three values from outside a branch, both arms read `double`, one arm and what follows the branch
read `square`, and one arm alone reads `negated`.
-/
private def sharedByArms
    (inputs : Countdown .i32 #[3] (Tensor Γ))
  : Leaf .i32 #[3] (Tensor Γ) :=
  let double := inputs.value + inputs.value
  let square := inputs.value * inputs.value
  let negated := -inputs.value
  ⟨branch inputs.left (double * square) (double - negated) + square⟩

-- Each op is computed once: `negated` and what each arm makes of the three are inside the branch.
#guard (graphOf sharedByArms).map (fun graph => (graph.ops, graph.opsInside)) == some (7, 3)

/-- An arm that adds one to what it reads from outside, as the loops outside do to a counter. -/
private def countersFromOutside [Loops Γ]
    (inputs : Leaf .i32 #[] (Tensor Γ))
  : Leaf .i32 #[] (Tensor Γ) :=
  let counted := nestedCounters inputs
  ⟨branch (Tensor.lt 0 inputs.leaf) ((inputs.leaf + 1) * counted.leaf) 0⟩

/-- A branch inside a branch, inside arithmetic, and around a loop. -/
private def mixedBranches [Loops Γ]
    (inputs : Pair .i32 #[] #[] (Tensor Γ))
  : Leaf .i32 #[] (Tensor Γ) :=
  let { first, second } := inputs
  ⟨2 * branch first (branch (first.lt second) (stepsDown second) (first - second)) 7 + 1⟩

/--
`second` counted down in the arms of two branches, one of them in a loop: once where either arm is
taken, however often, and not at all where neither is.
-/
private def countedOnDemand [Loops Γ]
    (inputs : Pair .i32 #[] #[] (Tensor Γ))
  : Leaf .i32 #[] (Tensor Γ) :=
  let steps := stepsDown inputs.second
  let total := for_ 3 (0 : Scalar Γ .i32) fun count total =>
    branch (count.lt inputs.first) (total + steps) total
  ⟨branch (Tensor.lt 1 inputs.first) (total * steps) total⟩

/--
Of two values that arms read, `fourth` is made of `square`, which an arm reads that never reads
`fourth`: each is a lazy value of its own, and one of them reads the other.
-/
private def lazyOfLazy
    (inputs : Countdown .i32 #[2] (Tensor Γ))
  : Leaf .i32 #[2] (Tensor Γ) :=
  let { left, value } := inputs
  let square := value * value
  let fourth := square * square
  let first := branch (left.lt 1) square 0
  let second := branch (Tensor.lt 1 left) (square + fourth) 0
  ⟨first + second + branch (Tensor.lt 2 left) fourth 0⟩

#guard (graphOf lazyOfLazy).map (·.lazies) == some [1, 1]

/--
The same three arms need `square` and `less`, but `cube`, which only two of them need, reads the one
and is not in reach of the other: so those two are not one lazy value.
-/
private def readBetweenLazies
    (inputs : Countdown .i32 #[2] (Tensor Γ))
  : Leaf .i32 #[2] (Tensor Γ) :=
  let { left, value } := inputs
  let square := value * value
  let cube := square * value
  let less := value - 1
  let first := branch left (cube + less) 0
  let second := branch (left.lt 2) (cube - less) 0
  ⟨first + second + branch (Tensor.lt 1 left) (square + less) 0⟩

#guard (graphOf readBetweenLazies).map (·.lazies) == some [1, 1, 1]

/--
Two values that each round makes of the last round's two, or not, as `left` says: a round's are lazy
together, as the next one needs both or neither, and each round adds as much to the graph.
-/
private def guardedRounds
    (rounds : Nat)
    (inputs : Countdown .i32 #[] (Tensor Γ))
  : Leaf .i32 #[] (Tensor Γ) :=
  let start := (inputs.value, inputs.value * inputs.value)
  let (first, second) := (List.range rounds).foldl (init := start) fun (first, second) round =>
    let flag := Tensor.lt (Scalar.lit (Int32.ofNat round)) inputs.left
    (branch flag (first + second) 1, branch flag (second - first) 2)
  ⟨first + second⟩

#guard (graphOf (guardedRounds 8)).map (·.ops) == some 50
#guard (graphOf (guardedRounds 16)).map (·.ops) == some 98

/--
`product` is made once the lazy `fourth` is passed by, and is still to be read when an arm needs
that: so neither is made in a buffer of the other's.
-/
private def liveAcrossLazy
    (inputs : Countdown .i32 #[2, 2] (Tensor Γ))
  : Leaf .i32 #[2, 2] (Tensor Γ) :=
  let { left, value } := inputs
  let square := matmul value value
  let fourth := matmul square square
  let first := branch left fourth 0
  let second := branch (left.lt 2) (first - fourth) first
  let product := matmul (matmul value (value + value)) value
  ⟨second + product⟩

/--
`c` times the sum of squares of `w` where `flag` is nonzero, and `c * (c + c)` where it is zero:
only the first arm reads `w`, so its gradient is zero after the second.
-/
private def branchLoss
    (params : Leaf .i32 #[3] (Tensor Γ))
    (consts : Pair .i32 #[] #[] (Tensor Γ))
  : Scalar Γ Int32 :=
  let square := (params.leaf * params.leaf).sum
  branch consts.first square (consts.second + consts.second) * consts.second

private def branchLossArgs (flag : Int32)
  : Args (Leaf .i32 #[3]) (Pair .i32 #[] #[]) Values :=
  { params := ⟨⟨#[1, 2, 3], rfl⟩⟩, consts := cells flag 2 }

/-- `mlpLoss` where a flag is nonzero, and 7 where it is zero. -/
private def armLoss
    (params : Mlp .i32 (Tensor Γ))
    (consts : Args (Leaf .i32 #[]) (Leaf .i32 #[2, 1]) (Tensor Γ))
  : Scalar Γ .i32 :=
  branch consts.params.leaf (mlpLoss params consts.consts) 7

-- What the loss's arm and its gradient's arm both read is one lazy value.
#guard (graphOf (solve armLoss)).map (·.lazies.length) == some 1

private def armLossArgs (flag : Int32)
  : Args (Mlp .i32) (Args (Leaf .i32 #[]) (Leaf .i32 #[2, 1])) Values where
  params := mlpInputs.params
  consts := { params := ⟨⟨#[flag], rfl⟩⟩, consts := mlpInputs.consts }

private def noMlpGrads : Mlp .i32 Elements where
  x := #[0, 0, 0, 0]
  wEnc := #[0, 0, 0, 0]
  bEnc := #[0, 0]
  wProj := #[0, 0, 0, 0]
  wOut := #[0, 0]
  bOut := #[0]

private def checkBranches (device : Runtime.Device) : IO Unit := do
  check device "squareOrDouble" (squareOrDouble (d := .i32))
    [(addTimesInputs 1, ⟨#[1, 4, 9]⟩), (addTimesInputs 0, ⟨#[2, 4, 6]⟩)]
  check device "squareOrDoubleFloat16" (squareOrDouble (d := .f16))
    [(addTimesInputs 1, ⟨#[1, 4, 9]⟩), (addTimesInputs 0, ⟨#[2, 4, 6]⟩)]
  check device "passedThrough" passedThrough [(passedThroughInputs, ⟨#[10], #[16, 36]⟩)]
  check device "stepsToZero" stepsToZero [(⟨⟨#[3], rfl⟩⟩, ⟨#[3]⟩), (⟨⟨#[-5], rfl⟩⟩, ⟨#[0]⟩)]
  check device "stepsInLoop" stepsInLoop [(⟨⟨#[3], rfl⟩⟩, ⟨#[9]⟩), (⟨⟨#[-5], rfl⟩⟩, ⟨#[-3]⟩)]
  check device "sharedByArms" sharedByArms
    [(addTimesInputs 1, ⟨#[3, 20, 63]⟩), (addTimesInputs 0, ⟨#[4, 10, 18]⟩)]
  check device "countersFromOutside" countersFromOutside
    [(⟨⟨#[5], rfl⟩⟩, ⟨#[102]⟩), (⟨⟨#[0], rfl⟩⟩, ⟨#[0]⟩)]
  check device "countedOnDemand" countedOnDemand
    [(cells 0 (-5), ⟨#[0]⟩), (cells 1 4, ⟨#[4]⟩), (cells 2 4, ⟨#[32]⟩), (cells 9 4, ⟨#[48]⟩)]
  check device "lazyOfLazy" lazyOfLazy
    [ (countdown 0 #v[2, 3], ⟨#[4, 9]⟩), (countdown 1 #v[2, 3], ⟨#[0, 0]⟩)
    , (countdown 2 #v[2, 3], ⟨#[20, 90]⟩), (countdown 3 #v[2, 3], ⟨#[36, 171]⟩) ]
  check device "readBetweenLazies" readBetweenLazies
    [ (countdown 0 #v[2, 3], ⟨#[7, 25]⟩), (countdown 1 #v[2, 3], ⟨#[16, 54]⟩)
    , (countdown 2 #v[2, 3], ⟨#[14, 40]⟩) ]
  check device "guardedRounds" (guardedRounds 4)
    [(countdown 4 #v[3], ⟨#[-48]⟩), (countdown 3 #v[3], ⟨#[3]⟩), (countdown 0 #v[3], ⟨#[3]⟩)]
  check device "liveAcrossLazy" liveAcrossLazy
    [ (countdown 0 #v[1, 1, 0, 1], ⟨#[1, 2, 0, 1]⟩), (countdown 1 #v[1, 1, 0, 1], ⟨#[2, 6, 0, 2]⟩)
    , (countdown 2 #v[1, 1, 0, 1], ⟨#[3, 10, 0, 3]⟩) ]
  check device "mixedBranches" mixedBranches
    [(cells 0 5, ⟨#[15]⟩), (cells 2 9, ⟨#[19]⟩), (cells 9 2, ⟨#[15]⟩), (cells 4 4, ⟨#[1]⟩)]
  check device "branchLoss" (solve branchLoss)
    [(branchLossArgs 1, ⟨#[28], ⟨#[4, 8, 12]⟩⟩), (branchLossArgs 0, ⟨#[8], ⟨#[0, 0, 0]⟩⟩)]
  check device "armLoss" (solve armLoss)
    [(armLossArgs 1, ⟨#[10], mlpGrads⟩), (armLossArgs 0, ⟨#[7], noMlpGrads⟩)]

--
-- Loops and gradients
--

/-- A loss cannot loop: nothing would bound how many steps its gradient goes back through. -/
private def loopedLoss [Loops Γ]
    (x : Leaf .i32 #[] (Tensor Γ))
    (times : Leaf .i32 #[] (Tensor Γ))
  : Scalar Γ Int32 :=
  for_ times.leaf x.leaf fun _ value => value + value

#guard_msgs (drop all) in
#check_failure fun x times : Leaf .i32 #[] (Tensor Γ) => valueAndGrad loopedLoss x times

/-- What a loop made can still be part of a loss's batch. -/
private def lossOfLooped [Loops Γ]
    (args : Args (Leaf .i32 #[]) (Leaf .i32 #[]) (Tensor Γ))
  : Solution .i32 (Leaf .i32 #[]) (Tensor Γ) :=
  let scale : Leaf .i32 #[] (Tensor Γ) := ⟨loopedLoss args.consts args.consts⟩
  let (loss, grads) := valueAndGrad (fun x scale => x.leaf * x.leaf * scale.leaf) args.params scale
  { loss, grads }

/-- `value` squared once for each unit of `left`, `bound` times at most. -/
private def squareAtMost
    (bound : Nat)
    (inputs : Countdown .i32 #[] (Tensor Γ))
  : Countdown .i32 #[] (Tensor Γ) :=
  whileAtMost bound inputs (·.left) fun state =>
    { left := state.left - 1, value := state.value * state.value }

private def squareAtMostInputs (left : Int32) : Countdown .i32 #[] Values :=
  ⟨⟨#[left], rfl⟩, ⟨#[3], rfl⟩⟩

-- Each iteration is a branch, whose arm has two ops, and all of them share the literal 1.
#guard (graphOf (squareAtMost 1)).map (·.ops) == some 4
#guard (graphOf (squareAtMost 8)).map (·.ops) == some 25

private def squareLoss
    (x times : Leaf .i32 #[] (Tensor Γ))
  : Scalar Γ Int32 :=
  (squareAtMost 3 { left := times.leaf, value := x.leaf }).value

private def squareLossArgs (times : Int32) : Args (Leaf .i32 #[]) (Leaf .i32 #[]) Values :=
  { params := ⟨⟨#[3], rfl⟩⟩, consts := ⟨⟨#[times], rfl⟩⟩ }

private def checkLoopGradients (device : Runtime.Device) : IO Unit := do
  check device "lossOfLooped" lossOfLooped
    [({ params := ⟨⟨#[3], rfl⟩⟩, consts := ⟨⟨#[2], rfl⟩⟩ }, ⟨#[72], ⟨#[48]⟩⟩)]
  -- The loop stops at its condition or at its bound, whichever it comes to first.
  check device "squareAtMost" (squareAtMost 3)
    [ (squareAtMostInputs 0, ⟨#[0], #[3]⟩), (squareAtMostInputs 2, ⟨#[0], #[81]⟩)
    , (squareAtMostInputs 5, ⟨#[2], #[6561]⟩) ]
  check device "squareAtMostNever" (squareAtMost 0) [(squareAtMostInputs 5, ⟨#[5], #[3]⟩)]
  -- `3 ^ n` and its derivative `n * 3 ^ (n - 1)`, where `n` is 2 to the iterations that ran.
  check device "squareLoss" (solve squareLoss)
    [ (squareLossArgs 0, ⟨#[3], ⟨#[1]⟩⟩), (squareLossArgs 2, ⟨#[81], ⟨#[108]⟩⟩)
    , (squareLossArgs 5, ⟨#[6561], ⟨#[17496]⟩⟩) ]

--
-- Training loops
--

private def momentumTrain [Loops Γ]
    {d : DType}
    (rate : Scalar Γ .f32)
    (decay : Float)
    (inputs : TrainInputs (Quadratic d) (Quadratic d) (MomentumState (Quadratic d)) (Tensor Γ))
  : (StepOutputs d (Quadratic d) (MomentumState (Quadratic d)) (Tensor Γ)) :=
  Optimizer.train (momentum rate.within decay) quadraticLoss inputs

/--
Expect of `Optimizer.train`, loaded once and run for each count of steps, what that many runs of
`Optimizer.step` give, each on the buffers that the last one made.
-/
private def checkTraining
    {d : DType}
    {P B State : (DType → Shape → Type) → Type}
    [PyTree P]
    [PyTree B]
    [PyTree State]
    (device : Runtime.Device)
    (label : String)
    (optimizer : {Γ : Context} → Optimizer Γ P State)
    (loss : Loss P B d)
    (inputs : StepInputs P B State Values)
  : IO Unit := do
  checkWellFormed label (← IO.ofExcept (Program.stage (Optimizer.train optimizer loss)))
  let train ← device.compile (Optimizer.train optimizer loss)
  let step ← device.compile (optimizer.step loss)
  let { params, state, batch } ← put device inputs
  let start : StepOutputs d P State Buffer :=
    { loss := ← device.upload (Vector.replicate _ Datatype.zero), params, state }
  for steps in [0, 1, 5] do
    let trained ← train { params, state, batch, steps := ← device.upload #v[steps.toInt32] }
    let stepped ← (List.range steps).foldlM (init := start) fun now _ =>
      step { params := now.params, state := now.state, batch }
    expectSame s!"{label} for {steps} steps" (← read trained) (← read stepped)

private def checkTrainingLoops (device : Runtime.Device) : IO Unit := do
  checkTraining device "momentumTrain" (momentum 0.25 0.5) (quadraticLoss (d := .f32))
    (quadraticInputs { velocity := ⟨⟨#[2, 0], rfl⟩⟩ })
  checkTraining device "momentumTrainFloat16" (momentum 0.25 0.5) (quadraticLoss (d := .f16))
    (quadraticInputs { velocity := ⟨⟨#[2, 0], rfl⟩⟩ })
  checkTraining device "mlpTrain" (sgd 1) mlpLoss
    { params := mlpInputs.params, state := {}, batch := mlpInputs.consts }

--
-- Plans
--

/-- The steps of `program` that run a kernel. -/
private def kernelSteps
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    (program : Program I O)
  : Array (Step (PyTree.Pos I)) :=
  program.steps.filter fun step => step matches .elementwise .. || step matches .reduce ..

private def checkFusionCounts : IO Unit := do
  let copied ← IO.ofExcept (Program.stage viewsOfSlicedState)
  unless (kernelSteps copied).size == 2 do
    throw (.userError "viewsOfSlicedState: the state is copied more than once")
  -- matmul + bias + relu: one kernel.
  let prog ← IO.ofExcept (Program.stage (O := Leaf .i32 #[2, 2])
    fun (args : Args (Mlp .i32) (Leaf .i32 #[2, 1]) (Tensor _)) =>
      let bEnc : Tensor _ Int32 #[2, 2] := args.params.bEnc.broadcast #[2]
      ⟨(matmul args.params.x args.params.wEnc + bEnc).relu⟩)
  unless (kernelSteps prog).size == 1 do
    throw (.userError s!"expected matmul+bias+relu in 1 kernel, got {(kernelSteps prog).size}")
  let mlpProg ← IO.ofExcept (Program.stage (solve mlpLoss))
  IO.println s!"Fusion: matmul+bias+relu in 1 kernel, mlpGrad in {(kernelSteps mlpProg).size}"
  -- Two values over one space come from one kernel that writes both.
  let pair ← IO.ofExcept (Program.stage (O := Pair .i32 #[2, 2] #[2, 2])
    fun (args : Pair .i32 #[2, 2] #[2, 2] (Tensor _)) =>
      let sum := args.first + args.second
      ⟨sum, sum * sum⟩)
  let kernels := kernelSteps pair
  unless kernels.size == 1 && (kernels.flatMap (·.made)).size == 2 do
    throw (.userError s!"expected one kernel to write a sum and its square")
  -- Two values over one space that only read the same buffers come from a kernel each.
  let siblings ← IO.ofExcept (Program.stage (O := Pair .i32 #[2, 2] #[2, 2])
    fun (args : Pair .i32 #[2, 2] #[2, 2] (Tensor _)) =>
      ⟨args.first + args.second, args.first - args.second⟩)
  unless (kernelSteps siblings).size == 2 do
    throw (.userError s!"expected a sum and a difference in 2 kernels")
  -- A matmul reads its operand through a view that broadcasts it, so the operand's kernel does not
  -- go into the matmul's, which would compute each element of it once for each output column.
  let layers ← IO.ofExcept (Program.stage (O := Leaf .i32 #[2, 2])
    fun (args : Args (Mlp .i32) (Leaf .i32 #[2, 1]) (Tensor _)) =>
      ⟨matmul (args.params.x + args.params.wEnc).relu args.params.wProj⟩)
  unless (kernelSteps layers).size == 2 do
    throw (.userError
      s!"expected an activation and a matmul in 2 kernels, got {(kernelSteps layers).size}")
  -- An axis of one element steps nowhere: a column picked and broadcast back is its buffer.
  let column ← IO.ofExcept (Program.stage (O := Leaf .i32 #[3, 1])
    fun (x : Leaf .i32 #[3, 1] (Tensor _)) =>
      let flat : Tensor _ Int32 #[3] := picked x.leaf 1 0
      have back : Shape.insertAxis #[3] 1 1 = #[3, 1] := by simp [Shape.insertAxis]
      ⟨back ▸ flat.insertBroadcast 1 1⟩)
  unless (Plan.ofProgram column).kernels.isEmpty do
    throw (.userError "expected a column picked and broadcast back to need no copy")
  -- The pairs over more elements fuse first, and the small pair, which would block both, does not.
  let spaces ← IO.ofExcept (Program.stage hub)
  unless (kernelSteps spaces).size == 4 do
    throw (.userError s!"expected the hub in 4 kernels, got {(kernelSteps spaces).size}")
  -- The reduction loads the two sums it multiplies, not the four inputs they are made of.
  let cut ← IO.ofExcept (Program.stage cutByReduction)
  let reductions := (kernelSteps cut).filter (· matches .reduce ..)
  unless reductions.map (·.loadBuffers.size) == #[2] do
    throw (.userError s!"expected one reduction, which loads two sums")

/--
What static reuse gives a training loop: an iteration copies no buffer, and the plan has fewer
buffers than the program has values.
-/
private def checkLoopReuse : IO Unit := do
  let program ← IO.ofExcept (Program.stage (momentumTrain (d := .f32) 0.25 0.5))
  let plan := Plan.ofProgram program
  let some test := plan.ops.findIdx? (· matches .jumpIfZero ..)
    | throw (.userError "training loop: no condition")
  let some back := plan.ops.findIdx? fun
      | .jump target => target ≤ test
      | _ => false
    | throw (.userError "training loop: no jump back")
  let iteration := plan.ops.extract test back
  if iteration.any (· matches .copy ..) then
    throw (.userError "training loop: an iteration copies a buffer")
  let values := program.buffers.size
  unless plan.buffers.size < values do
    throw (.userError s!"training loop: {plan.buffers.size} buffers for {values} values")
  IO.println (s!"Reuse: training loop has {plan.buffers.size} buffers for {values} values, " ++
    s!"and {iteration.size - 1} dispatches and no copy an iteration")

/--
A branch and a loop that each make two values, of which nothing reads the second. The first arm's
would take a loop of billions of steps.
-/
private def halfRead [Loops Γ]
    (inputs : Countdown .i32 #[2] (Tensor Γ))
  : Leaf .i32 #[2] (Tensor Γ) :=
  let { left, value } := inputs
  let (used, _) := branch left (value + value, stepsDown (-left)) (value - 1, left)
  let (used, _) := for_ left (used, value) fun _ (used, unused) => (used + used, unused * unused)
  ⟨used⟩

-- The branch, an op in each arm, the loop, its flag, branch, count and sum, and the literals 0, 1.
#guard (graphOf halfRead).map (·.ops) == some 10

/-- Literals picked by a mask, whose buffer is the only one the kernel loads. -/
private def pickFloats (mask : Leaf .i32 #[4] (Tensor Γ)) : Leaf .f32 #[4] (Tensor Γ) :=
  ⟨Tensor.select mask.leaf 1.5 (-2.5)⟩

private def pickUnsigned (mask : Leaf .i32 #[4] (Tensor Γ)) : Leaf .u32 #[4] (Tensor Γ) :=
  ⟨Tensor.select mask.leaf 3 7⟩

private def maskInputs : Leaf .i32 #[4] Values :=
  ⟨⟨#[1, 0, 0, -1], rfl⟩⟩

private structure Funnel (F : DType → Shape → Type) where
  x : F .i32 #[2, 1]
  toTwo : F .i32 #[1, 2]
  toFour : F .i32 #[2, 4]
  toEight : F .i32 #[4, 8]
  toThree : F .i32 #[8, 3]
  toOne : F .i32 #[3, 1]
deriving PyTree

/-- Layers that widen and then narrow, so that no two of their values are one size. -/
private def funnel (layers : Funnel (Tensor Γ)) : Leaf .i32 #[2, 1] (Tensor Γ) :=
  let two := (matmul layers.x layers.toTwo).relu
  let four := (matmul two layers.toFour).relu
  let eight := (matmul four layers.toEight).relu
  let three := (matmul eight layers.toThree).relu
  ⟨matmul three layers.toOne⟩

private def funnelInputs : Funnel Values where
  x := ⟨#[1, -2], rfl⟩
  toTwo := Vector.replicate _ 1
  toFour := Vector.replicate _ 1
  toEight := Vector.replicate _ 1
  toThree := Vector.replicate _ 1
  toOne := Vector.replicate _ 1

private structure Flagged (F : DType → Shape → Type) where
  flag : F .i32 #[]
  matrix : F .i32 #[2, 2]
deriving PyTree

/--
An arm whose result is made once its larger input is dead, from a value of the result's size:
the slot it takes is the one the branch's result is read from.
-/
private def armPastItsInput (inputs : Flagged (Tensor Γ)) : Leaf .i32 #[2] (Tensor Γ) :=
  let rows {m n : Nat} (t : Tensor Γ .i32 #[m, n]) (operator : ReduceOp) : Tensor Γ .i32 #[m] :=
    (by simp [Shape.eraseAxis_eq] : Shape.eraseAxis #[m, n] 1 = #[m]) ▸ t.reduce operator 1
  let repeated : Tensor Γ .i32 #[2, 2] := (rows inputs.matrix .add).broadcast #[2]
  branch inputs.flag
    ⟨rows repeated .max⟩
    ⟨(by simp [Shape.eraseAxis_eq] : Shape.eraseAxis #[2, 2] 0 = #[2]) ▸
      inputs.matrix.reduce .add 0⟩

private def flagged (flag : Int32) : Flagged Values :=
  ⟨⟨#[flag], rfl⟩, ⟨#[1, 2, 3, 4], rfl⟩⟩

/--
A sum of `f16`s that a scatter makes and one kernel reads both in place and across: it cannot take
over the slot of the wider words that the scatter added up in.
-/
private def symmetricHalves (x : Args (Leaf .f16 #[4]) (Leaf .i32 #[4]) (Tensor Γ))
  : Leaf .f16 #[2, 2] (Tensor Γ) :=
  let sums := x.params.leaf.scatterAddAt #[2, 2] x.consts.leaf
  ⟨sums + ((by decide : Shape.swapAxes #[2, 2] 0 1 = #[2, 2]) ▸ sums.swapAxes 0 1)⟩

/--
What sharing slots across sizes and dtypes gives. A value takes a dead slot of another size, which
grows if it must: the funnel's five values need two buffers besides its six inputs. A kernel
updates a dying operand of another dtype in place: a mask over the float it compares, and a float
or an unsigned integer over the mask that picks it.
-/
private def checkSlotSharing : IO Unit := do
  let buffersOf {I O : (DType → Shape → Type) → Type} [PyTree I] [PyTree O]
      (f : I (Tensor (ProgramScope I)) → O (Tensor (ProgramScope I))) : IO Nat := do
    pure (Plan.ofProgram (← IO.ofExcept (Program.stage f))).buffers.size
  let counts :=
    [ ("funnel", ← buffersOf funnel, 8)
    , ("lessThanFloat32", ← buffersOf (lessThan (d := Float32)), 2)
    , ("pickFloats", ← buffersOf pickFloats, 1)
    , ("pickUnsigned", ← buffersOf pickUnsigned, 1) ]
  for (label, buffers, expected) in counts do
    unless buffers == expected do
      throw (.userError s!"{label}: {buffers} buffers, expected {expected}")
  -- What a jump assigns to a parameter is in a slot of its own size, which the parameter takes.
  let arms := Plan.ofProgram (← IO.ofExcept (Program.stage armPastItsInput))
  if arms.ops.any (· matches .copy ..) then
    throw (.userError "armPastItsInput: a jump out of an arm copies its result")

private def checkPlans (device : Runtime.Device) : IO Unit := do
  checkFusionCounts
  checkLoopReuse
  checkSlotSharing
  check device "halfRead" halfRead
    [(countdown 2 #v[1, 3], ⟨#[8, 24]⟩), (countdown 0 #v[1, 3], ⟨#[0, 2]⟩)]
  check device "pickFloats" pickFloats [(maskInputs, ⟨#[1.5, -2.5, -2.5, 1.5]⟩)]
  check device "pickUnsigned" pickUnsigned [(maskInputs, ⟨#[3, 7, 7, 3]⟩)]
  check device "symmetricHalves" symmetricHalves
    [({ params := ⟨⟨#[1, 2, 3, 4], rfl⟩⟩, consts := ⟨⟨#[0, 1, 2, 3], rfl⟩⟩ }, ⟨#[2, 5, 5, 8]⟩)]
  check device "funnel" funnel [(funnelInputs, ⟨#[192, 0]⟩)]
  check device "armPastItsInput" armPastItsInput [(flagged 1, ⟨#[7, 7]⟩), (flagged 0, ⟨#[4, 6]⟩)]

--
-- Large matmuls
--

private def matmulBiasReluShape
    {d : DType}
    {m k n : Nat}
    (inputs : Args (Pair d #[m, k] #[k, n]) (Leaf d #[n]) (Tensor Γ))
  : Leaf d #[m, n] (Tensor Γ) :=
  let bias : Tensor Γ d #[m, n] := inputs.consts.leaf.broadcast #[m]
  ⟨(matmul inputs.params.first inputs.params.second + bias).relu⟩

private def transposedMatmuls
    {d : DType}
    {m k n : Nat}
    (inputs : Pair d #[k, m] #[n, k] (Tensor Γ))
  : Leaf d #[m, n] (Tensor Γ) :=
  -- Exercises col-major A^T @ B^T tile loads on both operands.
  let aT : Tensor Γ d #[m, k] := swapAxes2D k m ▸ inputs.first.swapAxes 0 1
  let bT : Tensor Γ d #[k, n] := swapAxes2D n k ▸ inputs.second.swapAxes 0 1
  ⟨matmul aT bT⟩

private def bmatmul4D
    {d : DType}
    {b0 b1 m k n : Nat}
    (inputs : Pair d (#[b0, b1] ++ #[m, k]) (#[b0, b1] ++ #[k, n]) (Tensor Γ))
  : Leaf d (#[b0, b1] ++ #[m, n]) (Tensor Γ) :=
  ⟨bmatmul (batch := #[b0, b1]) inputs.first inputs.second⟩

private def broadcastBatchMatmul
    {d : DType}
    {b m k n : Nat}
    (inputs : Pair d (#[b] ++ #[m, k]) #[k, n] (Tensor Γ))
  : Leaf d (#[b] ++ #[m, n]) (Tensor Γ) :=
  let wBcast : Tensor Γ d (#[b] ++ #[k, n]) := inputs.second.broadcast #[b]
  ⟨bmatmul (batch := #[b]) inputs.first wBcast⟩

private def aliasedMatmul
    {d : DType}
    {n : Nat}
    (x : Leaf d #[n, n] (Tensor Γ))
  : Leaf d #[n, n] (Tensor Γ) :=
  ⟨matmul x.leaf x.leaf⟩

private def mediumMatmulLoss
    (params : Pair .i32 #[19, 23] #[23, 17] (Tensor Γ))
    (c : Leaf .i32 #[19, 17] (Tensor Γ))
  : Scalar Γ Int32 :=
  (matmul params.first params.second * c.leaf).sum

private def middleAxisReduce
    (x : Leaf .i32 #[5, 11, 7] (Tensor Γ))
  : Leaf .i32 (Shape.eraseAxis #[7, 11, 5] 1) (Tensor Γ) :=
  let swapped : Tensor Γ Int32 #[7, 11, 5] :=
    (by decide : Shape.swapAxes #[5, 11, 7] 0 2 = #[7, 11, 5]) ▸ x.leaf.swapAxes 0 2
  ⟨swapped.reduce .add 1⟩

/-- The `m` by `n` product of `a` and `b`, by its definition. -/
private def productOnHost {α : Type} [Inhabited α] [Add α] [Mul α] [OfNat α 0]
    (m k n : Nat) (a b : Array α) : Array α :=
  (Array.range (m * n)).map fun i =>
    (List.range k).foldl (fun sum j => sum + a[i / n * k + j]! * b[j * n + i % n]!) 0

/-- The transpose of the `m` by `n` matrix `a`. -/
private def transposeOnHost {α : Type} [Inhabited α] (m n : Nat) (a : Array α) : Array α :=
  (Array.range (n * m)).map fun i => a[i % m * n + i / m]!

private def biasReluOnHost {α : Type} [Inhabited α] [Add α] [Max α] [OfNat α 0]
    (bias rows : Array α) : Array α :=
  rows.mapIdx fun i x => max 0 (x + bias[i % bias.size]!)

/-- Matmuls with odd sizes, transposes, batches, aliasing, fused epilogues and backward passes. -/
private def checkMatmuls (device : Runtime.Device) : IO Unit := do
  for (m, k, n) in [(13, 19, 11), (45, 37, 51), (70, 49, 67)] do
    let (a, b) := (detInt32 #[m, k] m, detInt32 #[k, n] n)
    check device s!"matmulInt32 of {m}, {k}, {n}" matmulLeaf
      [(⟨a, b⟩, ⟨productOnHost m k n a.toArray b.toArray⟩)]
  -- The floats are whole numbers of eighths, so that every order of adding gives one sum.
  let (a, b) := (detFloat32 #[70, 49] 8, detFloat32 #[49, 67] 9)
  check device "matmulFloat32 of 70, 49, 67" matmulLeaf
    [(⟨a, b⟩, ⟨productOnHost 70 49 67 a.toArray b.toArray⟩)]
  let (a, b, bias) := (detInt32 #[32, 64] 3, detInt32 #[64, 10] 4, detInt32 #[10] 5)
  check device "matmulBiasReluInt32" matmulBiasReluShape
    [({ params := ⟨a, b⟩, consts := ⟨bias⟩ },
      ⟨biasReluOnHost bias.toArray (productOnHost 32 64 10 a.toArray b.toArray)⟩)]
  let (a, b, bias) := (detFloat32 #[32, 196] 10, detFloat32 #[196, 64] 11, detFloat32 #[64] 12)
  check device "matmulBiasReluFloat32" matmulBiasReluShape
    [({ params := ⟨a, b⟩, consts := ⟨bias⟩ },
      ⟨biasReluOnHost bias.toArray (productOnHost 32 196 64 a.toArray b.toArray)⟩)]
  let (a, b) := (detInt32 #[35, 21] 13, detInt32 #[19, 35] 14)
  check device "transposedMatmuls" transposedMatmuls
    [(⟨a, b⟩, ⟨transposeOnHost 19 21 (productOnHost 19 35 21 b.toArray a.toArray)⟩)]
  let batches (count m k n : Nat) (a b : Nat → Array Int32) : Array Int32 :=
    (Array.range count).flatMap fun batch => productOnHost m k n (a batch) (b batch)
  let part (size : Nat) (values : Array Int32) (batch : Nat) : Array Int32 :=
    values.extract (batch * size) ((batch + 1) * size)
  let (a, b) := (detInt32 (#[2, 3] ++ #[19, 25]) 15, detInt32 (#[2, 3] ++ #[25, 17]) 16)
  check device "bmatmul4D" bmatmul4D
    [(⟨a, b⟩, ⟨batches 6 19 25 17 (part (19 * 25) a.toArray) (part (25 * 17) b.toArray)⟩)]
  let (a, b) := (detInt32 (#[3] ++ #[17, 21]) 17, detInt32 #[21, 13] 18)
  check device "broadcastBatchMatmul" broadcastBatchMatmul
    [(⟨a, b⟩, ⟨batches 3 17 21 13 (part (17 * 21) a.toArray) fun _ => b.toArray⟩)]
  let a := detInt32 #[23, 23] 19
  check device "aliasedMatmul" aliasedMatmul [(⟨a⟩, ⟨productOnHost 23 23 23 a.toArray a.toArray⟩)]
  -- The cotangent of each factor is that of the product, times the other factor's transpose.
  let (a, b, c) := (detInt32 #[19, 23] 20, detInt32 #[23, 17] 21, detInt32 #[19, 17] 22)
  let product := productOnHost 19 23 17 a.toArray b.toArray
  check device "mediumMatmulLoss" (solve mediumMatmulLoss)
    [({ params := ⟨a, b⟩, consts := ⟨c⟩ }, {
      loss := #[(product.zipWith (· * ·) c.toArray).foldl (· + ·) 0]
      grads := {
        first := productOnHost 19 17 23 c.toArray (transposeOnHost 23 17 b.toArray)
        second := productOnHost 23 19 17 (transposeOnHost 19 23 a.toArray) c.toArray } })]
  let x := detInt32 #[5, 11, 7] 23
  let sums := (Array.range (7 * 5)).map fun i => (List.range 11).foldl (init := (0 : Int32))
    fun sum middle => sum + x.toArray[(i % 5 * 11 + middle) * 7 + i / 5]!
  check device "middleAxisReduce" middleAxisReduce [(⟨x⟩, ⟨sums⟩)]

--
-- Gaussian splatting
--

/-- A number between `low` and `high` at each element of each leaf of `P`, the same every run. -/
private def randomTree
    (P : (DType → Shape → Type) → Type)
    [PyTree P]
    (seed : Nat)
    (low high : Float)
  : P Values :=
  let leaf (d : DType) (shape : Shape) : StateM StdGen (Values d shape) :=
    Vector.ofFnM fun _ => modifyGet fun random =>
      let (n, random) := randNat random 0 (2 ^ 24)
      (Datatype.ofFloat (low + (high - low) * n.toFloat / (2 ^ 24 : Float)), random)
  Id.run ((PyTree.generateM fun d shape _ => leaf d shape).run' (mkStdGen seed))

/-- The leaves of `P`, numbered in traversal order. -/
private def leafNumbers (P : (DType → Shape → Type) → Type) [PyTree P] : P fun _ _ => Nat :=
  Id.run ((PyTree.generateM (M := StateM Nat) fun _ _ _ =>
    modifyGet fun next => (next, next + 1)).run' 0)

/-- The sum, over every element of every leaf, of the product of that of `a` and that of `b`. -/
private def treeDot {P : (DType → Shape → Type) → Type} [PyTree P] (a : P Elements) (b : P Values)
  : Float :=
  let products : P fun _ _ => Float := PyTree.zipWith (fun _ _ a b =>
    (a.zipWith (fun x y => Datatype.toFloat x * Datatype.toFloat y) b.toArray).foldl (· + ·) 0) a b
  (PyTree.toList (fun _ _ product => product) products).foldl (· + ·) 0

/--
That the gradient `valueAndGrad` gives `loss` at `inputs` is its slope. Along a random direction
in each leaf of its parameters in turn, the slope that the gradient predicts is that between the
losses a `step` either way: to within `tolerance` of it, and what rounding each loss to 32 bits can
add.
-/
private def checkGradient
    {P C : (DType → Shape → Type) → Type}
    [PyTree P]
    [PyTree C]
    (device : Runtime.Device)
    (label : String)
    (loss : {Γ : Context} → P (Tensor Γ) → C (Tensor Γ) → Scalar Γ .f32)
    (inputs : Args P C Values)
    (step tolerance : Float)
  : IO Unit := do
  let valued ← device.compile (O := Leaf .f32 #[]) fun (args : Args P C (Tensor _)) =>
    ⟨loss args.params args.consts⟩
  let gradient := (← run device (solve loss) inputs).grads
  let directions := randomTree P 11 (-1) 1
  for leaf in [0:(PyTree.tys P).length] do
    let direction : P Values := PyTree.zipWith (fun _ _ number values =>
      if number == leaf then values else Vector.replicate _ Datatype.zero)
      (leafNumbers P) directions
    let lossAlong (distance : Float) : IO Float := do
      let params : P Values := PyTree.zipWith (fun _ _ values direction =>
        values.zipWith (fun x v =>
          Datatype.ofFloat (Datatype.toFloat x + distance * Datatype.toFloat v)) direction)
        inputs.params direction
      pure (← (← valued (← put device { inputs with params })).leaf.read)[0].toFloat
    let slope := ((← lossAlong step) - (← lossAlong (-step))) / (2 * step)
    let predicted := treeDot gradient direction
    unless (slope - predicted).abs ≤ tolerance * max slope.abs predicted.abs + 1e-7 / step do
      throw (.userError
        s!"{label}: along leaf {leaf} the loss has slope {slope}, not {predicted}")

private def splatSize : Splat.ImageSize :=
  { width := 32, height := 32 }

/-- A camera turned about the world's y axis, which sees the origin 4 ahead and off its centre. -/
private def splatCamera : Splat.Camera Values :=
  { rotation := #v[0.8, 0, -0.6, 0, 1, 0, 0.6, 0, 0.8]
    translation := #v[0.3, 0.2, 4]
    focal := #v[48, 50]
    centre := #v[16, 15] }

/-- Tiles that each have room for every splat, though few splats reach every tile. -/
private def splatTiles : Splat.Tiles :=
  { size := 8, capacity := 6 }

/-- Six Gaussians near the origin, each a few pixels wide to a camera 4 away. -/
private def splatGaussians (seed : Nat) : Splat.Gaussians 6 Values :=
  let between (low high : Float) := randomTree (Splat.Gaussians 6) seed low high
  { means := (between (-0.6) 0.6).means
    logScales := (between (-1.9) (-0.9)).logScales
    rotations := (between (-1) 1).rotations
    opacities := (between (-1) 1.5).opacities
    colors := (between (-1.5) 1.5).colors }

private abbrev SplatArgs : (DType → Shape → Type) → Type :=
  Args (Splat.Gaussians 6) (Splat.Shot splatSize)

private def splatImages (args : SplatArgs (Tensor Γ))
  : Pair .f32 #[splatSize.height, splatSize.width, 3] #[splatSize.height, splatSize.width, 3]
      (Tensor Γ) :=
  let splats := Splat.project splatSize args.consts.camera args.params
  ⟨Splat.render splatSize splats, Splat.renderTiles splatSize splatTiles splats⟩

private def tiledRenderer : Splat.Renderer Γ splatSize 6 :=
  Splat.renderTiles splatSize splatTiles

private def denseLoss
    (gaussians : Splat.Gaussians 6 (Tensor Γ))
    (shot : Splat.Shot splatSize (Tensor Γ))
  : Scalar Γ .f32 :=
  Splat.shotLoss (Splat.render splatSize) gaussians shot

private def tiledLoss
    (gaussians : Splat.Gaussians 6 (Tensor Γ))
    (shot : Splat.Shot splatSize (Tensor Γ))
  : Scalar Γ .f32 :=
  Splat.shotLoss tiledRenderer gaussians shot

/--
Rows for density control to work on: a small Gaussian, a large one and two more small ones, a row
that holds none, and a faint one.
-/
private def crowd : Splat.Gaussians 6 Values :=
  let rows {width : Nat} (value : Nat → Nat → Float) : Values .f32 #[6, width] :=
    Vector.ofFn fun i => (value (i.val / width) (i.val % width)).toFloat32
  { means := rows fun row axis => (3 * row + axis).toFloat
    logScales := rows fun row axis => Float.log (if row == 1 then 0.2 / 2 ^ axis.toFloat else 0.005)
    rotations := rows fun row part => if part == 0 || (row == 1 && part == 3) then 1 else 0
    opacities := ⟨#[2, 2, 2, 2, -20, -6], rfl⟩
    colors := rows fun row channel => (row + channel).toFloat }

/-- Row `row` of each leaf of `tree`: a centre, three scales, a quaternion, an opacity, a colour. -/
private def rowOfEach {n : Nat} (tree : Splat.Gaussians n Elements) (row : Nat) : Array Float :=
  (leafValues tree).toArray.flatMap fun values =>
    values.extract (row * (values.size / n)) ((row + 1) * (values.size / n))

/-- Density control on Gaussians that each had `consts` pulls on average over 4 steps, and whose
optimizer has a state of ones. -/
private def controlled (args : Args (Splat.Gaussians 6) (Leaf .f32 #[6]) (Tensor Γ))
  : Splat.Model 6 (Tensor Γ) :=
  Splat.Density.apply {} { Splat.Model.untrained args.params with
    state := PyTree.generate fun _ shape _ => fill shape Datatype.one
    pull := args.consts.leaf * 4
    pulls := 4 }

private def checkDensity (device : Runtime.Device) : IO Unit := do
  let control ← device.compile controlled
  let crowdAfter (pulls : Values .f32 #[6]) : IO (Splat.Model 6 Elements) := do
    read (← control (← put device { params := crowd, consts := ⟨pulls⟩ }))
  let before := rowOfEach (PyTree.map (fun _ _ values => values.toArray) crowd)
  -- Three Gaussians that the loss pulls, and two rows to put more in, one of them the faint one's:
  -- the first small one is cloned and the large one is split, and the last stays as it is.
  let grown ← crowdAfter #v[0.0006, 1, 0.0004, 1, 0, 0]
  let after := rowOfEach grown.gaussians
  expect "a small Gaussian is cloned" (after 0 == before 0 && after 4 == before 0)
  expect "the others stay" (after 2 == before 2 && after 3 == before 3)
  let near (found wanted : Array Float) := (found.zipWith (· - ·) wanted).all (·.abs < 1e-5)
  -- The halves are on either side of the whole, which is at 3, 4, 5. It reaches 0.2, 0.1 and 0.05,
  -- and a quarter turn takes the first of those to the second axis and the second to minus the
  -- first.
  for (row, side) in [(1, 1), (5, -1)] do
    expect s!"the half in row {row} is beside the whole"
      (near ((after row).extract 0 3) #[3 - side * 0.1, 4 + side * 0.2, 5 + side * 0.05])
    expect s!"the half in row {row} is smaller by a factor of 1.6"
      (near ((after row).extract 3 6) (((before 1).extract 3 6).map (· - Float.log 1.6)))
    expect s!"the half in row {row} is otherwise the whole"
      ((after row).extract 6 14 == (before 1).extract 6 14)
  for tree in [grown.state.mean, grown.state.meanSquare] do
    expect "the optimizer starts afresh on the clone and on both halves"
      ((List.range 6).map (fun row => (rowOfEach tree row).all (· == 0)) ==
        [false, true, false, false, true, true])
  expect "the pulls are counted from 0 again" (grown.pull.all (· == 0) && grown.pulls == #[0])
  let thinned := (← crowdAfter #v[1, 0, 0, 0, 0, 1]).gaussians
  expect "one clone takes the row that held nothing" (rowOfEach thinned 4 == before 0)
  expect "a faint Gaussian is dropped, hard as the loss pulls it"
    ((Splat.aliveRows thinned.opacities) == #[0, 1, 2, 3, 4])

#guard (List.range 3000).filter (Splat.Density.due { every := 5, first := 20, last := 35 }) ==
  [25, 30]

/--
Two small round Gaussians that `splatCamera` sees 3 to its right and 0.2 down: one a tenth ahead,
and one a tenth behind.
-/
private def beside : Splat.Gaussians 2 Values :=
  { means := ⟨#[-0.18, 0, -4.74, -0.3, 0, -4.9], rfl⟩
    logScales := Vector.replicate _ (Float.log 0.01).toFloat32
    rotations := ⟨#[1, 0, 0, 0, 1, 0, 0, 0], rfl⟩
    opacities := ⟨#[0, 0], rfl⟩
    colors := Vector.replicate _ 0 }

private def splatsOf (args : Args (Splat.Gaussians 2) Splat.Camera (Tensor Γ))
  : Leaf .f32 #[2, Splat.GaussianAttribute.count] (Tensor Γ) :=
  ⟨Splat.project splatSize args.consts args.params⟩

/-- One pixel that a red splat covers, and a blue one nearer the camera, each half opaque. -/
private def redBehindBlue (_ : NoState (Tensor Γ)) : Leaf .f32 #[1, 1, 3] (Tensor Γ) :=
  ⟨Splat.render { width := 1, height := 1 } (Splat.splatTable (n := 2) fun
    | .x | .y | .opacity => 0.5
    | .a | .c => 1
    | .red => literal #v[1, 0]
    | .blue => literal #v[0, 1]
    | .depth => literal #v[2, 1]
    | _ => 0)⟩

private def lossOfGreys (x : Pair .f32 #[12, 12] #[12, 12] (Tensor Γ))
  : Leaf .f32 #[] (Tensor Γ) :=
  ⟨Splat.imageLoss (x.first.broadcastTrailing #[3]) (x.second.broadcastTrailing #[3])⟩

private def greatestDifference (a b : Array Float32) : Float :=
  (a.zipWith (fun x y => (x.toFloat - y.toFloat).abs) b).foldl max 0

/--
The tutorial's renderers and its training step. The tiled renderer draws what the dense one does,
but for the little that a splat adds past its box. The gradient of the loss through the dense one
is its slope, and that through the tiled one is close to it. Training brings the loss down.
-/
private def checkSplat (device : Runtime.Device) : IO Unit := do
  let splats := (← run device splatsOf { params := beside, consts := splatCamera }).leaf
  let ofEach (attr : Splat.GaussianAttribute) : Array Float32 :=
    #[splats[attr.index]!, splats[Splat.GaussianAttribute.count + attr.index]!]
  expectClose "the depth of the splats" 1e-5 (ofEach .depth) #[0.1, -0.1]
  expectClose "their opacity, which is 0 behind the camera" 1e-6 (ofEach .opacity) #[0.5, 0]
  expectClose "where the one ahead is" 0.01 #[(ofEach .x)[0]!, (ofEach .y)[0]!] #[1456, 115]
  -- The perspective's Jacobian is held: left alone, it would stretch that splat over 432 pixels.
  expectClose "how far it reaches" 0.01 #[(ofEach .reachX)[0]!] #[15.78]
  -- Half of blue, then half of the red behind it, then a quarter of the white background.
  check device "redBehindBlue" redBehindBlue [({}, ⟨#[0.5, 0.25, 0.75]⟩)]
  let (a, b) := (speckled 0, speckled 50)
  let differences := a.toArray.zipWith (fun x y => (x.toFloat - y.toFloat).abs) b.toArray
  let loss ← run device lossOfGreys ⟨a, b⟩
  expectClose "the loss" 1e-5 loss.leaf
    #[0.8 * (differences.foldl (· + ·) 0 / a.size.toFloat) + 0.2 * (1 - similarityOnHost a b)]
  let noise : Leaf .f32 #[splatSize.height, splatSize.width, 3] Values := randomTree _ 5 0 1
  let args : SplatArgs Values :=
    { params := splatGaussians 1, consts := { camera := splatCamera, photograph := noise.leaf } }
  let images ← run device splatImages args
  let difference := greatestDifference images.first images.second
  expect s!"the tiled image is near the dense one, and not {difference} from it"
    (difference < 0.002)
  -- Against noise, so that no pixel is near the kink of the loss, where its slope is not one.
  checkGradient device "splatGradient" denseLoss args 0.003 0.03
  let throughDense ← run device (solve denseLoss) args
  let throughTiled ← run device (solve tiledLoss) args
  let norm (values : Array Float) := (values.foldl (fun sum x => sum + x * x) 0).sqrt
  for (a, b) in (leafValues throughDense.grads).zip (leafValues throughTiled.grads) do
    expect "the gradient through tiles is near that through none"
      (norm (a.zipWith (· - ·) b) < 0.01 * norm a)
  let Model := Splat.Model 6 (Tensor (ProgramScope SplatArgs))
  let stepFrom (model : Model → Model) :=
    run device (I := SplatArgs) (inputs := args) fun args => Splat.trainingStep tiledRenderer
      { model := model (Splat.Model.untrained args.params), shot := args.consts }
  -- A step adds to each Gaussian's pull so far the length of the slopes by its centre, times how
  -- far ahead the camera sees it.
  let stepped ← stepFrom fun model => { model with pull := 1, pulls := 2 }
  let rowsOf (leaf : Array Float32) := (leaf.map (·.toFloat)).toList.toChunks 3
  let pulls := (rowsOf throughTiled.grads.means).zipWith
    (fun slopes centre =>
      (1 : Float) + norm slopes.toArray * (0.6 * centre[0]! + 0.8 * centre[2]! + 4))
    (rowsOf args.params.means.toArray)
  expectClose "the pulls after a step" 1e-6 stepped.model.pull pulls.toArray
  expect "a step counts itself" (stepped.model.taken == #[1] && stepped.model.pulls == #[3])
  -- Adam's first step moves a number by its rate, which for the centres is half as much after 600.
  let later ← stepFrom fun model => { model with taken := 600 }
  let half := args.params.means.toArray.zipWith
    (fun before after => (before.toFloat + after.toFloat) / 2) stepped.model.gaussians.means
  expectClose "the centres a step after 600" 1e-6 later.model.gaussians.means half
  -- A photograph of other Gaussians, so that there are some for training to find.
  let truth ← device.compile splatImages
  let truth ← truth (← put device { args with params := splatGaussians 3 })
  let step ← device.compile (Splat.trainingStep tiledRenderer)
  let begin ← device.compile (Splat.Model.untrained (n := 6))
  let shot := { camera := ← put device splatCamera, photograph := truth.first }
  let start : Splat.TrainingOutputs 6 Buffer :=
    { loss := ← device.upload #v[0], model := ← begin (← put device args.params) }
  let lossAfter (steps : Nat) : IO Float := do
    let trained ← (List.range steps).foldlM (init := start) fun now _ =>
      step { model := now.model, shot }
    pure (← trained.loss.read)[0].toFloat
  let first ← lossAfter 1
  let last ← lossAfter 200
  expect s!"training brings the loss down, from {first} to {last}" (last < 0.4 * first)
  IO.println (s!"Splat: tiles within {difference} of none, and a loss of {first} at the first " ++
    s!"step is {last} at the 200th")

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
  let capture ← Splat.Capture.load device { width := 4, height := 2 } directory
  let #[a, b] ← capture.shots.mapM (read ·)
    | throw (.userError s!"capture: {capture.shots.size} photographs, not 2")
  let expectNear (what : String) := expectClose s!"capture: {what}" 1e-6
  expectNear "the rotation of a" a.camera.rotation #[0, -1, 0, 1, 0, 0, 0, 0, 1]
  expectNear "the translation of a" a.camera.translation #[0, 0, 1]
  expectNear "the rotation of b" b.camera.rotation #[1, 0, 0, 0, 1, 0, 0, 0, 1]
  expectNear "the translation of b" b.camera.translation #[0, 0, -1]
  expectNear "the focal lengths" a.camera.focal #[5, 6]
  expectNear "the centre" a.camera.centre #[2, 1]
  expectNear "the pixels of a" a.photograph
    ((Array.range 24).map (·.toFloat / 255))
  expectClose "capture: the pixels of b" 0.01 b.photograph
    ((Array.range 8).flatMap fun _ => #[200 / 255, 100 / 255, 50 / 255])
  let places := (capture.eyes ++ capture.points.map (·.position)).flatMap (·.toArray)
  expectNear "where b, a and the point are" (places.map (·.toFloat32))
    #[0, 0, 1, 0, 0, -1, 0.5, 1, 0]
  expectNear "the point's color" (capture.points.flatMap (·.color.toArray.map (·.toFloat32)))
    #[1, 0, 0.2]

/--
`writePly` writes the one Gaussian of three rows that is there, under the names that viewers look
for. A color of 0.5 is a harmonic of 0, and one of 1 is half of 1 over the constant harmonic.
-/
private def checkPly (device : Runtime.Device) : IO Unit := IO.FS.withTempDir fun directory => do
  let rows {width : Nat} (held : Vector Float32 width) : Values .f32 #[3, width] :=
    Vector.ofFn fun i => if i.val / width == 1 then held.toArray[i.val % width]! else 9
  let gaussians : Splat.Gaussians 3 Values :=
    { means := rows #v[1, 2, 3], logScales := rows #v[-4, -5, -6], rotations := rows #v[1, 0, 0, 2]
      opacities := ⟨#[Splat.unused.toFloat32, 0.25, Splat.unused.toFloat32], rfl⟩
      colors := rows #v[0, 100, -100] }
  let path := directory / "one.ply"
  Splat.writePly path (← put device gaussians)
  let names := ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1",
    "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
  let header := "ply\nformat binary_little_endian 1.0\nelement vertex 1\n" ++
    String.join (names.map (s!"property float {·}\n")) ++ "end_header\n"
  let bytes ← IO.FS.readBinFile path
  expect "ply: the header is the one that viewers look for"
    (bytes.extract 0 header.utf8ByteSize == header.toUTF8)
  let body := bytes.extract header.utf8ByteSize bytes.size
  expectClose "ply: the Gaussian" 1e-5 (decodeData .f32 (body.size / 4) body).toArray
    #[1, 2, 3, 0, 1.7724539, -1.7724539, 0.25, -4, -5, -6, 1, 0, 0, 2]
def main : IO Unit := do
  let device ← Runtime.Device.create
  IO.println s!"running on {← device.name}"
  checkOperations device
  checkGradients device
  checkViews device
  checkMath device
  checkIndexed device
  checkScans device
  checkImages device
  checkKernels device
  checkOptimizers device
  checkLoops device
  checkBranches device
  checkLoopGradients device
  checkTrainingLoops device
  checkPlans device
  checkMatmuls device
  checkDensity device
  checkSplat device
  checkCapture device
  checkPly device
  IO.println "All tests passed!"

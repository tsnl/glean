import Glean.Util.Print
import Glean.Std.Image
import Glean.Std.NN
import Glean.Std.Sort
import Glean.Lower.Compile
import Splat.Colmap
import Splat.Density
import Splat.Ply
import Splat.Tiles

open Glean Glean.Std Glean.Lower

--
-- Helpers
--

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
  PyTree.toList (fun _ _ elements => elements.map DType.toFloat) tree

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
    (tree : P Value)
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
    (f : I Tensor → O Tensor)
    (inputs : I Value)
  : IO (O Elements) := do
  let compiled ← device.compile f
  read (← compiled (← put device inputs))

/--
What every program must be. A kernel reads only what the caller gives or an earlier one keeps,
computes no local twice, and keeps only what another reads or the caller takes. No dispatch binds
more buffers than WebGPU allows a shader stage by default.
-/
private def checkWellFormed (label : String) (program : Program) : IO Unit := do
  let mut made := program.inputs.map (·.2)
  let read (value : ValueId) := program.kernels.any (·.reads.any (·.1 == value))
  let once {space : Shape} (expr : Expr space) :=
    (expr.foldl (fun once inst => (Expr.add once inst).1) #[]).size == expr.size
  for kernel in program.kernels do
    expect s!"{label}: a kernel reads what is there" (kernel.reads.all (made.contains ·.1))
    expect s!"{label}: a kernel computes no local twice"
      (once kernel.expr && kernel.loop.all (once ·.body))
    let kept := kernel.makes.map (·.1.value)
    made := made ++ kept
    expect s!"{label}: something reads what a kernel keeps"
      (kept.all fun value => program.outputs.contains value || read value)
  expect s!"{label}: its outputs are made" (program.outputs.all made.contains)
  expect s!"{label}: a dispatch binds eight buffers at most"
    ((Plan.ofProgram program).dispatches.all (·.buffers.size ≤ 8))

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
    (f : I Tensor → O Tensor)
    (cases : List (I Value × O Elements))
  : IO Unit := do
  checkWellFormed label (← IO.ofExcept (Program.stage f))
  let compiled ← device.compile f
  for ((inputs, wanted), index) in cases.zipIdx do
    let given ← put device inputs
    for _ in [0:2] do
      expectSame s!"{label} (case {index})" (← read (← compiled given)) wanted

--
-- Arithmetic
--

private def reluBias
    (inputs : Pair .i32 #[2, 2] #[2] Tensor)
  : Tensor Int32 #[2, 2] :=
  let b : Tensor Int32 #[2, 2] := inputs.second.broadcast #[2]
  (inputs.first + b).relu

private def reluBiasInputs : Pair .i32 #[2, 2] #[2] Value :=
  ⟨⟨#[1, -3, 2, 0], rfl⟩, ⟨#[-1, 2], rfl⟩⟩

private def reluBiasLeaf
    (inputs : Pair .i32 #[2, 2] #[2] Tensor)
  : Leaf .i32 #[2, 2] Tensor :=
  ⟨reluBias inputs⟩

private def reluBiasTransposedLeaf
    (inputs : Pair .i32 #[2, 2] #[2] Tensor)
  : Leaf .i32 (Shape.swapAxes #[2, 2] 0 1) Tensor :=
  ⟨(reluBias inputs).swapAxes 0 1⟩

/-- How many `Fn`s compute `f`, its parameters among them. -/
private def fnCount
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (f : I Tensor → O Tensor)
  : Nat :=
  (Graph.of (PyTree.toList (fun _ _ t => ⟨t.fn⟩) (f params))).fns.size

/--
One sum of one operand with itself, and one product of that sum with itself. A list makes the sum
twice, where Lean would make one object of two that are written next to each other.
-/
private def squareOfDouble (x : Leaf .i32 #[2] Tensor) : Leaf .i32 #[2] Tensor :=
  ⟨match (List.range 2).map fun _ => x.leaf + x.leaf with
    | [a, b] => a * b
    | _ => 0⟩

#guard fnCount squareOfDouble == 3

/-- The slopes of a transpose, a slice and a broadcast that are read by index: all are views. -/
private def slopesOfViews (x : Pair .i32 #[2, 3] #[2, 3] Tensor) : Leaf .i32 #[2, 3] Tensor :=
  let flipped : Tensor .i32 #[3, 2] := x.first.swapAxes 0 1
  let weights : Tensor .i32 #[3, 2] := x.second.swapAxes 0 1
  (flipped * weights).sum.grad ⟨x.first⟩

-- A parameter, a 1, and their product, of which a view undoes the transpose.
#guard fnCount slopesOfViews == 3

private def matmulLeaf
    {d : DType}
    {m k n : Nat}
    (inputs : Pair d #[m, k] #[k, n] Tensor)
  : Leaf d #[m, n] Tensor :=
  ⟨matmul inputs.first inputs.second⟩

private def bmatmulLeaf
    (inputs : Pair .i32 (#[2] ++ #[1, 2]) (#[2] ++ #[2, 1]) Tensor)
  : Leaf .i32 (#[2] ++ #[1, 1]) Tensor :=
  ⟨bmatmul inputs.first inputs.second⟩

private def matmulIntInputs : Pair .i32 #[2, 2] #[2, 2] Value :=
  ⟨⟨#[1, 2, 3, 4], rfl⟩, ⟨#[5, 6, 7, 8], rfl⟩⟩

private def matmulF32Inputs : Pair .f32 #[1, 2] #[2, 2] Value :=
  ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩

private def matmulF16Inputs : Pair .f16 #[2, 3] #[3, 2] Value :=
  ⟨⟨#[1.5, -2.0, 0.25, 0.1, 3.0, -0.5], rfl⟩,
   ⟨#[2.0, 0.5, -1.0, 3.0, 4.0, -0.25], rfl⟩⟩

private def bmatmulIntInputs : Pair .i32 (#[2] ++ #[1, 2]) (#[2] ++ #[2, 1]) Value :=
  ⟨⟨#[1, 2, 5, 6], rfl⟩, ⟨#[3, 4, 7, 8], rfl⟩⟩

private def elemSuite
    {d : DType}
    (inputs : Pair d #[4] #[4] Tensor)
  : Leaf d #[4] Tensor :=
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
    (inputs : Leaf d shape Tensor)
  : Leaf d shape Tensor :=
  ⟨inputs.leaf.relu⟩

private def reluEdges : Leaf .f32 #[5] Value :=
  ⟨⟨#[(-1.0 : Float32) / 0.0, -1.5, -0.0, 2.5, (1.0 : Float32) / 0.0], rfl⟩⟩

private def elemF16Inputs : Pair .f16 #[4] #[4] Value :=
  ⟨⟨#[0.1, -1.5, 3.25, 0.0], rfl⟩, ⟨#[0.2, 0.3, -2.5, 1.0], rfl⟩⟩

private def lessThan
    {d : DType}
    (inputs : Pair d #[4] #[4] Tensor)
  : Leaf .i32 #[4] Tensor :=
  ⟨inputs.first.lt inputs.second⟩

private def lessThanInputs
    {d : DType}
    [OfNat d.Host 0]
    [OfNat d.Host 2]
    [OfNat d.Host 5]
  : Pair d #[4] #[4] Value :=
  ⟨⟨#[0, 2, 5, 2], rfl⟩, ⟨#[2, 2, 0, 5], rfl⟩⟩

/--
A select of a value over another select of it, where the inner one picks by a comparison and the
outer one by a mask that the kernel reads: of `y`, and of `x` over its own `relu`. NVIDIA's driver
picks wrongly between two such selects (`docs/nvidia-select-bug.md`), so a kernel has one, of both
masks, and this fails on that driver without it.
-/
private def pickedByEither
    {d : DType}
    (t : Args (Pair d #[6] #[6]) (Leaf .i32 #[6]) Tensor)
  : Pair d #[6] #[6] Tensor :=
  let (x, y, mask) := (t.params.first, t.params.second, t.consts.leaf)
  ⟨mask.select y ((x.lt 1).select y x), mask.select x x.relu⟩

private def pickedByEitherInputs
    {d : DType}
    : Args (Pair d #[6] #[6]) (Leaf .i32 #[6]) Value :=
  { params := ⟨Vector.ofFn fun i => DType.ofFloat (#[-2, 0, 1, 5, -1, 3] : Array Float)[i]!,
      Vector.ofFn fun i => DType.ofFloat ((i.val + 1) * 10).toFloat⟩
    consts := ⟨⟨#[0, 0, 0, 1, 1, 0], rfl⟩⟩ }

private def matmulBiasReluLeaf
    {d : DType}
    (inputs : Args (Pair d #[2, 3] #[3, 2]) (Leaf d #[2]) Tensor)
  : Leaf d #[2, 2] Tensor :=
  let bias : Tensor d #[2, 2] := inputs.consts.leaf.broadcast #[2]
  ⟨((matmul inputs.params.first inputs.params.second) + bias).relu⟩

-- A matmul is a product over all of its axes, folded by where it goes.
#guard
  let product := matmulLeaf (d := .f32) (m := 2) (k := 3) (n := 4) params
  toString (Graph.of [⟨product.leaf.fn⟩]) ==
  "%0 = param 0 :: f32[2, 3]\n" ++
  "%1 = param 1 :: f32[3, 4]\n" ++
  "%2 = mul %0[0; 3, 1, 0], %1[0; 0, 4, 1] :: f32[2, 3, 4]\n" ++
  "%5 = remap(add) %2 over [2, 3, 4] from index to index[0; 4, 0, 1] :: f32[2, 4]"

private def matmulBiasReluF16Inputs :
    Args (Pair .f16 #[2, 3] #[3, 2]) (Leaf .f16 #[2]) Value :=
  { params := matmulF16Inputs, consts := ⟨⟨#[-1.0, 6.0], rfl⟩⟩ }

private def matmulTransposedLeaf
    {d : DType}
    (inputs : Pair d #[2, 3] #[3, 2] Tensor)
  : Leaf d (Shape.swapAxes #[2, 2] 0 1) Tensor :=
  ⟨(matmul inputs.first inputs.second).swapAxes 0 1⟩

private def reducedRows (f : Fold) (x : Leaf .i32 #[2, 3] Tensor)
  : Leaf .i32 (Shape.eraseAxis #[2, 3] 1) Tensor :=
  ⟨x.leaf.reduce f 1⟩

private structure Folds (d : DType) (shape : Shape) (F : DType → Shape → Type) where
  sum : F d shape
  product : F d shape
  greatest : F d shape
  least : F d shape
deriving PyTree

private def foldsOverNothing {d : DType} (x : Leaf d #[0, 2] Tensor) : Folds d #[2] Tensor where
  sum := x.leaf.reduce .add 0
  product := x.leaf.reduce .mul 0
  greatest := x.leaf.reduce .max 0
  least := x.leaf.reduce .min 0

/-- What nothing folds to at each of two places: by `max` and `min`, an end of the dtype's range. -/
private def identities (d : DType) : Folds d #[2] Elements :=
  let twice (x : Float) : Array d.Host := #[DType.ofFloat x, DType.ofFloat x]
  ⟨twice 0, twice 1, twice (-1 / 0), twice (1 / 0)⟩

private def checkArithmetic (device : Runtime.Device) : IO Unit := do
  let moreReluBiasInputs : Pair .i32 #[2, 2] #[2] Value :=
    ⟨⟨#[-5, 4, 0, -1], rfl⟩, ⟨#[10, -2], rfl⟩⟩
  check device "reluBias" reluBiasLeaf
    [(reluBiasInputs, ⟨#[0, 0, 1, 2]⟩), (moreReluBiasInputs, ⟨#[5, 2, 10, 0]⟩)]
  check device "reluBiasTransposed" reluBiasTransposedLeaf
    [(reluBiasInputs, ⟨#[0, 1, 0, 2]⟩), (moreReluBiasInputs, ⟨#[5, 10, 2, 0]⟩)]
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
  for d in [DType.i32, .f32, .f16] do
    let host (values : Array Float) : Array d.Host := values.map DType.ofFloat
    check device s!"pickedByEither {repr d}" (pickedByEither (d := d))
      [(pickedByEitherInputs, ⟨host #[10, 20, 1, 40, 50, 3], host #[0, 0, 1, 5, -1, 3]⟩)]
  let reductions : List (String × Fold × Array Int32) :=
    [ ("sums", .add, #[9, 2]), ("products", .mul, #[24, -20])
    , ("maxima", .max, #[4, 5]), ("minima", .min, #[2, -4]) ]
  for (name, f, wanted) in reductions do
    check device s!"the {name} of rows" (reducedRows f)
      [(⟨⟨#[2, 3, 4, -4, 5, 1], rfl⟩⟩, ⟨wanted⟩)]
  for d in [DType.i32, .u32, .f32, .f16] do
    check device s!"folds of {repr d} over nothing" foldsOverNothing [(⟨⟨#[], rfl⟩⟩, identities d)]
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
    (f : P Tensor → C Tensor → Scalar d)
    (args : Args P C Tensor)
  : Solution d P Tensor :=
  let loss := f args.params args.consts
  { loss, grads := loss.grad args.params }

private structure Mlp (d : DType) (F : DType → Shape → Type) where
  x : F d #[2, 2]
  wEnc : F d #[2, 2]
  bEnc : F d #[2]
  wProj : F d #[2, 2]
  wOut : F d #[2, 1]
  bOut : F d #[1]
deriving PyTree

private def mlpLoss
    (m : Mlp .i32 Tensor)
    (y : Leaf .i32 #[2, 1] Tensor)
  : Scalar Int32 :=
  let bEnc : Tensor Int32 #[2, 2] := m.bEnc.broadcast #[2]
  let enc := ((matmul m.x m.wEnc) + bEnc).relu
  let proj := matmul enc m.wProj
  let bOut : Tensor Int32 #[2, 1] := m.bOut.broadcast #[2]
  let diff := ((matmul proj m.wOut) + bOut) - y.leaf
  (diff * diff).sum

private def mlpInputs : Args (Mlp .i32) (Leaf .i32 #[2, 1]) Value := {
  params := {
    x := ⟨#[1, 1, 0, -1], rfl⟩
    wEnc := ⟨#[1, -1, 2, 1], rfl⟩
    bEnc := ⟨#[0, -2], rfl⟩
    wProj := ⟨#[1, 1, 0, 2], rfl⟩
    wOut := ⟨#[3, -1], rfl⟩
    bOut := ⟨#[1], rfl⟩ }
  consts := ⟨⟨#[4, 0], rfl⟩⟩ }

private def sharedLoss
    (params : Pair .i32 #[2] #[2] Tensor)
    (c : Leaf .i32 #[2] Tensor)
  : Scalar Int32 :=
  let x := params.first
  ((x * x) + (x * c.leaf)).sum

private def sharedInputs : Args (Pair .i32 #[2] #[2]) (Leaf .i32 #[2]) Value :=
  { params := ⟨⟨#[3, -2], rfl⟩, ⟨#[5, 5], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def matmulLoss
    {d : DType}
    (params : Pair d #[1, 2] #[2, 2] Tensor)
    (c : Leaf d #[1, 2] Tensor)
  : Scalar d :=
  ((matmul params.first params.second) * c.leaf).sum

private def matmulLossInputs
  : Args (Pair .f32 #[1, 2] #[2, 2]) (Leaf .f32 #[1, 2]) Value :=
  { params := ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def matmulLossF16Inputs
  : Args (Pair .f16 #[1, 2] #[2, 2]) (Leaf .f16 #[1, 2]) Value :=
  { params := ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def emptyLoss
    (x : Leaf .i32 #[3, 0] Tensor)
    (_ : Leaf .i32 #[] Tensor)
  : Scalar Int32 :=
  x.leaf.sum

private def emptyInputs : Args (Leaf .i32 #[3, 0]) (Leaf .i32 #[]) Value :=
  { params := ⟨⟨#[], rfl⟩⟩, consts := ⟨⟨#[0], rfl⟩⟩ }

/-- A comparison is flat wherever it is defined, so it passes no gradient to its operands. -/
private def maskedLoss
    (params : Pair .i32 #[2] #[2] Tensor)
    (c : Leaf .i32 #[2] Tensor)
  : Scalar Int32 :=
  (params.first * (params.first.lt c.leaf)).sum

private def productLoss (x : Leaf .i32 #[3] Tensor) (_ : Leaf .i32 #[] Tensor)
  : Scalar .i32 :=
  x.leaf.reduce .mul 0

private def mlpGrads : Mlp .i32 Elements where
  x := #[12, 24, 0, 0]
  wEnc := #[12, 0, 12, 0]
  bEnc := #[12, 0]
  wProj := #[54, -18, 0, 0]
  wOut := #[18, 18]
  bOut := #[8]

/-- The gradient of a loss that is itself a gradient: `6 * x`, by way of `3 * x * x`. -/
private def curveOfCube (x : Leaf .f32 #[] Tensor) (_ : Leaf .f32 #[] Tensor) : Scalar .f32 :=
  ((x.leaf * x.leaf * x.leaf).grad x).leaf

/-- With respect to a sum that the program works out, and is written twice: `2 * sum * first`. -/
private def slopeOfSum (x : Pair .i32 #[2] #[2] Tensor) : Leaf .i32 #[2] Tensor :=
  let sum := x.first + x.second
  (sum * sum * x.first).sum.grad ⟨x.first + x.second⟩

/-- Three elements at most go to the first of two places, and the last to the second. -/
private def greatestLoss (x : Leaf .f32 #[4] Tensor) (c : Leaf .f32 #[2] Tensor) : Scalar .f32 :=
  let source : Tensor .i32 #[5] := stack #v[0, 1, 2, 7, 3] 0
  let target : Tensor .i32 #[5] := stack #v[0, 0, 0, 1, 1] 0
  (x.leaf.remap .max source target #[2] * c.leaf).sum

/-- A product at each of two places, where the first element goes to neither. -/
private def scatteredProduct (x : Leaf .f32 #[4] Tensor) (_ : Leaf .f32 #[] Tensor) : Scalar .f32 :=
  let places : Tensor .i32 #[4] := (index #[4] - 1) / 2 + stack #v[-1, 0, 0, 0] 0
  (x.leaf.scatter .mul #[2] places).sum

/--
The slopes of the square of a product, added up, so that its own slopes are of second order. A
factor from outside its tensor is none.
-/
private def productTwice (x : Leaf .f32 #[2] Tensor) (_ : Leaf .f32 #[] Tensor) : Scalar .f32 :=
  let source : Tensor .i32 #[3] := stack #v[0, 1, 5] 0
  let product := (x.leaf.remap .mul source 0 #[1]).sum
  ((product * product).grad x).leaf.sum

/--
The slopes of what `exp` makes of the greatest at two places, times a sum, added up, so that their
own slopes are of second order. To the second place goes one element alone, from outside its tensor:
none is picked for that place, and nothing is divided by how many are.
-/
private def greatestTwice (x : Leaf .f32 #[2] Tensor) (_ : Leaf .f32 #[] Tensor) : Scalar .f32 :=
  let source : Tensor .i32 #[3] := stack #v[0, 1, 5] 0
  let target : Tensor .i32 #[3] := stack #v[0, 0, 1] 0
  let greatest := x.leaf.remap .max source target #[2]
  ((greatest.exp.sum * x.leaf.sum).grad x).leaf.sum

/-- The bits of a float, and that float again from them: bits have no slope. -/
private def throughBits (x : Leaf .f32 #[2] Tensor) (_ : Leaf .f32 #[] Tensor) : Scalar .f32 :=
  ((x.leaf.bitcast .u32).bitcast .f32).sum

/-- The slopes of a product, added up. Each of their own slopes is a sum of products, even at 0. -/
private def slopesOfProduct (x : Leaf .f32 #[3] Tensor) (_ : Leaf .f32 #[] Tensor) : Scalar .f32 :=
  let slopes : Leaf .f32 #[3] Tensor := (x.leaf.reduce .mul 0).grad x
  slopes.leaf.sum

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
    [ ({ params := ⟨⟨#[2, 3, 4], rfl⟩⟩, consts := ⟨⟨#[0], rfl⟩⟩ }, ⟨#[24], ⟨#[12, 8, 6]⟩⟩)
    , ({ params := ⟨⟨#[2, 0, 4], rfl⟩⟩, consts := ⟨⟨#[0], rfl⟩⟩ }, ⟨#[0], ⟨#[0, 8, 0]⟩⟩) ]
  check device "maskedGrad" (solve maskedLoss) [(sharedInputs, ⟨#[-2], #[0, 1], #[0, 0]⟩)]
  check device "slopeOfSum" slopeOfSum [(⟨⟨#[1, 2], rfl⟩, ⟨#[3, 4], rfl⟩⟩, ⟨#[8, 24]⟩)]
  let scatteredProductOf (x : Value .f32 #[4]) : Args (Leaf .f32 #[4]) (Leaf .f32 #[]) Value :=
    { params := ⟨x⟩, consts := ⟨⟨#[0], rfl⟩⟩ }
  -- The slope of a product is the product of the others, also where one of them or the value is
  -- 0. What goes nowhere has none.
  check device "scatteredProduct" (solve scatteredProduct)
    [ (scatteredProductOf ⟨#[0, 3, 4, 5], rfl⟩, ⟨#[17], ⟨#[0, 4, 3, 1]⟩⟩)
    , (scatteredProductOf ⟨#[7, 0, 4, 5], rfl⟩, ⟨#[5], ⟨#[0, 4, 0, 1]⟩⟩)
    , (scatteredProductOf ⟨#[7, 0, 0, 5], rfl⟩, ⟨#[5], ⟨#[0, 0, 0, 1]⟩⟩) ]
  check device "throughBits" (solve throughBits)
    [({ params := ⟨⟨#[1.5, -2], rfl⟩⟩, consts := ⟨⟨#[0], rfl⟩⟩ }, ⟨#[-0.5], ⟨#[0, 0]⟩⟩)]
  check device "slopesOfProduct" (solve slopesOfProduct)
    [ ({ params := ⟨⟨#[2, 4, 8], rfl⟩⟩, consts := ⟨⟨#[0], rfl⟩⟩ }, ⟨#[56], ⟨#[12, 10, 6]⟩⟩)
    , ({ params := ⟨⟨#[0, 4, 8], rfl⟩⟩, consts := ⟨⟨#[0], rfl⟩⟩ }, ⟨#[32], ⟨#[12, 8, 4]⟩⟩)
    , ({ params := ⟨⟨#[0, 0, 8], rfl⟩⟩, consts := ⟨⟨#[0], rfl⟩⟩ }, ⟨#[0], ⟨#[8, 8, 0]⟩⟩) ]
  check device "productTwice" (solve productTwice)
    [({ params := ⟨⟨#[2, 3], rfl⟩⟩, consts := ⟨⟨#[0], rfl⟩⟩ }, ⟨#[60], ⟨#[42, 32]⟩⟩)]
  let greatest ← run device (solve greatestTwice)
    { params := ⟨⟨#[-1, 0], rfl⟩⟩, consts := ⟨⟨#[0], rfl⟩⟩ }
  expectClose "the slopes of the greatest, added up" 1e-6 greatest.loss #[1]
  expectClose "the slopes of the slopes of the greatest" 1e-6 greatest.grads.leaf #[1, 2]
  -- Two that tie share the slope. One from outside its tensor goes nowhere, and has no share.
  check device "greatestLoss" (solve greatestLoss)
    [({ params := ⟨⟨#[1, 3, 3, 0], rfl⟩⟩, consts := ⟨⟨#[10, 100], rfl⟩⟩ },
      ⟨#[30], ⟨#[0, 5, 5, 100]⟩⟩)]

--
-- Views and scatter
--

private def picked
    {d : DType}
    {shape out : Shape}
    (t : Tensor d shape)
    (axis : Fin shape.size)
    (index : Nat)
    (inRange : index < shape[axis] := by decide)
    (same : shape.eraseAxis axis = out := by rfl)
  : Tensor d out :=
  same ▸ t.pick axis index inRange

private def six : Leaf .i32 #[6] Value :=
  ⟨⟨#[10, 20, 30, 40, 50, 60], rfl⟩⟩

private def twoByThree : Leaf .i32 #[2, 3] Value :=
  ⟨⟨#[1, 2, 3, 4, 5, 6], rfl⟩⟩

private def weights3 : Leaf .i32 #[3] Value :=
  ⟨⟨#[1, 2, 3], rfl⟩⟩

private def weights3Column : Leaf .i32 #[3, 1] Value :=
  ⟨⟨#[1, 2, 3], rfl⟩⟩

/-- Every other element from the second, and four from the third. -/
private def slices
    (x : Leaf .i32 #[6] Tensor)
  : Pair .i32 #[3] #[4] Tensor :=
  ⟨x.leaf.slice #v[3] fun | 0 => { start := 1, step := 2 },
    x.leaf.slice #v[4] fun | 0 => { start := 2 }⟩

/-- A slice of a slice reads the buffer at both offsets and both steps together. -/
private def sliceOfSlice
    (x : Leaf .i32 #[6] Tensor)
  : Leaf .i32 #[2] Tensor :=
  let inner : Tensor Int32 #[5] := x.leaf.slice #v[5] fun | 0 => { start := 1 }
  ⟨inner.slice #v[2] fun | 0 => { start := 1, step := 2 }⟩

/-- A slice of two axes at once: the second row, and every other column of it. -/
private def sliceOfBothAxes
    (x : Leaf .i32 #[2, 3] Tensor)
  : Leaf .i32 #[1, 2] Tensor :=
  ⟨x.leaf.slice #v[1, 2] fun | 0 => { start := 1 } | 1 => { step := 2 }⟩

private def rowAndColumn
    (x : Leaf .i32 #[2, 3] Tensor)
  : Pair .i32 #[3] #[2] Tensor :=
  ⟨picked x.leaf 0 1, picked x.leaf 1 2⟩

/-- Slices from the last element back, along one axis or both. -/
private def backwards
    (x : Leaf .i32 #[2, 3] Tensor)
  : Pair .i32 #[2, 3] #[2, 2] Tensor :=
  ⟨x.leaf.slice #v[2, 3] fun | 0 => {} | 1 => { start := 2, step := -1 },
    x.leaf.slice #v[2, 2] fun | 0 => { start := 1, step := -1 } | 1 => { start := 2, step := -2 }⟩

/-- A slice of a slice that goes backwards: every other element, from the last but one. -/
private def sliceOfBackwards
    (x : Leaf .i32 #[6] Tensor)
  : Leaf .i32 #[3] Tensor :=
  let backwards : Tensor Int32 #[6] := x.leaf.slice #v[6] fun | 0 => { start := 5, step := -1 }
  ⟨backwards.slice #v[3] fun | 0 => { start := 1, step := 2 }⟩

/-- Backwards twice is the tensor itself. -/
private def backwardsTwice
    (x : Leaf .i32 #[6] Tensor)
  : Leaf .i32 #[6] Tensor :=
  let backwards (x : Tensor Int32 #[6]) : Tensor Int32 #[6] :=
    x.slice #v[6] fun | 0 => { start := 5, step := -1 }
  ⟨backwards (backwards x.leaf)⟩

/-- A reduction along an axis that is read backwards, whose kernel steps down. -/
private def backwardsProduct
    (x : Leaf .i32 #[2, 3] Tensor)
  : Leaf .i32 #[2] Tensor :=
  let backwards : Tensor Int32 #[2, 3] :=
    x.leaf.slice #v[2, 3] fun | 0 => { start := 1, step := -1 } | 1 => { start := 2, step := -1 }
  ⟨(backwards * (x.leaf + 1)).reduce .add 1⟩

/-- `t` at the elements of a `raw`-shaped tensor that `slices` says, and 0 elsewhere. -/
private def spreadOver
    {d : DType}
    (raw : Shape)
    {counts : Vector Nat raw.size}
    (slices : (i : Fin raw.size) → Slice raw[i] counts[i])
    (t : Tensor d counts.toArray)
  : Tensor d raw :=
  t.scatterAdd ((View.id raw).narrow counts slices) ((View.InRange.id raw).narrow counts slices)

/-- `t` at every other of six elements from the second, and 0 elsewhere. -/
private def onEveryOther (t : Tensor .i32 #[3]) : Tensor .i32 #[6] :=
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

private def onDiagonal (x : Tensor .i32 #[2, 2]) : Tensor .i32 #[2] :=
  x.through diagonal diagonal_inRange

/--
A scatter puts each element where a view reads it and 0 elsewhere, and adds up what a view reads
at one element: the columns, through a view that repeats a row.
-/
private def scatters
    (x : Pair .i32 #[3] #[2, 3] Tensor)
  : Pair .i32 #[6] #[3] Tensor :=
  let columns : View #[2, 3] := (View.id #[3]).rename fun _ => 1
  ⟨onEveryOther x.first, x.second.scatterAdd columns ((View.InRange.id #[3]).rename (by decide))⟩

private def scattersInputs : Pair .i32 #[3] #[2, 3] Value :=
  ⟨⟨#[1, 2, 3], rfl⟩, twoByThree.leaf⟩

/-- Two scatters in one kernel: the even elements from one operand, the odd from the other. -/
private def interleaved
    (x : Pair .i32 #[3] #[3] Tensor)
  : Leaf .i32 #[6] Tensor :=
  ⟨spreadOver #[6] (counts := #v[3]) (fun | 0 => { step := 2 }) x.first + onEveryOther x.second⟩

/-- Scatters from the last element back: of a vector, and of a matrix along both of its axes. -/
private def spreadBackwards
    (x : Pair .i32 #[3] #[2, 3] Tensor)
  : Pair .i32 #[6] #[3, 5] Tensor :=
  ⟨spreadOver #[6] (counts := #v[3]) (fun | 0 => { start := 4, step := -2 }) x.first,
    spreadOver #[3, 5] (counts := #v[2, 3])
      (fun | 0 => { start := 2, step := -2 } | 1 => { start := 3, step := -1 }) x.second⟩

/-- A scatter forwards of what a view reads backwards. -/
private def spreadOfBackwards
    (x : Leaf .i32 #[3] Tensor)
  : Leaf .i32 #[6] Tensor :=
  ⟨onEveryOther (x.leaf.slice #v[3] fun | 0 => { start := 2, step := -1 })⟩

private def interleavedInputs : Pair .i32 #[3] #[3] Value :=
  ⟨⟨#[1, 2, 3], rfl⟩, ⟨#[10, 20, 30], rfl⟩⟩

/-- A scatter of a tensor with no elements is 0 everywhere, and loads nothing. -/
private def scatterOfEmpty
    (x : Leaf .i32 #[3] Tensor)
  : Leaf .i32 #[2] Tensor :=
  let empty : Tensor Int32 #[0] := x.leaf.slice #v[0] fun | 0 => {}
  ⟨spreadOver #[2] (counts := #v[0]) (fun | 0 => {}) (empty * empty)⟩

/--
A shifted scatter folded into the body of a sum, whose first iteration is at the constant
coordinate 0, below the scatter's offset.
-/
private def shiftedSum
    (x : Leaf .i32 #[3] Tensor)
  : Leaf .i32 #[] Tensor :=
  ⟨(spreadOver #[4] (counts := #v[3]) (fun | 0 => { start := 1 }) x.leaf).sum⟩

/-- The gradient through two views of one parameter: each element gets its neighbour. -/
private def neighbourLoss
    (params : Leaf .i32 #[6] Tensor)
    (_ : Leaf .i32 #[3] Tensor)
  : Scalar Int32 :=
  let odds : Tensor Int32 #[3] := params.leaf.slice #v[3] fun | 0 => { start := 1, step := 2 }
  let evens : Tensor Int32 #[3] := params.leaf.slice #v[3] fun | 0 => { step := 2 }
  (odds * evens).sum

private def oneToSix : Leaf .i32 #[6] Value :=
  ⟨⟨#[1, 2, 3, 4, 5, 6], rfl⟩⟩

/-- The gradient of a view is the scatter through it: 0 at what the loss never read. -/
private def stridedLoss
    (params : Leaf .i32 #[6] Tensor)
    (c : Leaf .i32 #[3] Tensor)
  : Scalar Int32 :=
  (params.leaf.slice #v[3] (fun | 0 => { start := 1, step := 2 }) * c.leaf).sum

/-- The gradient of a slice that goes backwards along one axis is a scatter that does. -/
private def backwardsLoss
    (params : Leaf .i32 #[2, 3] Tensor)
    (c : Leaf .i32 #[2, 2] Tensor)
  : Scalar Int32 :=
  let backwards : Tensor Int32 #[2, 2] :=
    params.leaf.slice #v[2, 2] fun | 0 => {} | 1 => { start := 2, step := -2 }
  (backwards * c.leaf).sum

/-- A view may read one axis of the view along two of its buffer: the gradient is on them. -/
private def diagonalLoss
    (params : Leaf .i32 #[2, 2] Tensor)
    (c : Leaf .i32 #[2] Tensor)
  : Scalar Int32 :=
  (onDiagonal params.leaf * c.leaf).sum

private def diagonalInputs : Args (Leaf .i32 #[2, 2]) (Leaf .i32 #[2]) Value :=
  { params := ⟨⟨#[1, 2, 3, 4], rfl⟩⟩, consts := ⟨⟨#[5, 7], rfl⟩⟩ }

private def rowLoss
    (params : Leaf .i32 #[2, 3] Tensor)
    (c : Leaf .i32 #[3] Tensor)
  : Scalar Int32 :=
  let row : Tensor Int32 #[3] := picked params.leaf 0 1
  (row * c.leaf).sum

/-- The gradient of a scatter is the view through it. -/
private def scatterLoss
    (params : Leaf .i32 #[3] Tensor)
    (c : Leaf .i32 #[6] Tensor)
  : Scalar Int32 :=
  (onEveryOther params.leaf * c.leaf).sum

/-- The sums of two rows, two places apart: a thread folds each, and another puts it there. -/
private def sumsApart (x : Leaf .i32 #[2, 3] Tensor) : Leaf .i32 #[4] Tensor :=
  let apart : View #[2] := (View.id #[4]).narrow #v[2] fun | 0 => { start := 1, step := 2 }
  have inRange : apart.InRange #[4] := (View.InRange.id #[4]).narrow #v[2] _
  ⟨x.leaf.scatterAdd (apart.rename (renamed := #[2, 3]) fun _ => 0) (inRange.rename (by decide))⟩

/--
Each element of `x` at two places apart, by two folds, which one kernel puts together: where none
goes, each has the identity of its own fold.
-/
private def spreadsApart (x : Leaf .i32 #[2] Tensor) : Leaf .i32 #[4] Tensor :=
  let apart : View #[2] := (View.id #[4]).narrow #v[2] fun | 0 => { start := 1, step := 2 }
  have inRange : apart.InRange #[4] := (View.InRange.id #[4]).narrow #v[2] _
  let largest := x.leaf.scatter .max #[4] ⟨(index #[4]).fn, apart, inRange⟩
  ⟨x.leaf.scatterAdd apart inRange + largest⟩

/-- An element of `x` and one past it, by two folds, which one kernel puts together. -/
private def gathersPast (x : Leaf .i32 #[2] Tensor) : Leaf .i32 #[2] Tensor :=
  let places := coordinate #[2] 0 * 5
  ⟨x.leaf.gather places + x.leaf.remap .max places (index #[2]) #[2]⟩

/-- The slope along a slice of a transpose goes back to places that step furthest along its last. -/
private def columnsLoss (x : Leaf .i32 #[2, 3] Tensor) (c : Leaf .i32 #[2, 2] Tensor)
  : Scalar .i32 :=
  let flipped : Tensor .i32 #[3, 2] := x.leaf.swapAxes 0 1
  let columns : Tensor .i32 #[2, 2] := flipped.slice #v[2, 2] fun | 0 => { step := 2 } | 1 => {}
  (columns * c.leaf).sum

private def columnsLossInputs : Args (Leaf .i32 #[2, 3]) (Leaf .i32 #[2, 2]) Value :=
  { params := twoByThree, consts := ⟨⟨#[1, 2, 3, 4], rfl⟩⟩ }

/-- The slope of a sum is one number everywhere, and the scatter's gradient is a view of that. -/
private def summedScatterLoss
    (params : Leaf .i32 #[3] Tensor)
    (_ : Leaf .i32 #[6] Tensor)
  : Scalar Int32 :=
  (onEveryOther params.leaf).sum

private def flippedProduct
    (params : Leaf .i32 #[2, 2] Tensor)
    (_ : Leaf .i32 #[] Tensor)
  : Scalar Int32 :=
  let flipped : Tensor Int32 #[2, 2] := params.leaf.swapAxes 0 1
  (flipped * params.leaf).sum

/-- The gradient of a loss that views its parameters, which are a slice with gaps. -/
private def gradOfColumns
    (x : Leaf .i32 #[2, 3] Tensor)
  : Leaf .i32 #[2, 2] Tensor :=
  let columns : Leaf .i32 #[2, 2] Tensor :=
    ⟨x.leaf.slice #v[2, 2] fun | 0 => {} | 1 => { step := 2 }⟩
  (flippedProduct columns ⟨0⟩).grad columns

/-- A slice's bounds are proved at any size, and of shapes that are not known. -/
example {m n : Nat} (x : Tensor .i32 #[640, m + n]) : Tensor .i32 #[480, m] :=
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
  check device "sumsApart" sumsApart [(twoByThree, ⟨#[0, 6, 0, 15]⟩)]
  check device "spreadsApart" spreadsApart
    [(⟨⟨#[5, 7], rfl⟩⟩, ⟨#[-2147483648, 10, -2147483648, 14]⟩)]
  check device "gathersPast" gathersPast [(⟨⟨#[5, 7], rfl⟩⟩, ⟨#[10, -2147483648]⟩)]
  check device "columnsLoss" (solve columnsLoss)
    [(columnsLossInputs, ⟨#[42], ⟨#[1, 0, 3, 2, 0, 4]⟩⟩)]
  check device "summedScatterLoss" (solve summedScatterLoss)
    [({ params := weights3, consts := six }, ⟨#[6], ⟨#[1, 1, 1]⟩⟩)]

--
-- Math and conversions
--

private def expAndSqrt {d : DType} (x : Leaf d #[4] Tensor) : Pair d #[4] #[4] Tensor :=
  ⟨x.leaf.exp, x.leaf.sqrt⟩

private def expAndSqrtInputs : Leaf .f32 #[4] Value :=
  ⟨⟨#[0, 0.25, 1, 2.25], rfl⟩⟩

/-- None has an exponential or a root next to a whole number, where a device's last bit decides. -/
private def expAndSqrtInts : Leaf .i32 #[4] Value :=
  ⟨⟨#[2, 3, 5, 10], rfl⟩⟩

private def roots (x : Leaf .i32 #[4] Tensor) : Leaf .i32 #[4] Tensor :=
  ⟨x.leaf.sqrt⟩

private structure Converted (F : DType → Shape → Type) where
  signed : F .i32 #[6]
  unsigned : F .u32 #[6]
  bits : F .u32 #[6]
  back : F .f32 #[6]
deriving PyTree

/-- A cast keeps the value, toward zero and no further than its range; a bitcast keeps the bits. -/
private def converted (x : Leaf .f32 #[6] Tensor) : Converted Tensor where
  signed := x.leaf.cast .i32
  unsigned := x.leaf.cast .u32
  bits := x.leaf.bitcast .u32
  back := (x.leaf.bitcast .u32).bitcast .f32

private def convertedInputs : Leaf .f32 #[6] Value :=
  ⟨⟨#[0, 1.75, -1.75, 3e9, -3e9, 5e9], rfl⟩⟩

private structure ConvertedInts (F : DType → Shape → Type) where
  floats : F .f32 #[4]
  halves : F .f16 #[4]
  unsigned : F .u32 #[4]
  bits : F .u32 #[4]
  saturated : F .i32 #[4]
deriving PyTree

private def convertedInts (x : Leaf .i32 #[4] Tensor) : ConvertedInts Tensor where
  floats := x.leaf.cast .f32
  halves := x.leaf.cast .f16
  unsigned := x.leaf.cast .u32
  bits := x.leaf.bitcast .u32
  saturated := (x.leaf.bitcast .u32).cast .i32

private def convertedIntsInputs : Leaf .i32 #[4] Value :=
  ⟨⟨#[-7, 0, 7, 1000], rfl⟩⟩

private structure Halves (F : DType → Shape → Type) where
  halves : F .f16 #[4]
  bits : F .u32 #[4]
  back : F .f16 #[4]
deriving PyTree

/-- The bits of a 16-bit float are the low bits of a word. -/
private def halves (x : Leaf .f32 #[4] Tensor) : Halves Tensor :=
  let halves := x.leaf.cast .f16
  { halves, bits := halves.bitcast .u32, back := (halves.bitcast .u32).bitcast .f16 }

private def halvesInputs : Leaf .f32 #[4] Value :=
  ⟨⟨#[0.5, -1.5, 3.25, 1000.5], rfl⟩⟩

private structure Arithmetic (F : DType → Shape → Type) where
  magnitudes : F .i32 #[4]
  greater : F .i32 #[4]
  lesser : F .i32 #[4]
  remainders : F .i32 #[4]
  mean : F .i32 #[]
  trailing : F .i32 #[4, 2]
deriving PyTree

private def arithmetic (x : Pair .i32 #[4] #[4] Tensor) : Arithmetic Tensor where
  magnitudes := x.first.abs
  greater := x.first.maximum x.second
  lesser := x.first.minimum x.second
  remainders := x.first % x.second
  mean := x.first.mean
  trailing := x.first.broadcastTrailing #[2]

private def arithmeticInputs : Pair .i32 #[4] #[4] Value :=
  ⟨⟨#[7, -7, 9, -1], rfl⟩, ⟨#[2, 2, -4, -4], rfl⟩⟩

private def unsignedRemainders (x : Pair .u32 #[2] #[2] Tensor) : Leaf .u32 #[2] Tensor :=
  ⟨x.first % x.second⟩

private def unsignedRemaindersInputs : Pair .u32 #[2] #[2] Value :=
  ⟨⟨#[7, 4000000000], rfl⟩, ⟨#[4, 7], rfl⟩⟩

/-- A float as an integer, by its value and by its bits, which one kernel adds. -/
private def valueAndBits (x : Leaf .f32 #[2] Tensor) : Leaf .i32 #[2] Tensor :=
  ⟨x.leaf.cast .i32 + x.leaf.bitcast .i32⟩

/-- An integer divided by 0 is itself on a device. Neither 0 is a literal, which naga refuses. -/
private def dividedByNothing (x : Leaf .u32 #[2] Tensor) : Pair .u32 #[2] #[2] Tensor :=
  ⟨x.leaf / 0, 7 / (0 : Tensor .u32 #[2])⟩

/--
A fold of `f16`s is worked out in `f32`s and rounded once. So 4096 ones come to more than the 2048
that a sum of `f16`s stops at, and two columns cancel whose own sums an `f16` has no room for.
-/
private def sumsOfHalves (x : Pair .f16 #[2, 4096] #[64, 2] Tensor) : Pair .f16 #[2] #[] Tensor :=
  ⟨x.first.reduce .add 1, x.second.sum⟩

private def sumsOfHalvesInputs : Pair .f16 #[2, 4096] #[64, 2] Value :=
  ⟨Vector.replicate _ 1, Vector.ofFn fun i => if i.val % 2 == 0 then 1024 else -1024⟩

/-- A mean of more `f16`s than an `f16` can count. -/
private def meanOfHalves (x : Leaf .f16 #[300, 300] Tensor) : Leaf .f16 #[] Tensor :=
  ⟨x.leaf.mean⟩

/-- Two axes that step along a vector by one each, so that they overlap, and one that stays. -/
private def meeting : View #[2, 2, 2] :=
  { offset := 0, strides := #v[0, 1, 1] }

private theorem meeting_inRange : meeting.InRange #[3] := by
  intro coord inside
  have first : coord 1 < 2 := inside 1
  have second : coord 2 < 2 := inside 2
  have address : meeting.address coord = 0 + ∑ i : Fin 3, coord i * #v[0, 1, 1][i] := rfl
  simp [address, Fin.sum_univ_three, Shape.numel]
  omega

/--
A fold of `f16`s through axes that overlap is rounded once too: two pairs cancel in the middle, and
the sum of either has no room in an `f16`.
-/
private def halvesThatMeet (x : Leaf .f16 #[2, 2, 2] Tensor) : Leaf .f16 #[3] Tensor :=
  ⟨x.leaf.scatterAdd meeting meeting_inRange⟩

private def sigmoids (x : Leaf .f32 #[3] Tensor) : Leaf .f32 #[3] Tensor :=
  ⟨x.leaf.sigmoid⟩

/-- `exp` is its own derivative, and the derivative of `sqrt` is half its reciprocal. -/
private def expSqrtLoss
    (x : Pair .f32 #[2] #[2] Tensor)
    (c : Leaf .f32 #[2] Tensor)
  : Scalar .f32 :=
  (x.first.exp * c.leaf + x.second.sqrt).sum

private def expSqrtInputs : Args (Pair .f32 #[2] #[2]) (Leaf .f32 #[2]) Value :=
  { params := ⟨⟨#[0, 0], rfl⟩, ⟨#[4, 0.25], rfl⟩⟩, consts := ⟨⟨#[3, 5], rfl⟩⟩ }

/-- A cast between floats passes its cotangent back as a cast, and one to an integer passes none. -/
private def castLoss
    (x : Pair .f32 #[2] #[2] Tensor)
    (c : Leaf .f16 #[2] Tensor)
  : Scalar .f16 :=
  ((x.first.cast .f16 + (x.second.cast .i32).cast .f16) * c.leaf).sum

private def castInputs : Args (Pair .f32 #[2] #[2]) (Leaf .f16 #[2]) Value :=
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
  check device "valueAndBits" valueAndBits [(⟨⟨#[1.5, -2], rfl⟩⟩, ⟨#[1069547521, -1073741826]⟩)]
  check device "dividedByNothing" dividedByNothing [(⟨⟨#[5, 0], rfl⟩⟩, ⟨#[5, 0], #[7, 7]⟩)]
  check device "sumsOfHalves" sumsOfHalves [(sumsOfHalvesInputs, ⟨#[4096, 4096], #[0]⟩)]
  check device "meanOfHalves" meanOfHalves [(⟨Vector.replicate _ 0.5⟩, ⟨#[0.5]⟩)]
  check device "halvesThatMeet" halvesThatMeet
    [(⟨⟨#[1, 40000, -40000, 3, 1, 40000, -40000, 3], rfl⟩⟩, ⟨#[2, 0, 6]⟩)]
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
private def transposedByGather (x : Leaf .i32 #[2, 3] Tensor) : Leaf .i32 #[3, 2] Tensor :=
  ⟨x.leaf.gather (coordinate #[3, 2] 1 * 3 + coordinate #[3, 2] 0)⟩

/-- A gather reads 0 at an index outside the tensor, and reads a view in the view's own order. -/
private def gathers (x : Pair .i32 #[2, 3] #[5] Tensor) : Pair .i32 #[5] #[5] Tensor :=
  ⟨x.first.gather x.second, (x.first.swapAxes 0 1).gather x.second⟩

private def gathersInputs : Pair .i32 #[2, 3] #[5] Value :=
  ⟨twoByThree.leaf, ⟨#[5, 0, 6, -1, 2], rfl⟩⟩

/-- Each element at its own place, as often as the places name it, which the kernel loads once. -/
private def namedOften (x : Pair .i32 #[3] #[4] Tensor) : Leaf .i32 #[3] Tensor :=
  ⟨x.first.remap .add x.second x.second #[3]⟩

/-- A scatter folds the elements that share an index, and drops one whose index is outside. -/
private def scatteredAt
    {d : DType}
    {n : Nat}
    (f : Fold)
    (raw : Shape)
    (x : Args (Leaf d #[n]) (Leaf .i32 #[n]) Tensor)
  : Leaf d raw Tensor :=
  ⟨x.params.leaf.scatter f raw x.consts.leaf⟩

private def scatteredAtInputs {d : DType} : Args (Leaf d #[6]) (Leaf .i32 #[6]) Value :=
  { params := ⟨Vector.ofFn fun i => DType.ofFloat ((i.val + 1) * 10).toFloat⟩
    consts := ⟨⟨#[3, 0, 3, 4, -1, 1], rfl⟩⟩ }

/-- The cotangent of a gather is scattered to the elements it read. -/
private def gatherLoss
    (x : Leaf .i32 #[4] Tensor)
    (c : Pair .i32 #[5] #[5] Tensor)
  : Scalar .i32 :=
  (x.leaf.gather c.first * c.second).sum

private def gatherLossInputs : Args (Leaf .i32 #[4]) (Pair .i32 #[5] #[5]) Value :=
  { params := ⟨⟨#[1, 2, 3, 4], rfl⟩⟩
    consts := ⟨⟨#[3, 0, 3, 7, 1], rfl⟩, ⟨#[1, 10, 100, 1000, 10000], rfl⟩⟩ }

/-- The cotangent of a scatter is gathered from the elements it added to. -/
private def scatterAtLoss
    (x : Leaf .i32 #[5] Tensor)
    (c : Pair .i32 #[5] #[4] Tensor)
  : Scalar .i32 :=
  (x.leaf.scatter .add #[4] c.first * c.second).sum

private def scatterAtLossInputs : Args (Leaf .i32 #[5]) (Pair .i32 #[5] #[4]) Value :=
  { params := ⟨⟨#[1, 2, 3, 4, 5], rfl⟩⟩
    consts := ⟨⟨#[3, 0, 3, 7, 1], rfl⟩, ⟨#[1, 10, 100, 1000], rfl⟩⟩ }

private def foldOnHost : Fold → Int32 → Int32 → Int32
  | .add => (· + ·)
  | .mul => (· * ·)
  | .max => max
  | .min => min

/-- What `Tensor.remap` makes of `x`, by its definition. -/
private def remapOnHost {α : Type} (f : α → α → α) (identity : α) (x : Array α)
    (source target : Array Int32) (count : Nat) : Array α :=
  (source.zip target).foldl (init := Array.replicate count identity) fun made (source, target) =>
    match x[source.toNatClampNeg]? with
    | some value =>
      if source < 0 || target < 0 then made else made.modify target.toNatClampNeg (f · value)
    | none => made

private def checkIndexed (device : Runtime.Device) : IO Unit := do
  check device "transposedByGather" transposedByGather [(twoByThree, ⟨#[1, 4, 2, 5, 3, 6]⟩)]
  check device "gathers" gathers [(gathersInputs, ⟨#[6, 1, 0, 0, 3], #[6, 1, 0, 0, 2]⟩)]
  check device "namedOften" namedOften
    [(⟨⟨#[10, 20, 30], rfl⟩, ⟨#[0, 2, 2, 5], rfl⟩⟩, ⟨#[10, 0, 60]⟩)]
  -- Each dtype, of which a kernel folds 16-bit floats as `f32`. No element goes to the third place.
  for (f, both) in [(Fold.add, 40), (.mul, 300), (.max, 30), (.min, 10)] do
    for d in [DType.i32, .u32, .f32, .f16] do
      check device s!"scatteredAt {repr d}, {both}" (scatteredAt (d := d) f #[2, 2])
        [(scatteredAtInputs,
          ⟨#[DType.ofFloat 20, DType.ofFloat 60, f.identity d, DType.ofFloat both]⟩)]
  -- Thousands of elements to each of a few sums, which a device adds in no set order. The floats
  -- are whole numbers of eighths, so that every order gives one sum.
  let places := detInt32 #[40000] 3
  let ints := detInt32 #[40000] 5
  let floats := detFloat32 #[40000] 5
  let every := (Array.range 40000).map (·.toInt32)
  check device "manyToEachInt32" (scatteredAt .add #[4, 4])
    [({ params := ⟨ints⟩, consts := ⟨places⟩ },
      ⟨remapOnHost (· + ·) 0 ints.toArray every places.toArray 16⟩)]
  check device "manyToEachFloat32" (scatteredAt .add #[4, 4])
    [({ params := ⟨floats⟩, consts := ⟨places⟩ },
      ⟨remapOnHost (· + ·) 0 floats.toArray every places.toArray 16⟩)]
  check device "gatherLoss" (solve gatherLoss)
    [(gatherLossInputs, ⟨#[20414], ⟨#[10, 10000, 0, 101]⟩⟩)]
  check device "scatterAtLoss" (solve scatterAtLoss)
    [(scatterAtLossInputs, ⟨#[4052], ⟨#[1000, 1, 1000, 0, 10]⟩⟩)]

--
-- Remaps
--

private abbrev RandomM := StateT StdGen IO

/-- One of `low` to `high`. -/
private def between {M : Type → Type} [Monad M] (low high : Nat) : StateT StdGen M Nat :=
  modifyGet (randNat · low high)

/-- Up to four axes of up to four elements each, and now and then of none. -/
private def randomShape : RandomM Shape := do
  (Array.range (← between 0 4)).mapM fun _ => do
    let dim ← between 0 24
    pure (if dim == 0 then 0 else dim % 4 + 1)

/-- The axes of `space` in a random order. -/
private def randomOrder (space : Shape) : RandomM (Array (Fin space.size)) :=
  (List.finRange space.size).foldlM (init := #[]) fun order axis => do
    pure (order.insertIdx! (← between 0 order.size) axis)

/-- A tensor whose axes are some of those of `space`, in a random order: a fold's, or a spread's. -/
private def randomRenaming (space : Shape) : RandomM (Shape × View space) := do
  let kept ← (← randomOrder space).filterM fun _ => return (← between 0 2) != 0
  let raw := kept.map (space[·])
  pure (raw, (View.id raw).rename fun i => kept[i.val]'(by simpa [raw] using i.isLt))

/--
A random stride along each axis of `space`: none, or one past all that the axes before it reach, or
one that may overlap with them. The tensor may have elements to spare at both of its ends.
-/
private def randomStrides (space : Shape) : RandomM (Shape × View space) := do
  let start : Vector Int space.size × Nat := (Vector.replicate _ 0, 1)
  let (strides, _) ← (← randomOrder space).foldlM (init := start) fun (strides, step) axis => do
    let stride := step * (← between 1 2)
    match ← between 0 7 with
    | 0 | 1 => pure (strides, step)
    | 2 => pure (strides.set axis stride, step)
    | 3 | 4 => pure (strides.set axis (-stride), stride * space[axis])
    | _ => pure (strides.set axis stride, stride * space[axis])
  let least := ({ offset := 0, strides } : View space).least
  let greatest := -({ offset := 0, strides := strides.map (-·) } : View space).least
  let offset := -least + (← between 0 2)
  pure (#[(offset + greatest + 1).toNat + (← between 0 2)], { offset, strides })

private instance {space raw : Shape} (view : View space) : Decidable (view.InRange raw) :=
  decidable_of_iff
    (∀ coord : (i : Fin space.size) → Fin space[i],
      0 ≤ view.address (coord ·) ∧ view.address (coord ·) < raw.numel)
    ⟨fun all coord inside => all fun i => ⟨coord i, inside i⟩,
      fun all coord => all (coord ·) fun i => (coord i).isLt⟩

/-- Places of a `raw`-shaped tensor, one for each of `space`. -/
private structure Places (space : Shape) where
  raw : Shape
  values : Value .i32 space
  /-- The view that reads them, or none, if the program only gets them as data. -/
  view : Option { view : View space // view.InRange raw }

private def Places.tensor {space : Shape} (places : Places space) (data : Tensor .i32 space)
  : Tensor .i32 space :=
  match places.view with
  | some ⟨view, inRange⟩ => ⟨(index places.raw).fn, view, inRange⟩
  | none => data

private def randomPlaces (space : Shape) : RandomM (Places space) := do
  let (raw, view) ← if (← between 0 1) == 0 then randomRenaming space else randomStrides space
  let values : Value .i32 space := Vector.ofFn fun flat =>
    Int32.ofInt (view.address fun i => flat.val / space.strides[i] % space[i])
  if inRange : view.InRange raw then
    if (← between 0 2) != 0 then return { raw, values, view := some ⟨view, inRange⟩ }
    -- As data, some are changed, and may then be outside the tensor.
    let values ← values.mapM fun place => return place + [0, 0, 0, 1, -1][← between 0 4]!
    pure { raw, values, view := none }
  else throw (.userError s!"a view of {space} is not inside {raw}")

private structure RemapInputs (held raw space : Shape) (F : DType → Shape → Type) where
  x : F .i32 held
  weights : F .i32 raw
  source : F .i32 space
  target : F .i32 space
deriving PyTree

private structure Remapped (held raw : Shape) (F : DType → Shape → Type) where
  values : F .i32 raw
  slopes : F .i32 held
deriving PyTree

/-- A remap of `x`, and the slope, along `x`, of a weighted sum of what one that adds makes. -/
private def remapped
    {space : Shape}
    (f : Fold)
    (source target : Places space)
    (inputs : RemapInputs source.raw target.raw space Tensor)
  : Remapped source.raw target.raw Tensor :=
  let source := source.tensor inputs.source
  let target := target.tensor inputs.target
  let sum := (inputs.x.remap .add source target _ * inputs.weights).sum
  let slopes : Leaf .i32 _ Tensor := sum.grad ⟨inputs.x⟩
  { values := inputs.x.remap f source target _, slopes := slopes.leaf }

/-- Random remaps, by places that views read or that are data, against the definition of one. -/
private def checkRemaps (device : Runtime.Device) (count : Nat) : RandomM Unit := do
  for number in [0:count] do
    let space ← randomShape
    let source ← randomPlaces space
    let target ← randomPlaces space
    let f : Fold := match number % 4 with
      | 0 => .add
      | 1 => .mul
      | 2 => .max
      | _ => .min
    let x := detInt32 source.raw number
    let weights := detInt32 target.raw (number + 1)
    let (from_, to_) := (source.values.toArray, target.values.toArray)
    check device s!"remap {number}, of {source.raw} to {target.raw} over {space}"
      (remapped f source target)
      [({ x, weights, source := source.values, target := target.values }, {
        values :=
          remapOnHost (foldOnHost f) (f.identity .i32) x.toArray from_ to_ target.raw.numel
        -- The same remap, the other way.
        slopes := remapOnHost (· + ·) 0 weights.toArray to_ from_ source.raw.numel })]

--
-- Random programs
--

private def scalarFnOnHost
  : {args : List DType} → {d : DType} → ScalarFn args d → (place : Nat) → List Int32 → Int32
  | _, _, .const value, _, _ => (DType.toBits value).toInt32
  | _, _, .index, place, _ => place.toInt32
  | _, _, .neg, _, [x] => -x
  | _, _, .add, _, [x, y] => x + y
  | _, _, .sub, _, [x, y] => x - y
  | _, _, .mul, _, [x, y] => x * y
  -- As WGSL has it.
  | _, _, .div, _, [x, y] => if y == 0 then x else x / y
  | _, _, .lt, _, [x, y] => if x < y then 1 else 0
  | _, _, .select, _, [mask, x, y] => if mask == 0 then y else x
  | _, _, .convert .., _, [x] => x
  | _, _, _, _, _ => 0

/--
A scan of `shape` along `axis`, where `a` and `b` give what theirs have at a place: `start` at the
first place of a walk, and at any other what the one before it makes.
-/
private def scanOnHost
    {α : Type}
    [Mul α]
    [Add α]
    [Inhabited α]
    (shape : Shape)
    (axis : Fin shape.size)
    (backward : Bool)
    (start : α)
    (a b : Nat → α)
  : Array α :=
  let stride := shape.strides[axis]
  let places := List.range shape.numel
  let order := if backward then places.reverse else places
  order.foldl (init := Array.replicate shape.numel start) fun made place =>
    let along := place / stride % shape[axis]
    let first := if backward then along + 1 == shape[axis] else along == 0
    let before := if backward then place + stride else place - stride
    if first then made else made.set! place (a before * made[before]! + b before)

/-- What each `Fn` of `graph` makes of `inputs`, by the definition of its rule. All are `i32`. -/
private def onHost (graph : Graph) (inputs : Array (Array Int32)) : Array (Array Int32) :=
  graph.fns.foldl (init := #[]) fun made ⟨fn⟩ =>
    made.push <| match fn with
      | .param number => inputs[number]!
      | .map (shape := shape) f xs =>
        (Array.range shape.numel).map fun place => scalarFnOnHost f place (allAt made place xs)
      | .remap (space := space) (shape := shape) f x source target =>
        let places := (Array.range space.numel).map
        remapOnHost (foldOnHost f) (f.identity .i32) made[graph.number x]!
          (places (at_ made · source)) (places (at_ made · target)) shape.numel
      | .scan (shape := shape) a b axis backward start =>
        scanOnHost shape axis backward (DType.toBits start).toInt32 (at_ made · a) (at_ made · b)
where
  at_ (made : Array (Array Int32)) (place : Nat) {d : DType} {shape : Shape} (t : Tensor d shape)
    : Int32 :=
    let address := t.view.address fun i => place / shape.strides[i] % shape[i]
    (made[graph.number t.fn]!)[address.toNat]!
  allAt (made : Array (Array Int32)) (place : Nat) {shape : Shape}
    : {args : List DType} → TensorsOfShape args shape → List Int32
    | _, .nil => []
    | _, .cons x rest => at_ made place x :: allAt made place rest

/-- Tensors that take many workgroups, so that a kernel that overwrites what it reads is caught. -/
private structure Grids (F : DType → Shape → Type) where
  first : F .i32 #[30, 50]
  second : F .i32 #[30, 50]
  row : F .i32 #[50]
deriving PyTree

private structure Made (F : DType → Shape → Type) where
  grids : Grids F
  column : F .i32 #[30]
  loss : F .i32 #[]
  slopes : Grids F
deriving PyTree

/-- The tensors that a random program has so far, of each shape. -/
private structure Pool where
  grids : Array (Tensor .i32 #[30, 50])
  rows : Array (Tensor .i32 #[50])
  columns : Array (Tensor .i32 #[30])

private abbrev PoolM := StateM StdGen

private def oneOf {α : Type} [Inhabited α] (among : Array α) : PoolM α :=
  return among[← between 0 (among.size - 1)]!

/-- A map of some of `among`. -/
private def randomMap {shape : Shape} (among : Array (Tensor .i32 shape))
  : PoolM (Tensor .i32 shape) := do
  let (x, y) := (← oneOf among, ← oneOf among)
  match ← between 0 6 with
  | 0 => return x + y
  | 1 => return x - y
  | 2 => return x * y
  | 3 => return x.relu
  | 4 => return x * 3 - 1
  | 5 => return Tensor.select (x.lt y) (← oneOf among) (coordinateSum shape)
  | _ => return -x
where
  coordinateSum (shape : Shape) : Tensor .i32 shape :=
    (List.finRange shape.size).foldl (fun sum axis => sum + coordinate shape axis) 0

/-- `pool` and one tensor more: a map, or something read, folded or put elsewhere. -/
private def Pool.grow (pool : Pool) : PoolM Pool := do
  let f : Fold := match ← between 0 2 with
    | 0 => .add
    | 1 => .max
    | _ => .min
  let grid ← oneOf pool.grids
  let other ← oneOf pool.grids
  let row ← oneOf pool.rows
  let column ← oneOf pool.columns
  let addGrid (grid : Tensor .i32 #[30, 50]) := { pool with grids := pool.grids.push grid }
  let addRow (row : Tensor .i32 #[50]) := { pool with rows := pool.rows.push row }
  let addColumn (column : Tensor .i32 #[30]) := { pool with columns := pool.columns.push column }
  let backward := (← between 0 1) == 1
  let last := pool.grids.back!
  match ← between 0 31 with
  | 0 | 1 | 2 | 3 => return addGrid (← randomMap pool.grids)
  | 4 => return addRow (← randomMap pool.rows)
  | 5 => return addColumn (← randomMap pool.columns)
  | 6 =>
    let rows : Tensor .i32 #[30, 50] := row.broadcast #[30]
    return addGrid (grid * rows)
  | 7 => return addGrid (column.insertBroadcast 1 50)
  | 8 =>
    let backwards : Tensor .i32 #[30, 50] := grid.slice #v[30, 50] fun
      | 0 => { start := 29, step := -1 }
      | 1 => { start := 49, step := -1 }
    return addGrid backwards
  | 9 => return addGrid (grid.shift 1 2 7)
  | 10 => return addGrid (grid.gather (other % 1501))
  | 11 => return addGrid (grid.scatter f #[30, 50] (other % 1501))
  | 12 => return addRow (grid.reduce f 0)
  | 13 => return addRow (scan row (← oneOf pool.rows) 0 3 backward)
  | 14 => return addRow (grid.scatter f #[50] (other % 51))
  | 15 => return addRow (grid.gather (row % 1501))
  | 16 => return addColumn (grid.reduce f 1)
  | 17 => return addGrid (scan grid other 0 (-2) backward)
  | 18 => return addGrid (scan (other % 3) grid 1 1 backward)
  -- Folds and scans of the last grid, which walk alike and so become one walk.
  | 20 | 21 => return addColumn ((← randomMap #[last, grid]).reduce f 1)
  | 22 => return addRow ((← randomMap #[last, grid]).reduce f 0)
  | 23 => return addGrid (scan (last % 3) last 0 1 backward)
  | 24 => return addGrid (scan (last % 2) other 1 2 backward)
  | 25 =>
    let wide : Tensor .i32 #[30, 50] := column.insertBroadcast 1 50
    return addColumn ((last * wide).reduce f 1)
  | 26 => return addGrid (scan 1 last 1 0 backward)
  | 27 => return addRow ((scan 1 last 0 0 * last).reduce .add 0)
  | 28 => return addColumn ((grid * last).reduce f 1)
  | 29 => return addRow ((scan (last % 2) last 0 0 backward).reduce f 0)
  | 30 => return addColumn ((scan 1 last 1 0 backward + last).reduce .max 1)
  | 31 => return addGrid ((scan 1 last 1 0).shift 1 2 7 + last)
  | _ =>
    let flipped : Tensor .i32 #[50, 30] := grid.swapAxes 0 1
    return addColumn (flipped.reduce f 0)

/-- A program of `size` random steps, some of what they make, and the slopes of a sum of that. -/
private def randomProgram (seed size : Nat) (inputs : Grids Tensor) : Made Tensor :=
  let start : Pool :=
    { grids := #[inputs.first, inputs.second], rows := #[inputs.row], columns := #[1] }
  let program : PoolM (Made Tensor) := do
    let pool ← (List.range size).foldlM (fun pool _ => pool.grow) start
    let grids : Grids Tensor :=
      { first := ← oneOf pool.grids, second := pool.grids.back!, row := pool.rows.back! }
    let column := pool.columns.back!
    -- Every row and column is in the loss, so that the walks that make them all stay.
    let sums := (pool.columns.map (·.sum) ++ pool.rows.map (·.sum)).foldl (· + ·) 0
    let loss := (grids.first * grids.second).sum + grids.row.sum + (column * column).sum + sums
    pure { grids, column, loss, slopes := loss.grad inputs }
  program.run' (mkStdGen seed)

/-- What `program` makes of `inputs`, by the definition of each `Fn` of its. All are `i32`. -/
private def byDefinition
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : I Tensor → O Tensor)
    (inputs : Array (Array Int32))
  : O Elements :=
  let outputs := PyTree.toList (fun _ _ t => ⟨t.dense.2.1⟩) (program params)
  let graph := Graph.of outputs
  let made := onHost graph inputs
  let wanted : StateM (List AnyFn) (O Elements) := PyTree.generateM fun _ _ _ =>
    modifyGet fun outputs =>
      (made[graph.number (outputs.headD default).fn]!.map (DType.ofBits ·.toUInt32), outputs.tail)
  wanted.run' outputs

/-- Scans that are cut into parts, folds of them, and the slopes of both. -/
private structure Walked (F : DType → Shape → Type) where
  forward : F .i32 #[2, 1200]
  backward : F .i32 #[2, 1200]
  again : F .i32 #[2, 1200]
  sums : F .i32 #[2]
  least : F .i32 #[2]
  slopes : F .i32 #[2, 1200]
deriving PyTree

private def longWalks (x : Leaf .i32 #[2, 1200] Tensor) : Walked Tensor :=
  let forward := scan (x.leaf % 3) x.leaf 1 1
  let backward := scan 1 x.leaf 1 0 (backward := true)
  let again := scan (forward % 2) forward 1 2
  let loss := (forward * backward).sum + (again * x.leaf).sum
  { forward, backward, again
    sums := (forward * x.leaf).reduce .add 1
    least := (backward * x.leaf).reduce .min 1
    slopes := (loss.grad x).leaf }

/--
Nine maps of one chain of `count` maps, each of which two folds read. The chain is long enough
that no kernel computes it for itself, so each fold has to have room for what the nine make.
-/
private def ninePulls (count : Nat) (x : Leaf .i32 #[50] Tensor) : Pair .i32 #[] #[] Tensor :=
  let rows : Tensor .i32 #[30, 50] := x.leaf.broadcast #[30]
  let doubled : Tensor .i32 #[30, 50] := (x.leaf * 2).broadcast #[30]
  let chain := (List.range (count - 1)).foldl (init := rows + doubled) fun chain _ => chain * 3
  let pulls : List (Tensor .i32 #[30, 50]) :=
    (List.range 9).map fun number => chain * fill _ (number + 5).toInt32
  ⟨(pulls.foldl (· + ·) 0).sum, (pulls.foldl (· * ·) 1).sum⟩

/-- Random programs of many steps, against what each `Fn` of theirs is by definition. -/
private def checkPrograms (device : Runtime.Device) (count : Nat) : IO Unit := do
  for seed in [0:count] do
    let program := randomProgram seed (4 + seed % 24)
    let inputs : Grids Value := ⟨detInt32 _ seed, detInt32 _ (seed + 1), detInt32 _ (seed + 2)⟩
    let wanted := byDefinition program
      #[inputs.first.toArray, inputs.second.toArray, inputs.row.toArray]
    check device s!"program {seed}" program [(inputs, wanted)]
  let long := detInt32 #[2, 1200] 5
  check device "longWalks" longWalks [(⟨long⟩, byDefinition longWalks #[long.toArray])]
  -- Around 42 maps, the chain is past what a kernel computes for itself.
  let row := detInt32 #[50] 3
  for count in [40, 41, 42, 43, 44] do
    check device s!"ninePulls of {count}" (ninePulls count)
      [(⟨row⟩, byDefinition (ninePulls count) #[row.toArray])]

--
-- Scans, sorts and compaction
--

private def shifted (x : Leaf .i32 #[6] Tensor) : Pair .i32 #[6] #[6] Tensor :=
  ⟨x.leaf.shift 0 2 9, x.leaf.shift 0 7 9⟩

private structure Scans (d : DType) (F : DType → Shape → Type) where
  sums : F d #[2, 3]
  downward : F d #[2, 3]
  products : F d #[2, 3]
  sumsAfter : F d #[2, 3]
  /-- Each element times the one before it, and one more. -/
  recurrence : F d #[2, 3]
deriving PyTree

private def scans {d : DType} (x : Leaf d #[2, 3] Tensor) : Scans d Tensor where
  sums := x.leaf.sumBefore 1
  downward := x.leaf.sumBefore 0
  products := x.leaf.productBefore 1
  sumsAfter := scan 1 x.leaf 1 (DType.ofFloat 100) (backward := true)
  recurrence := scan x.leaf (x.leaf + 1) 1 (DType.ofFloat 2)

private def scansInputs {d : DType} : Leaf d #[2, 3] Value :=
  ⟨⟨#[3, 1, 2, -4, 5, 0].map DType.ofFloat, by simp [Shape.numel]⟩⟩

private def scansOutputs {d : DType} : Scans d Elements :=
  let host (values : Array Float) : Array d.Host := values.map DType.ofFloat
  { sums := host #[0, 3, 4, 0, -4, 1], downward := host #[0, 0, 0, 3, 1, 2]
    products := host #[1, 3, 3, 1, -4, -20], sumsAfter := host #[103, 102, 100, 105, 100, 100]
    recurrence := host #[2, 10, 12, 2, -11, -49] }

private def sumsBefore {n : Nat} (x : Leaf .i32 #[n] Tensor) : Leaf .i32 #[n] Tensor :=
  ⟨x.leaf.sumBefore 0⟩

/-- Walks that are cut into parts: along the last axis, and backward along the first. -/
private def longScans {n : Nat} (x : Leaf .i32 #[2, n] Tensor) : Pair .i32 #[2, n] #[n, 2] Tensor :=
  let across : Tensor .i32 #[n, 2] := x.leaf.swapAxes 0 1
  ⟨scan (x.leaf % 3) x.leaf 1 5, scan (across % 3) across 0 5 (backward := true)⟩

/-- A scan of floats through views: what multiplies is the same all along, and what adds is read
from the end. -/
private def viewedScan
    {n : Nat}
    (backward : Bool)
    (x : Pair .f32 #[2, n] #[2] Tensor)
  : Leaf .f32 #[2, n] Tensor :=
  let a : Tensor .f32 #[2, n] := x.second.broadcastTrailing #[n]
  let b : Tensor .f32 #[2, n] := x.first.slice #v[2, n] fun
    | 0 => {}
    | 1 => { start := n - 1, step := -1, inRange := by intro k inside; simp at inside ⊢; omega }
  ⟨scan a b 1 3 backward⟩

/-- How long each run is so far of elements that are not 0, in `f16`s. -/
private def runLengths {n : Nat} (backward : Bool) (x : Leaf .f16 #[2, n] Tensor)
  : Leaf .f16 #[2, n] Tensor :=
  ⟨scan (Tensor.select (x.leaf.equal 0) 0 1) 1 1 (DType.ofFloat 0) backward⟩

/-- Scans along an axis of no elements, and one of one, which are all their start. -/
private def shortScans (x : Pair .i32 #[2, 0] #[3, 1] Tensor) : Pair .i32 #[2, 0] #[3, 1] Tensor :=
  ⟨scan x.first x.first 1 5, scan x.second x.second 1 5 (backward := true)⟩

/-- A long axis between two others. -/
private def middleScan (x : Leaf .i32 #[3, 700, 2] Tensor) : Leaf .i32 #[3, 700, 2] Tensor :=
  ⟨scan (x.leaf % 3) x.leaf 1 5 (backward := true)⟩

/--
A scan that a map and another scan read, a fold of it, and a scan of a scan that nothing else reads,
which may take its buffer.
-/
private structure Chained (n : Nat) (F : DType → Shape → Type) where
  inclusive : F .i32 #[2, n]
  again : F .i32 #[2, n]
  greatest : F .i32 #[2]
deriving PyTree

private def chained {n : Nat} (x : Leaf .i32 #[2, n] Tensor) : Chained n Tensor :=
  let sums := x.leaf.sumBefore 1
  let once := scan (x.leaf % 3) x.leaf 1 2
  { inclusive := sums + x.leaf
    again := scan (once % 3) once 1 3 (backward := true)
    greatest := sums.reduce .max 1 }

private def scanOfScan {n : Nat} (x : Leaf .i32 #[2, n] Tensor) : Leaf .i32 #[2, n] Tensor :=
  ⟨(chained x).again⟩

/-- A scan of a map: the thread that walks computes the map at each place that it comes to. -/
private def transmittance (x : Leaf .f32 #[4, 8] Tensor) : Leaf .f32 #[4, 8] Tensor :=
  ⟨(1 - x.leaf).productBefore 0⟩

private def sortKeys (x : Leaf .f32 #[7] Tensor) : Leaf .u32 #[7] Tensor :=
  ⟨x.leaf.sortKey⟩

private def sortKeysInputs : Leaf .f32 #[7] Value :=
  ⟨⟨#[(-1.0 : Float32) / 0.0, -2.5, -0.0, 0.0, 1e-30, 1, (1.0 : Float32) / 0.0], rfl⟩⟩

/-- `take` reads whole entries along the first axis, and 0 where an index names none. -/
private def taken (x : Pair .i32 #[3, 2] #[6] Tensor) : Pair .i32 #[2, 2, 2] #[3] Tensor :=
  let rows : Vector (Tensor .i32 #[2]) 2 := #v[stack #v[2, 0] 0, stack #v[5, -1] 0]
  ⟨x.first.take (among := #[2, 2]) (stack rows 0),
    x.second.take (among := #[3]) (stack #v[5, 0, 6] 0)⟩

/-- Whole matrices, each in the order that it was in. -/
private def takenMatrices (x : Leaf .i32 #[2, 2, 3] Tensor) : Leaf .i32 #[3, 2, 3] Tensor :=
  ⟨x.leaf.take (among := #[3]) (stack #v[1, 5, 0] 0)⟩

private def takenInputs : Pair .i32 #[3, 2] #[6] Value :=
  ⟨⟨#[1, 2, 3, 4, 5, 6], rfl⟩, six.leaf⟩

/-- An index far outside names no entry either, though four times it wraps around to the first. -/
private def takenFar (x : Pair .i32 #[2, 4] #[3] Tensor) : Leaf .i32 #[3, 4] Tensor :=
  ⟨x.first.take x.second⟩

private def takenFarInputs : Pair .i32 #[2, 4] #[3] Value :=
  ⟨⟨#[1, 2, 3, 4, 5, 6, 7, 8], rfl⟩, ⟨#[1073741824, -2147483648, 1], rfl⟩⟩

private def stacked (x : Leaf .i32 #[3] Tensor) : Pair .i32 #[3, 2] #[2, 3] Tensor :=
  ⟨stack #v[x.leaf, x.leaf * 10] 1, stack #v[x.leaf, x.leaf * 10] 0⟩

/-- Where the nonzero elements of each row are, as many as are asked for, and then -1. -/
private def nonzeros (mask : Leaf .i32 #[2, 5] Tensor) : Pair .i32 #[2, 2] #[2, 4] Tensor :=
  ⟨mask.leaf.nonzeroIndices 2, mask.leaf.nonzeroIndices 4⟩

private def nonzerosInputs : Leaf .i32 #[2, 5] Value :=
  ⟨⟨#[0, 1, 1, 0, 7, 0, 0, 0, 1, 0], rfl⟩⟩

/-- The slope of a running product reaches each element before it, through no division. -/
private def productsLoss (x : Leaf .i32 #[6] Tensor) (_ : Leaf .i32 #[] Tensor) : Scalar .i32 :=
  (x.leaf.productBefore 0).sum

private def productsLossInputs (values : Value .i32 #[6])
  : Args (Leaf .i32 #[6]) (Leaf .i32 #[]) Value :=
  { params := ⟨values⟩, consts := ⟨⟨#[0], rfl⟩⟩ }

/-- Each element is in the scan twice, as what multiplies and as what is added. -/
private def recurrenceLoss
    (backward : Bool)
    (x : Leaf .i32 #[3] Tensor)
    (weights : Leaf .i32 #[3] Tensor)
  : Scalar .i32 :=
  (scan x.leaf x.leaf 0 1 backward * weights.leaf).sum

private def recurrenceLossInputs : Args (Leaf .i32 #[3]) (Leaf .i32 #[3]) Value :=
  { params := ⟨⟨#[3, 2, 5], rfl⟩⟩, consts := ⟨⟨#[1, 10, 100], rfl⟩⟩ }

/-- The slope of a slope: a gradient is a program, whose scans have gradients too. -/
private def slopeOfSlope
    (x : Leaf .i32 #[3] Tensor)
    (weights : Pair .i32 #[3] #[3] Tensor)
  : Scalar .i32 :=
  let slopes : Leaf .i32 #[3] Tensor := (recurrenceLoss false x ⟨weights.first⟩).grad x
  (slopes.leaf * weights.second).sum

/-- What multiplies is one number for each row, which gets the slopes of all its row. -/
private def sharedScaleLoss
    (x : Leaf .i32 #[2] Tensor)
    (added : Leaf .i32 #[2, 3] Tensor)
  : Scalar .i32 :=
  let scale : Tensor .i32 #[2, 3] := x.leaf.broadcastTrailing #[3]
  let scanned := scan scale added.leaf 1 0
  (scanned * scanned).sum

/-- An entry taken twice gets both cotangents, and an index that names none gets none. -/
private def takeLoss
    (x : Leaf .i32 #[6] Tensor)
    (c : Pair .i32 #[4] #[4] Tensor)
  : Scalar .i32 :=
  let taken : Tensor .i32 #[4] := x.leaf.take c.first
  (taken * c.second).sum

private def takeLossInputs : Args (Leaf .i32 #[6]) (Pair .i32 #[4] #[4]) Value :=
  { params := ⟨⟨#[1, 2, 3, 4, 5, 6], rfl⟩⟩
    consts := ⟨⟨#[5, 0, 5, 9], rfl⟩, ⟨#[1, 10, 100, 1000], rfl⟩⟩ }

private def stackLoss
    (x : Leaf .i32 #[3] Tensor)
    (c : Leaf .i32 #[3, 2] Tensor)
  : Scalar .i32 :=
  let stacked : Tensor .i32 #[3, 2] := stack #v[x.leaf, x.leaf * x.leaf] 1
  (stacked * c.leaf).sum

private def stackLossInputs : Args (Leaf .i32 #[3]) (Leaf .i32 #[3, 2]) Value :=
  { params := weights3, consts := ⟨⟨#[1, 2, 1, 2, 1, 2], rfl⟩⟩ }

/-- The order that a stable sort on the host puts `keys` in. -/
private def stableOrder {α : Type} [Inhabited α] (keys : Array α) (le : α → α → Bool)
  : Array Int32 :=
  ((List.range keys.size).mergeSort fun i j => le keys[i]! keys[j]!).toArray.map (·.toInt32)

private def floatOrder {n : Nat} (x : Leaf .f32 #[n] Tensor) : Leaf .i32 #[n] Tensor :=
  ⟨argsort x.leaf.sortKey⟩

private def wordOrder {n : Nat} (keys : Leaf .u32 #[n] Tensor) : Leaf .i32 #[n] Tensor :=
  ⟨argsort keys.leaf⟩

private def checkScans (device : Runtime.Device) : IO Unit := do
  check device "shifted" shifted [(six, ⟨#[9, 9, 10, 20, 30, 40], #[9, 9, 9, 9, 9, 9]⟩)]
  -- Small whole numbers, which an `f16` carried as an `f32` has exactly.
  for d in [DType.i32, .f32, .f16] do
    check device s!"scans of {repr d}" (scans (d := d)) [(scansInputs, scansOutputs)]
  for n in [0, 1, 2, 7, 1000] do
    let values := detInt32 #[n] n
    let sums := (Array.range n).map fun i => (values.toArray.extract 0 i).foldl (· + ·) 0
    check device s!"sumsBefore of {n}" sumsBefore [(⟨values⟩, ⟨sums⟩)]
  -- A walk of 513 places is in three parts, the last of one place, and one of 200,000 is in parts
  -- whose own walk is in parts.
  let scale (value : Int32) := value - value / 3 * 3
  for n in [512, 513, 1000, 131329] do
    let values := detInt32 #[2, n] n
    let x := values.toArray
    let across (place : Nat) := x[place % 2 * n + place / 2]!
    check device s!"longScans of {n}" longScans
      [(⟨values⟩,
        ⟨scanOnHost #[2, n] 1 false 5 (scale x[·]!) (x[·]!),
          scanOnHost #[n, 2] 0 true 5 (scale ∘ across) across⟩)]
  -- Whole numbers that floats have exactly, so that the parts round as one walk would.
  for n in [513, 70000] do
    for backward in [false, true] do
      let values := (detInt32 #[2, n] n).map (·.toInt.toFloat)
      let x := values.toArray
      let viewed := scanOnHost #[2, n] 1 backward 3 (fun place => if place < n then 1 else -1)
        fun place => x[place / n * n + (n - 1 - place % n)]!
      check device s!"viewedScan of {n}" (viewedScan backward)
        [(⟨values.map (·.toFloat32), ⟨#[1, -1], rfl⟩⟩, ⟨viewed.map (·.toFloat32)⟩)]
      let runs := scanOnHost #[2, n] 1 backward 0 (fun place => if x[place]! == 0 then 0 else 1)
        fun _ => 1
      check device s!"runLengths of {n}" (runLengths backward)
        [(⟨values.map DType.ofFloat⟩, ⟨runs.map DType.ofFloat⟩)]
  check device "shortScans" shortScans
    [(⟨⟨#[], rfl⟩, ⟨#[7, 8, 9], rfl⟩⟩, ⟨#[], #[5, 5, 5]⟩)]
  let middle := detInt32 #[3, 700, 2] 5
  let between := middle.toArray
  check device "middleScan" middleScan
    [(⟨middle⟩, ⟨scanOnHost #[3, 700, 2] 1 true 5 (scale between[·]!) (between[·]!)⟩)]
  for n in [7, 1000] do
    let values := detInt32 #[2, n] 7
    let x := values.toArray
    let sums := scanOnHost #[2, n] 1 false 0 (fun _ => 1) (x[·]!)
    let once := scanOnHost #[2, n] 1 false 2 (scale x[·]!) (x[·]!)
    check device s!"chained of {n}" chained
      [(⟨values⟩, {
        inclusive := (sums.zip x).map fun (sum, own) => sum + own
        again := scanOnHost #[2, n] 1 true 3 (scale once[·]!) (once[·]!)
        greatest := #[0, 1].map fun row => (sums.extract (row * n) (row * n + n)).foldl max 0 })]
  -- No scan writes over what it reads as it walks, so the second takes the input's buffer.
  let stored := (← IO.ofExcept (Program.stage (scanOfScan (n := 7)))).storage
  expect s!"a scan of a scan has two buffers, and not {stored.bytes.size}" (stored.bytes.size == 2)
  let alphas := detFloat32 #[4, 8] 3
  let reaching := (Array.range 32).map fun place =>
    (List.range (place / 8)).foldl (init := (1 : Float32)) fun reaching row =>
      (1 - alphas.toArray[row * 8 + place % 8]!) * reaching
  check device "transmittance" transmittance [(⟨alphas⟩, ⟨reaching⟩)]
  -- Keys rise as the floats do, from -∞ to ∞, and that of -0 is below that of 0.
  let keys := (← run device sortKeys sortKeysInputs).leaf
  expect "sort keys rise" ((keys.zip (keys.extract 1)).all fun (low, high) => low < high)
  check device "taken" taken [(takenInputs, ⟨#[5, 6, 1, 2, 0, 0, 0, 0], #[60, 10, 0]⟩)]
  check device "takenMatrices" takenMatrices
    [(⟨⟨#[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], rfl⟩⟩,
      ⟨#[7, 8, 9, 10, 11, 12, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6]⟩)]
  check device "takenFar" takenFar [(takenFarInputs, ⟨#[0, 0, 0, 0, 0, 0, 0, 0, 5, 6, 7, 8]⟩)]
  check device "stacked" stacked [(weights3, ⟨#[1, 10, 2, 20, 3, 30], #[1, 2, 3, 10, 20, 30]⟩)]
  check device "nonzeros" nonzeros
    [(nonzerosInputs, ⟨#[1, 2, 3, -1], #[1, 2, 4, -1, 3, -1, -1, -1]⟩)]
  check device "productsLoss" (solve productsLoss)
    [ (productsLossInputs ⟨#[1, 2, 3, 4, 5, 6], rfl⟩, ⟨#[154], ⟨#[153, 76, 50, 36, 24, 0]⟩⟩)
    , (productsLossInputs ⟨#[2, 0, 3, 1, 4, 5], rfl⟩, ⟨#[3], ⟨#[1, 38, 0, 0, 0, 0]⟩⟩) ]
  check device "recurrenceLoss" (solve (recurrenceLoss false))
    [(recurrenceLossInputs, ⟨#[1461], ⟨#[420, 700, 0]⟩⟩)]
  check device "recurrenceLoss backward" (solve (recurrenceLoss true))
    [(recurrenceLossInputs, ⟨#[222], ⟨#[0, 11, 24]⟩⟩)]
  check device "slopeOfSlope" (solve slopeOfSlope)
    [({ params := ⟨⟨#[3, 2, 5], rfl⟩⟩, consts := ⟨⟨#[1, 10, 100], rfl⟩, ⟨#[1, 2, 3], rfl⟩⟩ },
      ⟨#[1820], ⟨#[400, 200, 0]⟩⟩)]
  check device "sharedScaleLoss" (solve sharedScaleLoss)
    [({ params := ⟨⟨#[2, 3], rfl⟩⟩, consts := ⟨⟨#[1, 2, 3, 4, 5, 6], rfl⟩⟩ },
      ⟨#[322], ⟨#[8, 136]⟩⟩)]
  check device "takeLoss" (solve takeLoss) [(takeLossInputs, ⟨#[616], ⟨#[10, 0, 0, 0, 0, 101]⟩⟩)]
  check device "stackLoss" (solve stackLoss) [(stackLossInputs, ⟨#[34], ⟨#[5, 9, 13]⟩⟩)]
  -- Floats, many of them equal, and words whose every digit differs.
  for n in [1, 5, 40, 1000] do
    let floats := detFloat32 #[n] n
    check device s!"floatOrder of {n}" floatOrder
      [(⟨floats⟩, ⟨stableOrder floats.toArray (· ≤ ·)⟩)]
  let words : Value .u32 #[300] := Vector.ofFn fun i => (i.val * 2654435761).toUInt32
  check device "wordOrder" wordOrder [(⟨words⟩, ⟨stableOrder words.toArray (· ≤ ·)⟩)]

--
-- Images
--

private def convolved (x : Leaf .i32 #[2, 3] Tensor) : Pair .i32 #[2, 3] #[2, 3] Tensor :=
  ⟨x.leaf.convolve 1 #[1, 10, 100], x.leaf.convolve 0 #[1, 10, 100]⟩

private def convolveLoss
    (x : Leaf .i32 #[6] Tensor)
    (c : Leaf .i32 #[6] Tensor)
  : Scalar .i32 :=
  (x.leaf.convolve 0 #[1, 10, 100] * c.leaf).sum

private def convolveLossInputs : Args (Leaf .i32 #[6]) (Leaf .i32 #[6]) Value :=
  { params := six, consts := ⟨⟨#[1, 0, 0, 0, 0, 1], rfl⟩⟩ }

private def similarity
    {height width : Nat}
    (x : Pair .f32 #[height, width, 1] #[height, width, 1] Tensor)
  : Leaf .f32 #[] Tensor :=
  ⟨ssim x.first x.second⟩

/--
The mean structural similarity of two images of one channel, by its definition: around each pixel,
a loop over the 11 by 11 pixels there, of which those past an edge count as 0.
-/
private def similarityOnHost
    {height width : Nat}
    (a b : Value .f32 #[height, width, 1])
  : Float :=
  let offsets := (List.range 11).map fun i => (i : Int) - 5
  let bell (offset : Int) := Float.exp (-(Float.ofInt (offset * offset)) / 4.5)
  let total := (offsets.map bell).foldl (· + ·) 0
  let pixel (image : Value .f32 #[height, width, 1]) (y x : Int) : Float :=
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

private def speckled (seed : Nat) : Value .f32 #[12, 12, 1] :=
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
  let one : Value .f32 #[1, 1, 1] := ⟨#[1], rfl⟩
  let half : Value .f32 #[1, 1, 1] := ⟨#[0.5], rfl⟩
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
A fold and a diagonal of one product: the fold's kernel adds the diagonal once it has folded, so the
product is kept in a buffer, and is not computed as the kernel folds.
-/
private def rowSumsPlusDiagonal
    (x : Leaf .i32 #[2, 2] Tensor)
  : Leaf .i32 #[2] Tensor :=
  let squares := x.leaf * x.leaf
  let sums : Tensor Int32 #[2] := squares.reduce .add 1
  ⟨sums + onDiagonal squares⟩

private def twoByTwo : Leaf .i32 #[2, 2] Value :=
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

private def eights (shape : Shape) : Eight shape Value :=
  let leaf (value : Int32) : Value .i32 shape := Vector.replicate shape.numel value
  { a := leaf 1, b := leaf 2, c := leaf 3, e := leaf 4, f := leaf 5, g := leaf 6, h := leaf 7,
    i := leaf 8 }

/--
Nine buffers for one chain of sums: eight inputs, all still read after it, and the sum. A kernel
binds eight at most, so the chain is two kernels.
-/
private def sumOfEight
    (x : Eight #[4] Tensor)
  : EightAnd #[4] #[4] Tensor :=
  let sum := ((((((x.a + x.b) + x.c) + x.e) + x.f) + x.g) + x.h) + x.i
  { inputs := x, sum, reduced := sum }

/-- A fold of the sum of eight inputs: to take the sum in, it would bind nine buffers. -/
private def foldOfEight (x : Eight #[4] Tensor) : Leaf .i32 #[] Tensor :=
  ⟨(((((((x.a + x.b) + x.c) + x.e) + x.f) + x.g) + x.h) + x.i).sum⟩

/--
Two outputs of the sum of seven inputs. Neither fits the kernel of the sum, which would then bind
nine buffers, and both fit one kernel after it.
-/
private def twoOfSeven (x : Eight #[4] Tensor) : Pair .i32 #[4] #[4] Tensor :=
  let sum := (((((x.a + x.b) + x.c) + x.e) + x.f) + x.g) + x.h
  ⟨sum * 2, sum * 3⟩

/--
A fold of places over two axes, and seven inputs added to it. What the fold along the first axis
makes is a value to read, as each input is, so they do not all fit one kernel.
-/
private def sevenAndFold (x : Eight #[4] Tensor) : EightAnd #[4] #[] Tensor :=
  let fold : Tensor .i32 #[4] := (index #[4, 3, 5]).scatter .add #[4] (coordinate #[4, 3, 5] 0)
  let sum := ((((((fold + x.a) + x.b) + x.c) + x.e) + x.f) + x.g) + x.h
  { inputs := x, sum, reduced := 0 }

/--
A fold of a product whose operands something else reads too: only the product is computed as the
kernel folds, which loads the operands from the kernel that sums them on.
-/
private def cutByReduction
    (x : Eight #[2, 2] Tensor)
  : EightAnd #[2, 2] #[2] Tensor :=
  let left := x.a + x.b
  let right := x.c + x.e
  let reduced : Tensor Int32 #[2] := (left * right).reduce .add 1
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
private def hub (x : Hub Tensor) : Hub Tensor :=
  let across {n : Nat} (t : Tensor .i32 #[2]) : Tensor .i32 #[2, n] := t.insertBroadcast 1 n
  let small := x.small * x.small
  let wide := x.wide * x.wide
  let wider := x.wider * x.wider
  { small := small + picked wide 1 0 + picked wider 1 0
    wide := wide + across small
    wider := wider + across small }

private def hubInputs : Hub Value :=
  ⟨⟨#[1, 2], rfl⟩, ⟨#[1, 2, 3, 4, 5, 6], rfl⟩, ⟨#[1, 2, 3, 4, 5, 6, 7, 8], rfl⟩⟩

private def checkKernels (device : Runtime.Device) : IO Unit := do
  let unchanged {shape : Shape} : Eight shape Elements :=
    PyTree.map (fun _ _ values => values.toArray) (eights shape)
  check device "rowSumsPlusDiagonal" rowSumsPlusDiagonal [(twoByTwo, ⟨#[6, 41]⟩)]
  check device "sumOfEight" sumOfEight
    [(eights _, { inputs := unchanged, sum := #[36, 36, 36, 36], reduced := #[36, 36, 36, 36] })]
  check device "foldOfEight" foldOfEight [(eights _, ⟨#[144]⟩)]
  check device "twoOfSeven" twoOfSeven [(eights _, ⟨#[56, 56, 56, 56], #[84, 84, 84, 84]⟩)]
  check device "sevenAndFold" sevenAndFold
    [(eights _, { inputs := unchanged, sum := #[133, 358, 583, 808], reduced := #[0] })]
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
    (params target : Quadratic d Tensor)
  : Scalar d :=
  sumSquaredError params.weight target.weight

private def quadraticInputs
    {d : DType}
    [OfScientific d.Host]
    [Neg d.Host]
    {State : (DType → Shape → Type) → Type}
    (state : State Value)
  : StepInputs (Quadratic d) (Quadratic d) State Value :=
  { params := ⟨⟨#[3.0, -1.0], rfl⟩⟩, state, batch := ⟨⟨#[1.0, 1.0], rfl⟩⟩ }

private def sgdStep
    {d : DType}
    (rate : Scalar .f32)
    (inputs : StepInputs (Quadratic d) (Quadratic d) NoState Tensor)
  : StepOutputs d (Quadratic d) NoState Tensor :=
  (sgd rate).step quadraticLoss inputs

private def momentumStep
    {d : DType}
    (rate : Scalar .f32)
    (decay : Float)
    (inputs : StepInputs (Quadratic d) (Quadratic d) (MomentumState (Quadratic d)) Tensor)
  : (StepOutputs d (Quadratic d) (MomentumState (Quadratic d)) Tensor) :=
  (momentum rate decay).step quadraticLoss inputs

private structure AdamStep (F : DType → Shape → Type) where
  params : Leaf .f32 #[3] F
  state : AdamState (Leaf .f32 #[3]) F
deriving PyTree

private def adamOptimizer : Optimizer (Leaf .f32 #[3]) (AdamState (Leaf .f32 #[3])) :=
  adam ⟨0.1⟩

private def adamStep (inputs : AdamStep Tensor) : AdamStep Tensor :=
  let grads : Leaf .f32 #[3] Tensor := ⟨stack #v[5, -0.01, 1e-8] 0⟩
  let (params, state) := adamOptimizer.update inputs.params grads inputs.state
  { params, state }

private def firstAdamStep (params : Leaf .f32 #[3] Tensor) : AdamStep Tensor :=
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
  let ones : Leaf .f32 #[3] Value := ⟨⟨#[1, 1, 1], rfl⟩⟩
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
-- Training
--

/-- `count` steps in one program, of which each takes what the one before it made. -/
private def unrolled
    {d : DType}
    {P B State : (DType → Shape → Type) → Type}
    [PyTree P]
    [PyTree B]
    [PyTree State]
    (optimizer : Optimizer P State)
    (loss : P Tensor → B Tensor → Scalar d)
    (count : Nat)
    (inputs : StepInputs P B State Tensor)
  : StepOutputs d P State Tensor :=
  let { params, state, batch } := inputs
  (List.range count).foldl (init := { loss := 0, params, state }) fun { params, state, .. } _ =>
    optimizer.step loss { params, state, batch }

/-- Expect of `unrolled` what as many runs of one step give, each on what the last one made. -/
private def checkTraining
    {d : DType}
    {P B State : (DType → Shape → Type) → Type}
    [PyTree P]
    [PyTree B]
    [PyTree State]
    (device : Runtime.Device)
    (label : String)
    (optimizer : Optimizer P State)
    (loss : P Tensor → B Tensor → Scalar d)
    (inputs : StepInputs P B State Value)
  : IO Unit := do
  let step ← device.compile (optimizer.step loss)
  let { params, state, batch } ← put device inputs
  let start : StepOutputs d P State Buffer :=
    { loss := ← device.upload (Vector.replicate _ (DType.ofFloat 0)), params, state }
  for count in [0, 1, 5] do
    let stepped ← (List.range count).foldlM (init := start) fun { params, state, .. } _ =>
      step { params, state, batch }
    check device s!"{label} for {count} steps" (unrolled optimizer loss count)
      [(inputs, ← read stepped)]

private def checkTrainings (device : Runtime.Device) : IO Unit := do
  checkTraining device "momentumTrain" (momentum 0.25 0.5) (quadraticLoss (d := .f32))
    (quadraticInputs { velocity := ⟨⟨#[2, 0], rfl⟩⟩ })
  checkTraining device "momentumTrainFloat16" (momentum 0.25 0.5) (quadraticLoss (d := .f16))
    (quadraticInputs { velocity := ⟨⟨#[2, 0], rfl⟩⟩ })
  checkTraining device "mlpTrain" (sgd 1) mlpLoss
    { params := mlpInputs.params, state := {}, batch := mlpInputs.consts }

--
-- Plans
--

private def kernelsOf
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (f : I Tensor → O Tensor)
  : IO (Array Kernel) :=
  return (← IO.ofExcept (Program.stage f)).kernels

/-- Two values over one space, of which one reads the other. -/
private def sumAndSquare (x : Pair .i32 #[4] #[4] Tensor) : Pair .i32 #[4] #[4] Tensor :=
  let sum := x.first + x.second
  ⟨sum, sum * sum⟩

/-- Two values over one space that only read the same buffers. -/
private def sumAndDifference (x : Pair .i32 #[4] #[4] Tensor) : Pair .i32 #[4] #[4] Tensor :=
  ⟨x.first + x.second, x.first - x.second⟩

/--
A matmul reads its operand through a view that broadcasts it, so what computes the operand does not
go into the matmul's kernel, which would do so once for each column of the output.
-/
private def matmulOfRelu (x : Pair .i32 #[2, 2] #[2, 2] Tensor) : Leaf .i32 #[2, 2] Tensor :=
  ⟨matmul x.first.relu x.second⟩

/-- An axis of one element steps nowhere: a column picked and broadcast back is its buffer. -/
private def columnAndBack (x : Leaf .i32 #[3, 1] Tensor) : Leaf .i32 #[3, 1] Tensor :=
  let column : Tensor .i32 #[3] := picked x.leaf 1 0
  have back : Shape.insertAxis #[3] 1 1 = #[3, 1] := by simp [Shape.insertAxis]
  ⟨back ▸ column.insertBroadcast 1 1⟩

/-- A fold of a dozen maps, several read twice, of constants, places and two inputs. -/
private def foldOfMaps (x : Pair .i32 #[4] #[4] Tensor) : Leaf .i32 #[] Tensor :=
  let suite := (elemSuite x).leaf * coordinate #[4] 0
  ⟨(suite * suite + suite - 1).sum⟩

/-- Each fold computes this map for itself, which loads no more than what the map makes would. -/
private def foldsOfRelu (x : Leaf .i32 #[2, 3] Tensor) : Pair .i32 #[2] #[3] Tensor :=
  let relu := x.leaf.relu
  ⟨relu.reduce .add 1, relu.reduce .add 0⟩

/-- One kernel computes this map, which loads two values, for both of the folds. -/
private def foldsOfProduct (x : Pair .i32 #[2, 3] #[2, 3] Tensor) : Pair .i32 #[2] #[3] Tensor :=
  let product := x.first * x.second
  ⟨product.reduce .add 1, product.reduce .add 0⟩

/-- Two folds of one value along one axis, which one walk reads for both and carries both of. -/
private def sumAndGreatest (x : Leaf .i32 #[2, 3] Tensor) : Pair .i32 #[2] #[2] Tensor :=
  ⟨x.leaf.reduce .add 1, (x.leaf * x.leaf).reduce .max 1⟩

/-- A scan and a fold of what it leaves at each place, which one walk carries both of. -/
private def scanAndSum (x : Leaf .f32 #[4, 8] Tensor) : Pair .f32 #[4, 8] #[8] Tensor :=
  let reaching := (1 - x.leaf).productBefore 0
  ⟨reaching, (x.leaf * reaching).reduce .add 0⟩

/-- A map of what a scan leaves and of another value, which the walk computes as it goes. -/
private def scanThenMap (x : Pair .f32 #[4, 8] #[4, 8] Tensor) : Leaf .f32 #[4, 8] Tensor :=
  ⟨(1 - x.first).productBefore 0 * x.second⟩

/-- A map that reads nothing of a walk is no part of it, though one map reads what both make. -/
private def scanAndBystander (x : Pair .i32 #[30, 50] #[30, 50] Tensor)
  : Pair .i32 #[30, 50] #[30, 50] Tensor :=
  let doubled := x.second.shift 1 2 7 * 2
  ⟨x.first.sumBefore 1 + doubled, doubled.shift 1 2 7⟩

/-- A chain of maps that each load one value, and a fold of each of them. -/
private def foldedChain (count : Nat) (x : Leaf .i32 #[4] Tensor) : Leaf .i32 #[] Tensor :=
  let start : Tensor .i32 #[4] × Scalar .i32 := (x.leaf, 0)
  let (_, total) := (List.range count).foldl (init := start) fun (x, total) _ =>
    let next := x * 3 + 1
    (next, total + next.sum)
  ⟨total⟩

/-- A square and a negation of one input, which the kernel that adds them loads once. -/
private def squareAndNegation (x : Leaf .i32 #[4] Tensor) : Leaf .i32 #[4] Tensor :=
  ⟨x.leaf * x.leaf + -x.leaf⟩

/--
The negation of an input through two views that read alike, as one steps along its axis of one
element and the other does not. The kernel that takes both in has their products with another once.
-/
private def alikeTwice (x : Pair .i32 #[3, 1] #[3, 1] Tensor) : Leaf .i32 #[3, 1] Tensor :=
  let column : Tensor .i32 #[3] := picked x.first 1 0
  let again : Tensor .i32 #[3, 1] := column.insertBroadcast 1 1
  ⟨-x.first * x.second + -again * x.second⟩

/-- A coordinate along the last of two axes, which each thread works out for itself. -/
private def plusColumn (x : Leaf .i32 #[2, 3] Tensor) : Leaf .i32 #[2, 3] Tensor :=
  ⟨x.leaf + coordinate #[2, 3] 1⟩

/-- A parameter that the caller does not give: the first is of floats. -/
private def notGiven (_ : Leaf .f32 #[2] Tensor) : Leaf .i32 #[2] Tensor :=
  ⟨⟨.param 0, View.id #[2], View.InRange.id #[2]⟩⟩

#guard Program.stage notGiven matches .error _

/-- A scatter of a map, to places that maps work out. -/
private def scatterOfMaps (x : Pair .i32 #[4] #[4] Tensor) : Leaf .i32 #[8] Tensor :=
  ⟨(x.first * x.first + 1).scatter .add #[8] ((x.second + coordinate #[4] 0) % 8)⟩

private def checkFusion : IO Unit := do
  let expectKernels (label : String) (kernels : Array Kernel) (count : Nat) : IO Unit :=
    expect s!"{label} is {count} kernels, and not {kernels.size}" (kernels.size == count)
  expectKernels "matmulBiasRelu" (← kernelsOf (matmulBiasReluLeaf (d := .i32))) 1
  expectKernels "sumAndSquare" (← kernelsOf sumAndSquare) 1
  expectKernels "sumAndDifference" (← kernelsOf sumAndDifference) 2
  expectKernels "matmulOfRelu" (← kernelsOf matmulOfRelu) 2
  expectKernels "columnAndBack" (← kernelsOf columnAndBack) 0
  expectKernels "twoOfSeven" (← kernelsOf twoOfSeven) 2
  -- The pairs over more elements fuse first, and the small pair, which would block both, does not.
  expectKernels "hub" (← kernelsOf hub) 4
  -- The fold loads the two sums it multiplies, not the four inputs they are made of.
  let folds := (← kernelsOf cutByReduction).filter (·.loop.isSome)
  expect "one fold reads two sums" (folds.map (·.reads.length) == #[2])
  -- What maps make is only in the thread that reads it, and no constant or place is in a buffer.
  for (label, kernels) in
      [("foldOfMaps", ← kernelsOf foldOfMaps), ("scatterOfMaps", ← kernelsOf scatterOfMaps)] do
    expectKernels label kernels 1
    expect s!"{label} binds its inputs and its output"
      (kernels.all fun kernel => kernel.reads.length == 2 && kernel.writes.size == 1)
  let loads (kernel : Kernel) := kernel.expr.countP (· matches .load ..)
  expect "squareAndNegation is a kernel that loads once"
    ((← kernelsOf squareAndNegation).map loads == #[1])
  let column ← kernelsOf plusColumn
  expectKernels "plusColumn" column 1
  expect "plusColumn binds its input and its output"
    (column.all fun kernel => kernel.reads.length == 1 && kernel.writes.size == 1)
  let folds ← kernelsOf foldsOfRelu
  expectKernels "foldsOfRelu" folds 2
  expect "foldsOfRelu loads its input alone" (folds.all (·.reads.map (·.1) == [0]))
  expectKernels "foldsOfProduct" (← kernelsOf foldsOfProduct) 3
  -- Kernels that walk alike are one, whose walk carries what each did.
  for (label, kernels) in
      [("sumAndGreatest", ← kernelsOf sumAndGreatest), ("scanAndSum", ← kernelsOf scanAndSum)] do
    expectKernels label kernels 1
    expect s!"{label} carries two" (kernels.all (·.loop.any (·.carries.size == 2)))
  -- A map over the places of a walk is computed as it walks, and what it read has no buffer.
  let walked ← kernelsOf scanThenMap
  expectKernels "scanThenMap" walked 1
  expect "scanThenMap writes one value as it walks" (walked.all (·.makes.size == 1))
  expect "a walk computes no map that reads nothing of it"
    ((← kernelsOf scanAndBystander).all (·.loop.all (·.writes.size == 1)))
  -- A chain is not computed from its start for every fold.
  let size (kernels : Array Kernel) :=
    (kernels.map fun kernel => kernel.expr.size + kernel.loop.elim 0 (·.body.size)).sum
  expect "twice the chain is twice the work"
    (size (← kernelsOf (foldedChain 64)) < 3 * size (← kernelsOf (foldedChain 32)))
  -- One thread folds all that goes to a place, if views say where that is.
  for (label, kernels) in
      [ ("mlpGrad", ← kernelsOf (solve mlpLoss)), ("scatters", ← kernelsOf scatters)
      , ("spreadBackwards", ← kernelsOf spreadBackwards), ("sumsApart", ← kernelsOf sumsApart)
      , ("columnsLoss", ← kernelsOf (solve columnsLoss))
      , ("convolveLoss", ← kernelsOf (solve convolveLoss))
      , ("recurrenceLoss", ← kernelsOf (solve (recurrenceLoss false))) ] do
    expect s!"{label} takes no atomics" (kernels.all (·.writes.all (·.target matches .here)))
  let walk ← kernelsOf transmittance
  expectKernels "transmittance" walk 1
  expect "transmittance binds its input and its output" (walk.all (·.reads.length == 1))
  IO.println s!"Fusion: the gradient of an MLP is {(← kernelsOf (solve mlpLoss)).size} kernels"

/-- Constants picked by a mask, whose buffer is the only one that the kernel loads. -/
private def pickFloats (mask : Leaf .i32 #[4] Tensor) : Leaf .f32 #[4] Tensor :=
  ⟨Tensor.select mask.leaf 1.5 (-2.5)⟩

private def pickUnsigned (mask : Leaf .i32 #[4] Tensor) : Leaf .u32 #[4] Tensor :=
  ⟨Tensor.select mask.leaf 3 7⟩

private def maskInputs : Leaf .i32 #[4] Value :=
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
private def funnel (layers : Funnel Tensor) : Leaf .i32 #[2, 1] Tensor :=
  let two := (matmul layers.x layers.toTwo).relu
  let four := (matmul two layers.toFour).relu
  let eight := (matmul four layers.toEight).relu
  let three := (matmul eight layers.toThree).relu
  ⟨matmul three layers.toOne⟩

private def funnelInputs : Funnel Value where
  x := ⟨#[1, -2], rfl⟩
  toTwo := Vector.replicate _ 1
  toFour := Vector.replicate _ 1
  toEight := Vector.replicate _ 1
  toThree := Vector.replicate _ 1
  toOne := Vector.replicate _ 1

/--
A small value and then a large one, each made while a buffer of just its size is dead: those of the
two inputs. The small value takes the small buffer, though the large one comes before it, and so the
large value finds the large one.
-/
private def smallThenLarge (x : Pair .i32 #[4, 4] #[4] Tensor) : Leaf .i32 #[4, 4] Tensor :=
  let across : Tensor .i32 #[4, 4] := x.second.broadcast #[4]
  let sums : Tensor .i32 #[4] := (x.first * across).reduce .add 1
  let backwards := sums.slice #v[4] (fun | 0 => { start := 3, step := -1 }) + 1
  let rows : Tensor .i32 #[4, 4] := backwards.broadcast #[4]
  ⟨rows + coordinate #[4, 4] 0⟩

/--
A sum of `f16`s that a scatter makes and one kernel reads both in place and across: it cannot take
over the buffer of the wider words that the scatter added up in.
-/
private def symmetricHalves (x : Args (Leaf .f16 #[4]) (Leaf .i32 #[4]) Tensor)
  : Leaf .f16 #[2, 2] Tensor :=
  let sums := x.params.leaf.scatter .add #[2, 2] x.consts.leaf
  let flipped : Tensor .f16 #[2, 2] := sums.swapAxes 0 1
  ⟨sums + flipped⟩

private structure Rows (F : DType → Shape → Type) where
  matrix : F .i32 #[3, 3]
  sums : F .i32 #[3]
deriving PyTree

/-- A fold is added to the sums so far in place, and each matrix is read across for the next. -/
private def sumRows (rounds : Nat) (start : Rows Tensor) : Rows Tensor :=
  (List.range rounds).foldl (init := start) fun { matrix, sums } _ =>
    let rowSums : Tensor .i32 #[3] := matrix.reduce .add 1
    let flipped : Tensor .i32 #[3, 3] := matrix.swapAxes 0 1
    let across : Tensor .i32 #[3, 3] := sums.broadcast #[3]
    { matrix := flipped + across, sums := rowSums + sums }

private def rows : Rows Value :=
  ⟨⟨#[1, 2, 3, 4, 5, 6, 7, 8, 9], rfl⟩, ⟨#[1, 0, -1], rfl⟩⟩

/-- Scatters that each fold into a buffer that an earlier one did, which has to be cleared. -/
private def scatterRounds {d : DType} (rounds : Nat) (x : Leaf d #[3] Tensor)
  : Leaf d #[3] Tensor :=
  let places := coordinate #[3] 0 % 2
  ⟨(List.range rounds).foldl (init := x.leaf) fun sums _ =>
    (sums + x.leaf).scatter .add #[3] places⟩

/--
What sharing buffers across sizes and dtypes gives. A value takes a dead buffer of another size,
which grows if it must: the funnel's five values need two buffers besides its six inputs. A kernel
updates a dying operand of another dtype in place: a mask over the float it compares, and a float
or an unsigned integer over the mask that picks it.
-/
private def checkStorage : IO Unit := do
  let buffersOf {I O : (DType → Shape → Type) → Type} [PyTree I] [PyTree O]
      (f : I Tensor → O Tensor) : IO Nat := do
    pure (Plan.ofProgram (← IO.ofExcept (Program.stage f))).buffers.size
  let training := unrolled (momentum 0.25 0.5) (quadraticLoss (d := .f32))
  let counts :=
    [ ("funnel", ← buffersOf funnel, 8)
    , ("lessThanFloat32", ← buffersOf (lessThan (d := .f32)), 2)
    , ("smallThenLarge", ← buffersOf smallThenLarge, 3)
    , ("pickFloats", ← buffersOf pickFloats, 1)
    , ("pickUnsigned", ← buffersOf pickUnsigned, 1)
    -- However many rounds there are.
    , ("training", ← buffersOf (training 8), ← buffersOf (training 4))
    , ("sumRows", ← buffersOf (sumRows 9), ← buffersOf (sumRows 4)) ]
  for (label, buffers, expected) in counts do
    expect s!"{label} has {expected} buffers, and not {buffers}" (buffers == expected)

/-- What `foldedChain count` gives of 1, 0, 0 and 0. -/
private def chainOnHost (count : Nat) : Int32 :=
  let start : List Int32 × Int32 := ([1, 0, 0, 0], 0)
  ((List.range count).foldl (init := start) fun (xs, total) _ =>
    let next := xs.map (· * 3 + 1)
    (next, next.foldl (· + ·) total)).2

private def checkPlans (device : Runtime.Device) : IO Unit := do
  checkFusion
  checkStorage
  check device "sumAndSquare" sumAndSquare
    [(⟨⟨#[1, 2, 3, 4], rfl⟩, ⟨#[5, 6, 7, 8], rfl⟩⟩, ⟨#[6, 8, 10, 12], #[36, 64, 100, 144]⟩)]
  check device "columnAndBack" columnAndBack [(weights3Column, ⟨#[1, 2, 3]⟩)]
  check device "foldOfMaps" foldOfMaps
    [(⟨⟨#[4, -3, 0, 9], rfl⟩, ⟨#[1, 2, -2, 0], rfl⟩⟩, ⟨#[57842]⟩)]
  check device "foldsOfRelu" foldsOfRelu
    [(⟨⟨#[1, -2, 3, -4, 5, -6], rfl⟩⟩, ⟨#[4, 5], #[1, 5, 3]⟩)]
  check device "foldsOfProduct" foldsOfProduct
    [(⟨twoByThree.leaf, twoByThree.leaf⟩, ⟨#[14, 77], #[17, 29, 45]⟩)]
  check device "foldedChain" (foldedChain 40) [(⟨⟨#[1, 0, 0, 0], rfl⟩⟩, ⟨#[chainOnHost 40]⟩)]
  check device "sumAndGreatest" sumAndGreatest [(twoByThree, ⟨#[6, 15], #[9, 36]⟩)]
  let alphas := detFloat32 #[4, 8] 5
  let alpha (row column : Nat) := alphas.toArray[row * 8 + column]!
  let reaching (row column : Nat) : Float32 :=
    (List.range row).foldl (fun reaching before => (1 - alpha before column) * reaching) 1
  check device "scanThenMap" scanThenMap
    [(⟨alphas, alphas⟩,
      ⟨(Array.range 32).map fun place =>
        reaching (place / 8) (place % 8) * alpha (place / 8) (place % 8)⟩)]
  let grids := (detInt32 #[30, 50] 1, detInt32 #[30, 50] 2)
  check device "scanAndBystander" scanAndBystander
    [(⟨grids.1, grids.2⟩, byDefinition scanAndBystander #[grids.1.toArray, grids.2.toArray])]
  check device "scanAndSum" scanAndSum
    [(⟨alphas⟩,
      ⟨(Array.range 32).map fun place => reaching (place / 8) (place % 8),
        (Array.range 8).map fun column =>
          (List.range 4).foldl (fun sum row => sum + alpha row column * reaching row column) 0⟩)]
  check device "alikeTwice" alikeTwice
    [(⟨⟨#[1, 2, 3], rfl⟩, ⟨#[10, 20, 30], rfl⟩⟩, ⟨#[-20, -80, -180]⟩)]
  check device "scatterOfMaps" scatterOfMaps
    [(⟨⟨#[1, 2, 3, 4], rfl⟩, ⟨#[5, 5, 3, 2], rfl⟩⟩, ⟨#[0, 0, 0, 0, 0, 29, 5, 0]⟩)]
  check device "pickFloats" pickFloats [(maskInputs, ⟨#[1.5, -2.5, -2.5, 1.5]⟩)]
  check device "pickUnsigned" pickUnsigned [(maskInputs, ⟨#[3, 7, 7, 3]⟩)]
  check device "symmetricHalves" symmetricHalves
    [({ params := ⟨⟨#[1, 2, 3, 4], rfl⟩⟩, consts := ⟨⟨#[0, 1, 2, 3], rfl⟩⟩ }, ⟨#[2, 5, 5, 8]⟩)]
  check device "funnel" funnel [(funnelInputs, ⟨#[192, 0]⟩)]
  check device "smallThenLarge" smallThenLarge
    [ (⟨Vector.ofFn (Int32.ofNat ·.val), Vector.replicate _ 1⟩,
        ⟨#[55, 39, 23, 7, 56, 40, 24, 8, 57, 41, 25, 9, 58, 42, 26, 10]⟩) ]
  check device "sumRows 1" (sumRows 1) [(rows, ⟨#[2, 4, 6, 3, 5, 7, 4, 6, 8], #[7, 15, 23]⟩)]
  check device "sumRows 4" (sumRows 4)
    [(rows, ⟨#[101, 127, 153, 114, 140, 166, 127, 153, 179], #[196, 240, 284]⟩)]
  check device "scatterRounds" (scatterRounds (d := .i32) 5) [(weights3, ⟨#[24, 12, 0]⟩)]
  check device "scatterRoundsFloat32" (scatterRounds (d := .f32) 3)
    [(⟨⟨#[1, 2, 3], rfl⟩⟩, ⟨#[16, 8, 0]⟩)]

--
-- Large matmuls
--

private def matmulBiasReluShape
    {d : DType}
    {m k n : Nat}
    (inputs : Args (Pair d #[m, k] #[k, n]) (Leaf d #[n]) Tensor)
  : Leaf d #[m, n] Tensor :=
  let bias : Tensor d #[m, n] := inputs.consts.leaf.broadcast #[m]
  ⟨(matmul inputs.params.first inputs.params.second + bias).relu⟩

private def transposedMatmuls
    {d : DType}
    {m k n : Nat}
    (inputs : Pair d #[k, m] #[n, k] Tensor)
  : Leaf d #[m, n] Tensor :=
  -- Exercises col-major A^T @ B^T tile loads on both operands.
  let aT : Tensor d #[m, k] := inputs.first.swapAxes 0 1
  let bT : Tensor d #[k, n] := inputs.second.swapAxes 0 1
  ⟨matmul aT bT⟩

private def bmatmul4D
    {d : DType}
    {b0 b1 m k n : Nat}
    (inputs : Pair d (#[b0, b1] ++ #[m, k]) (#[b0, b1] ++ #[k, n]) Tensor)
  : Leaf d (#[b0, b1] ++ #[m, n]) Tensor :=
  ⟨bmatmul (batch := #[b0, b1]) inputs.first inputs.second⟩

private def broadcastBatchMatmul
    {d : DType}
    {b m k n : Nat}
    (inputs : Pair d (#[b] ++ #[m, k]) #[k, n] Tensor)
  : Leaf d (#[b] ++ #[m, n]) Tensor :=
  let wBcast : Tensor d (#[b] ++ #[k, n]) := inputs.second.broadcast #[b]
  ⟨bmatmul (batch := #[b]) inputs.first wBcast⟩

private def aliasedMatmul
    {d : DType}
    {n : Nat}
    (x : Leaf d #[n, n] Tensor)
  : Leaf d #[n, n] Tensor :=
  ⟨matmul x.leaf x.leaf⟩

private def mediumMatmulLoss
    (params : Pair .i32 #[19, 23] #[23, 17] Tensor)
    (c : Leaf .i32 #[19, 17] Tensor)
  : Scalar Int32 :=
  (matmul params.first params.second * c.leaf).sum

private def middleAxisReduce
    (x : Leaf .i32 #[5, 11, 7] Tensor)
  : Leaf .i32 (Shape.eraseAxis #[7, 11, 5] 1) Tensor :=
  let swapped : Tensor Int32 #[7, 11, 5] := x.leaf.swapAxes 0 2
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

/-- Matmuls with odd sizes, transposes, batches, aliasing, maps fused after them, and gradients. -/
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
  : P Value :=
  let leaf (d : DType) (shape : Shape) : StateM StdGen (Value d shape) :=
    Vector.ofFnM fun _ => modifyGet fun random =>
      let (n, random) := randNat random 0 (2 ^ 24)
      (DType.ofFloat (low + (high - low) * n.toFloat / (2 ^ 24 : Float)), random)
  Id.run ((PyTree.generateM fun d shape _ => leaf d shape).run' (mkStdGen seed))

/-- The leaves of `P`, numbered in traversal order. -/
private def leafNumbers (P : (DType → Shape → Type) → Type) [PyTree P] : P fun _ _ => Nat :=
  Id.run ((PyTree.generateM (M := StateM Nat) fun _ _ _ =>
    modifyGet fun next => (next, next + 1)).run' 0)

/-- The sum, over every element of every leaf, of the product of that of `a` and that of `b`. -/
private def treeDot {P : (DType → Shape → Type) → Type} [PyTree P] (a : P Elements) (b : P Value)
  : Float :=
  let products : P fun _ _ => Float := PyTree.zipWith (fun _ _ a b =>
    (a.zipWith (fun x y => DType.toFloat x * DType.toFloat y) b.toArray).foldl (· + ·) 0) a b
  (PyTree.toList (fun _ _ product => product) products).foldl (· + ·) 0

/--
That the gradient of `loss` at `inputs` is its slope. Along a random direction in each leaf of its
parameters in turn, the slope that the gradient predicts is that between the losses a `step` either
way: to within `tolerance` of it, and what rounding each loss to 32 bits can add.
-/
private def checkGradient
    {P C : (DType → Shape → Type) → Type}
    [PyTree P]
    [PyTree C]
    (device : Runtime.Device)
    (label : String)
    (loss : P Tensor → C Tensor → Scalar .f32)
    (inputs : Args P C Value)
    (step tolerance : Float)
  : IO Unit := do
  let valued ← device.compile (O := Leaf .f32 #[]) fun (args : Args P C Tensor) =>
    ⟨loss args.params args.consts⟩
  let gradient := (← run device (solve loss) inputs).grads
  let directions := randomTree P 11 (-1) 1
  for leaf in [0:(PyTree.tys P).length] do
    let direction : P Value := PyTree.zipWith (fun _ _ number values =>
      if number == leaf then values else Vector.replicate _ (DType.ofFloat 0))
      (leafNumbers P) directions
    let lossAlong (distance : Float) : IO Float := do
      let params : P Value := PyTree.zipWith (fun _ _ values direction =>
        values.zipWith (fun x v =>
          DType.ofFloat (DType.toFloat x + distance * DType.toFloat v)) direction)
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
private def splatCamera : Splat.Camera Value :=
  { rotation := #v[0.8, 0, -0.6, 0, 1, 0, 0.6, 0, 0.8]
    translation := #v[0.3, 0.2, 4]
    focal := #v[48, 50]
    centre := #v[16, 15] }

/-- Tiles that each have room for every splat, though few splats reach every tile. -/
private def splatTiles : Splat.Tiles :=
  { size := 8, capacity := 6 }

/-- Blocks of two of those by two, which list what theirs choose from. -/
private def splatBlocks : Splat.Blocks :=
  { side := 2, capacity := 6 }

/-- Six Gaussians near the origin, each a few pixels wide to a camera 4 away. -/
private def splatGaussians (seed : Nat) : Splat.Gaussians 6 Value :=
  let between (low high : Float) := randomTree (Splat.Gaussians 6) seed low high
  { means := (between (-0.6) 0.6).means
    logScales := (between (-1.9) (-0.9)).logScales
    rotations := (between (-1) 1).rotations
    opacities := (between (-1) 1.5).opacities
    colors := (between (-1.5) 1.5).colors }

private abbrev SplatArgs : (DType → Shape → Type) → Type :=
  Args (Splat.Gaussians 6) (Splat.Shot splatSize)

private def splatImages (args : SplatArgs Tensor)
  : Pair .f32 #[splatSize.height, splatSize.width, 3] #[splatSize.height, splatSize.width, 3]
      Tensor :=
  let splats := Splat.project splatSize args.consts.camera args.params
  ⟨Splat.render splatSize splats, Splat.renderTiles splatSize splatBlocks splatTiles splats⟩

private def tiledRenderer : Splat.Renderer splatSize 6 :=
  Splat.renderTiles splatSize splatBlocks splatTiles

private def denseLoss
    (gaussians : Splat.Gaussians 6 Tensor)
    (shot : Splat.Shot splatSize Tensor)
  : Scalar .f32 :=
  Splat.shotLoss (Splat.render splatSize) gaussians shot

private def tiledLoss
    (gaussians : Splat.Gaussians 6 Tensor)
    (shot : Splat.Shot splatSize Tensor)
  : Scalar .f32 :=
  Splat.shotLoss tiledRenderer gaussians shot

/--
Rows for density control to work on: a small Gaussian, a large one and two more small ones, a row
that holds none, and a faint one.
-/
private def crowd : Splat.Gaussians 6 Value :=
  let rows {width : Nat} (value : Nat → Nat → Float) : Value .f32 #[6, width] :=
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
private def controlled (args : Args (Splat.Gaussians 6) (Leaf .f32 #[6]) Tensor)
  : Splat.Model 6 Tensor :=
  Splat.Density.apply {} { Splat.Model.untrained args.params with
    state := PyTree.generate fun _ _ _ => 1
    pull := args.consts.leaf * 4
    pulls := 4 }

private def checkDensity (device : Runtime.Device) : IO Unit := do
  let control ← device.compile controlled
  let crowdAfter (pulls : Value .f32 #[6]) : IO (Splat.Model 6 Elements) := do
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
private def beside : Splat.Gaussians 2 Value :=
  { means := ⟨#[-0.18, 0, -4.74, -0.3, 0, -4.9], rfl⟩
    logScales := Vector.replicate _ (Float.log 0.01).toFloat32
    rotations := ⟨#[1, 0, 0, 0, 1, 0, 0, 0], rfl⟩
    opacities := ⟨#[0, 0], rfl⟩
    colors := Vector.replicate _ 0 }

private def splatsOf (args : Args (Splat.Gaussians 2) Splat.Camera Tensor)
  : Leaf .f32 #[2, Splat.GaussianAttribute.count] Tensor :=
  ⟨Splat.project splatSize args.consts args.params⟩

/-- One pixel that a red splat covers, and a blue one nearer the camera, each half opaque. -/
private def redBehindBlue (_ : NoState Tensor) : Leaf .f32 #[1, 1, 3] Tensor :=
  ⟨Splat.render { width := 1, height := 1 } (Splat.splatTable (n := 2) fun
    | .x | .y | .opacity => 0.5
    | .a | .c => 1
    | .red => stack #v[1, 0] 0
    | .blue => stack #v[0, 1] 0
    | .depth => stack #v[2, 1] 0
    | _ => 0)⟩

private def lossOfGreys (x : Pair .f32 #[12, 12] #[12, 12] Tensor)
  : Leaf .f32 #[] Tensor :=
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
  let noise : Leaf .f32 #[splatSize.height, splatSize.width, 3] Value := randomTree _ 5 0 1
  let args : SplatArgs Value :=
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
  let stepFrom (model : Splat.Model 6 Tensor → Splat.Model 6 Tensor) :=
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
  let rows {width : Nat} (held : Vector Float32 width) : Value .f32 #[3, width] :=
    Vector.ofFn fun i => if i.val / width == 1 then held.toArray[i.val % width]! else 9
  let gaussians : Splat.Gaussians 3 Value :=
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

/-- `tests [count]` checks `count` random remaps, as many random programs, and all else. -/
def main (args : List String) : IO Unit := do
  let device ← Runtime.Device.create
  IO.println s!"running on {← device.name}"
  checkArithmetic device
  checkGradients device
  checkViews device
  checkMath device
  checkIndexed device
  let count := (args.findSome? String.toNat?).getD 100
  (checkRemaps device count).run' (mkStdGen 1)
  checkPrograms device count
  checkScans device
  checkImages device
  checkKernels device
  checkOptimizers device
  checkTrainings device
  checkPlans device
  checkMatmuls device
  checkDensity device
  checkSplat device
  checkCapture device
  checkPly device
  IO.println "All tests passed!"

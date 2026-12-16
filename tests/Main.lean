import Glean
import FuseProof

open Glean.Tensor Glean.Transforms Glean.Lower Glean.Lower.Vulkan Glean.ML

--
-- Helpers
--

private structure Leaf (shape : Shape) (F : Shape → Type) where
  leaf : F shape
deriving PyTree

private structure Pair (s t : Shape) (F : Shape → Type) where
  first : F s
  second : F t
deriving PyTree

private structure Args (P C : (Shape → Type) → Type) (F : Shape → Type) where
  params : P F
  consts : C F
deriving PyTree

private structure Solution (P : (Shape → Type) → Type) (F : Shape → Type) where
  loss : F #[]
  grads : P F
deriving PyTree

private def evalCpu
    {d : DType}
    [NumericDType d]
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (f : I (Tensor d) → Stage (O (Tensor d)))
    (inputs : I (Value d.Host))
  : Option (O fun _ => Array d.Host) :=
  let result : Except String (O fun _ => Array d.Host) := do
    let program ← Program.stage f
    let out ← Interp.run program inputs
    pure (PyTree.map (fun _ v => v.toArray) out)
  result.toOption

--
-- Operations
--

private def reluBias
    (inputs : Pair #[2, 2] #[2] (Tensor .i32))
  : Stage (Tensor .i32 #[2, 2]) := do
  let b : Tensor .i32 #[2, 2] ← inputs.second.broadcast #[2]
  (← inputs.first + b).relu

private def reluBiasInputs : Pair #[2, 2] #[2] (Value Int32) :=
  ⟨⟨#[1, -3, 2, 0], rfl⟩, ⟨#[-1, 2], rfl⟩⟩

private def reluBiasLeaf
    (inputs : Pair #[2, 2] #[2] (Tensor .i32))
  : Stage (Leaf #[2, 2] (Tensor .i32)) := do
  pure ⟨← reluBias inputs⟩

private def reluBiasTransposedLeaf
    (inputs : Pair #[2, 2] #[2] (Tensor .i32))
  : Stage (Leaf (Shape.swapAxes #[2, 2] 0 1) (Tensor .i32)) := do
  pure ⟨← (← reluBias inputs).swapAxes 0 1⟩

#guard (evalCpu reluBiasLeaf reluBiasInputs).map (·.leaf) == some #[0, 0, 1, 2]
#guard (evalCpu reluBiasTransposedLeaf reluBiasInputs).map (·.leaf) == some #[0, 1, 0, 2]

/-- Reducing `max` over an empty axis fails, unless lowering prunes it as undemanded. -/
private def failingMax : Stage (Tensor .i32 (Shape.eraseAxis #[0] 0)) := do
  let empty : Tensor .i32 #[0] ← literal ⟨#[], rfl⟩
  empty.reduce .max 0

private def unusedFailingMax
    (inputs : Pair #[2, 2] #[2] (Tensor .i32))
  : Stage (Leaf #[2, 2] (Tensor .i32)) := do
  let _ ← failingMax
  pure ⟨← reluBias inputs⟩

#guard (evalCpu (O := Leaf _) (fun _ => do pure ⟨← failingMax⟩) reluBiasInputs).isNone
#guard (evalCpu unusedFailingMax reluBiasInputs).map (·.leaf) == some #[0, 0, 1, 2]

private def matmulLeaf
    {d : DType}
    [NumericDType d]
    {m k n : Nat}
    (inputs : Pair #[m, k] #[k, n] (Tensor d))
  : Stage (Leaf #[m, n] (Tensor d)) := do
  pure ⟨← matmul inputs.first inputs.second⟩

private def bmatmulLeaf
    (inputs : Pair (#[2] ++ #[1, 2]) (#[2] ++ #[2, 1]) (Tensor .i32))
  : Stage (Leaf (#[2] ++ #[1, 1]) (Tensor .i32)) := do
  pure ⟨← bmatmul inputs.first inputs.second⟩

private def matmulIntInputs : Pair #[2, 2] #[2, 2] (Value Int32) :=
  ⟨⟨#[1, 2, 3, 4], rfl⟩, ⟨#[5, 6, 7, 8], rfl⟩⟩

private def matmulF32Inputs : Pair #[1, 2] #[2, 2] (Value Float32) :=
  ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩

private def matmulF16Inputs : Pair #[2, 3] #[3, 2] (Value Float16) :=
  ⟨⟨#[1.5, -2.0, 0.25, 0.1, 3.0, -0.5], rfl⟩,
   ⟨#[2.0, 0.5, -1.0, 3.0, 4.0, -0.25], rfl⟩⟩

private def matmulBF16Inputs : Pair #[2, 3] #[3, 2] (Value BFloat16) :=
  ⟨⟨#[1.5, -2.0, 0.25, 0.1, 3.0, -0.5], rfl⟩,
   ⟨#[2.0, 0.5, -1.0, 3.0, 4.0, -0.25], rfl⟩⟩

private def bmatmulIntInputs : Pair (#[2] ++ #[1, 2]) (#[2] ++ #[2, 1]) (Value Int32) :=
  ⟨⟨#[1, 2, 5, 6], rfl⟩, ⟨#[3, 4, 7, 8], rfl⟩⟩

#guard (evalCpu (d := .i32) matmulLeaf matmulIntInputs).map (·.leaf) == some #[19, 22, 43, 50]
#guard (evalCpu (d := .f32) matmulLeaf matmulF32Inputs).map (·.leaf) == some #[4.0, 6.0]
#guard (evalCpu (d := .f16) matmulLeaf matmulF16Inputs).map (·.leaf) ==
  some #[6.0, -5.3125, -4.80078125, 9.171875]
#guard (evalCpu (d := .bf16) matmulLeaf matmulBF16Inputs).map (·.leaf) ==
  some #[6.0, -5.3125, -4.8125, 9.1875]
#guard (evalCpu bmatmulLeaf bmatmulIntInputs).map (·.leaf) == some #[11, 83]

private def elemSuite
    {d : DType}
    [NumericDType d]
    (inputs : Pair #[4] #[4] (Tensor d))
  : Stage (Leaf #[4] (Tensor d)) := do
  let a := inputs.first
  let b := inputs.second
  let sum ← a + b
  let diff ← a - b
  let prod ← sum * diff
  let quot : Tensor d #[4] ← prod / (← (← b.unary .abs) + (← fill (d := d) #[4] Datatype.one))
  let scaled ← (← quot.relu) + (← (← a.neg).unary .sign)
  pure ⟨scaled⟩

private def elemF16Inputs : Pair #[4] #[4] (Value Float16) :=
  ⟨⟨#[0.1, -1.5, 3.25, 0.0], rfl⟩, ⟨#[0.2, 0.3, -2.5, 1.0], rfl⟩⟩

private def elemBF16Inputs : Pair #[4] #[4] (Value BFloat16) :=
  ⟨⟨#[0.1, -1.5, 3.25, 0.0], rfl⟩, ⟨#[0.2, 0.3, -2.5, 1.0], rfl⟩⟩

private def elemBF16TieInputs : Pair #[4] #[4] (Value BFloat16) :=
  ⟨⟨#[1.0, 1.0078125, 3.0, -0.333], rfl⟩,
   ⟨#[BFloat16.ofBits 0x3C00, BFloat16.ofBits 0x3C00, 7.0, 0.667], rfl⟩⟩

private def matmulBiasReluLeaf
    {d : DType}
    [NumericDType d]
    (inputs : Args (Pair #[2, 3] #[3, 2]) (Leaf #[2]) (Tensor d))
  : Stage (Leaf #[2, 2] (Tensor d)) := do
  let bias : Tensor d #[2, 2] ← inputs.consts.leaf.broadcast #[2]
  pure ⟨← (← (← matmul inputs.params.first inputs.params.second) + bias).relu⟩

private def matmulBiasReluF16Inputs :
    Args (Pair #[2, 3] #[3, 2]) (Leaf #[2]) (Value Float16) :=
  { params := matmulF16Inputs, consts := ⟨⟨#[-1.0, 6.0], rfl⟩⟩ }

private def matmulBiasReluBF16Inputs :
    Args (Pair #[2, 3] #[3, 2]) (Leaf #[2]) (Value BFloat16) :=
  { params := matmulBF16Inputs, consts := ⟨⟨#[-1.0, 6.0], rfl⟩⟩ }

private def matmulTransposedLeaf
    {d : DType}
    [NumericDType d]
    (inputs : Pair #[2, 3] #[3, 2] (Tensor d))
  : Stage (Leaf (Shape.swapAxes #[2, 2] 0 1) (Tensor d)) := do
  pure ⟨← (← matmul inputs.first inputs.second).swapAxes 0 1⟩

--
-- LMS algebra: staged lambdas, Elgot `iter`, `if_`, `matchSum`, mixed dtypes, scope checks
--

/-- Beta-reduction of explicit `Stage.lam` / `Stage.app` through `Program.stage` and `Vulkan`. -/
private def stagedLamBiasRelu
    (inputs : Pair #[2, 2] #[2] (Tensor .i32))
  : Stage (Leaf #[2, 2] (Tensor .i32)) := do
  let act ← Stage.lam (a := .tensor .i32 #[2, 2]) (b := .tensor .i32 #[2, 2]) fun x => do
    let b : Tensor .i32 #[2, 2] ← inputs.second.broadcast #[2]
    let sum : Tensor .i32 #[2, 2] ← x + b
    sum.relu
  pure ⟨← Stage.app act inputs.first⟩

#guard (evalCpu stagedLamBiasRelu reluBiasInputs).map (·.leaf) == some #[0, 0, 1, 2]

/-- Tail-recursive sum `0 + 1 + ... + (n - 1)` via Elgot `iter`. -/
private def sumToStage (n : Scalar .u32) : Stage (Scalar .u32) := do
  let zero ← Scalar.lit (d := .u32) 0
  let one ← Scalar.lit (d := .u32) 1
  iter (init := (zero, zero)) fun (i, acc) => do
    if_ (← i <. n)
      (then_ := do
        let nextI ← i + one
        let nextAcc ← acc + i
        recur (nextI, nextAcc))
      (else_ := done acc)

private def sumToTerm : Except String (Term [] (.fn (.tensor .u32 #[]) (.tensor .u32 #[]))) :=
  stageFn sumToStage

private def evalU32Scalar
    (term? : Except String (Term [] (.fn (.tensor .u32 #[]) (.tensor .u32 #[]))))
    (x : UInt32)
  : Option UInt32 :=
  (do
    let term ← term?
    let out ← term.evalClosed ⟨#[x], rfl⟩
    pure out[0]).toOption

#guard evalU32Scalar sumToTerm 0 == some 0
#guard evalU32Scalar sumToTerm 1 == some 0
#guard evalU32Scalar sumToTerm 10 == some 45
#guard evalU32Scalar sumToTerm 100 == some 4950

/-- Euclidean GCD via subtraction, exercising multiple `recur` sites in nested `if_`. -/
private def gcdStage (ab : Scalar .u32 × Scalar .u32) : Stage (Scalar .u32) :=
  iter (init := ab) fun (a, b) => do
    if_ (← a ==. b)
      (then_ := done a)
      (else_ :=
        if_ (← a <. b)
          (then_ := do recur (a, ← b - a))
          (else_ := do recur (← a - b, b)))

private def gcdTerm :
    Except String
      (Term [] (.fn (Ty.pair (.tensor .u32 #[]) (.tensor .u32 #[])) (.tensor .u32 #[]))) :=
  stageFn gcdStage

private def evalGcd (a b : UInt32) : Option UInt32 :=
  (do
    let term ← gcdTerm
    let out ← term.evalClosed (⟨#[a], rfl⟩, ⟨#[b], rfl⟩, PUnit.unit)
    pure out[0]).toOption

#guard evalGcd 48 18 == some 6
#guard evalGcd 1071 462 == some 21
#guard evalGcd 17 13 == some 1

/--
3DGS-style transmittance compositing loop mixing `UInt32`, `Float32`, and `Bool` with both a
skip (`continue`) branch and an early-exit (`break`) branch.
-/
private def transmittanceStage
    (args : Scalar .u32 × (Scalar .u32 × (Scalar .f32 × Scalar .f32)))
  : Stage (Scalar .f32) := do
  let (n, (skipK, (alpha, eps))) := args
  let zeroU ← Scalar.lit (d := .u32) 0
  let oneU ← Scalar.lit (d := .u32) 1
  let zeroF ← Scalar.lit (d := .f32) 0.0
  let oneF ← Scalar.lit (d := .f32) 1.0
  iter (init := (zeroU, (zeroF, oneF))) fun (k, (color, tr)) => do
    if_ (← k <. n)
      (then_ := do
        let nextK ← k + oneU
        if_ (← k ==. skipK)
          (then_ := recur (nextK, (color, tr)))
          (else_ := do
            let contrib ← tr * alpha
            let nextColor ← color + contrib
            let nextTr ← tr * (← oneF - alpha)
            if_ (← nextTr <. eps)
              (then_ := done nextColor)
              (else_ := recur (nextK, (nextColor, nextTr)))))
      (else_ := done color)

private def transmittanceTerm :
    Except String (Term [] (.fn
      (Ty.pair (.tensor .u32 #[])
        (Ty.pair (.tensor .u32 #[]) (Ty.pair (.tensor .f32 #[]) (.tensor .f32 #[]))))
      (.tensor .f32 #[]))) :=
  stageFn transmittanceStage

private def mkScalarVal {d : DType} (x : d.Host) : Value d.Host #[] :=
  ⟨#[x], rfl⟩

private def mkTransmittanceInput
    (n skipK : UInt32)
    (alpha eps : Float32)
  : Ty.Denote
      (Ty.pair (.tensor .u32 #[])
        (Ty.pair (.tensor .u32 #[]) (Ty.pair (.tensor .f32 #[]) (.tensor .f32 #[])))) :=
  (mkScalarVal (d := .u32) n,
    (mkScalarVal (d := .u32) skipK,
      (mkScalarVal (d := .f32) alpha, mkScalarVal (d := .f32) eps, PUnit.unit), PUnit.unit),
    PUnit.unit)

private def evalTransmittance (n skipK : UInt32) (alpha eps : Float32) : Option Float32 :=
  (do
    let term ← transmittanceTerm
    let out ← term.evalClosed (mkTransmittanceInput n skipK alpha eps)
    pure out[0]).toOption

-- alpha = 0.5, eps = 0.2: step 0 -> c=0.5, T=0.5; step 1 skipped; step 2 -> c=0.75, T=0.25;
-- step 3 -> c=0.875, T=0.125 < 0.2 -> early break before n=10!
#guard evalTransmittance 10 1 0.5 0.2 == some 0.875
#guard evalTransmittance 0 1 0.5 0.2 == some 0.0

/-- Tagged union (`Ty.sum` + `matchSum` / `Builtin.case`) with mixed branch payloads. -/
private def taggedUnionStage (x : Scalar .i32) : Stage (Scalar .i32) := do
  let zero ← Scalar.lit (d := .i32) 0
  let ten ← Scalar.lit (d := .i32) 10
  let two ← Scalar.lit (d := .i32) 2
  let tagged : Rep (.sum (.tensor .i32 #[]) (.tensor .i32 #[])) ←
    if_ (← x <. zero)
      (then_ := do recur (β := Scalar .i32) (← x.neg))
      (else_ := do done (α := Scalar .i32) (← x + ten))
  matchSum (α := Scalar .i32) (β := Scalar .i32) tagged
    (onLeft := fun a => a * two)
    (onRight := fun b => b + two)

private def taggedUnionTerm :
    Except String (Term [] (.fn (.tensor .i32 #[]) (.tensor .i32 #[]))) :=
  stageFn taggedUnionStage

private def evalI32Scalar
    (term? : Except String (Term [] (.fn (.tensor .i32 #[]) (.tensor .i32 #[]))))
    (x : Int32)
  : Option Int32 :=
  (do
    let term ← term?
    let out ← term.evalClosed ⟨#[x], rfl⟩
    pure out[0]).toOption

#guard evalI32Scalar taggedUnionTerm (-3) == some 6
#guard evalI32Scalar taggedUnionTerm 5 == some 17

/-- Elaboration rejects any `Rep` whose de Bruijn level escapes an inner scope. -/
private def escapedScopeTerm :
    Except String (Term [] (.fn (.tensor .u32 #[]) (.tensor .u32 #[]))) :=
  stageTerm fun _ => pure ⟨42⟩

#guard escapedScopeTerm.isOk == false

--
-- Gradients
--

private def solve
    {d : DType}
    [NumericDType d]
    {P C : (Shape → Type) → Type}
    [PyTree P]
    [PyTree C]
    (f : P (Tensor d) → C (Tensor d) → Stage (Scalar d))
    (args : Args P C (Tensor d))
  : Stage (Solution P (Tensor d)) := do
  let loss ← f args.params args.consts
  let grads ← grad loss args.params
  pure { loss, grads }

private structure Mlp (F : Shape → Type) where
  x : F #[2, 2]
  wEnc : F #[2, 2]
  bEnc : F #[2]
  wProj : F #[2, 2]
  wOut : F #[2, 1]
  bOut : F #[1]
deriving PyTree

private def mlpLoss
    (m : Mlp (Tensor .i32))
    (y : Leaf #[2, 1] (Tensor .i32))
  : Stage (Scalar .i32) := do
  let bEnc : Tensor .i32 #[2, 2] ← m.bEnc.broadcast #[2]
  let enc ← (← (← matmul m.x m.wEnc) + bEnc).relu
  let proj ← matmul enc m.wProj
  let bOut : Tensor .i32 #[2, 1] ← m.bOut.broadcast #[2]
  let diff ← (← (← matmul proj m.wOut) + bOut) - y.leaf
  (← diff * diff).sum

private def mlpInputs : Args Mlp (Leaf #[2, 1]) (Value Int32) := {
  params := {
    x := ⟨#[1, 1, 0, -1], rfl⟩
    wEnc := ⟨#[1, -1, 2, 1], rfl⟩
    bEnc := ⟨#[0, -2], rfl⟩
    wProj := ⟨#[1, 1, 0, 2], rfl⟩
    wOut := ⟨#[3, -1], rfl⟩
    bOut := ⟨#[1], rfl⟩ }
  consts := ⟨⟨#[4, 0], rfl⟩⟩ }

private def mlp : Option (Solution Mlp fun _ => Array Int32) :=
  evalCpu (solve mlpLoss) mlpInputs

#guard mlp.map (·.loss) == some #[10]
#guard mlp.map (·.grads.x) == some #[12, 24, 0, 0]
#guard mlp.map (·.grads.wEnc) == some #[12, 0, 12, 0]
#guard mlp.map (·.grads.bEnc) == some #[12, 0]
#guard mlp.map (·.grads.wProj) == some #[54, -18, 0, 0]
#guard mlp.map (·.grads.wOut) == some #[18, 18]
#guard mlp.map (·.grads.bOut) == some #[8]

private def sharedLoss
    (params : Pair #[2] #[2] (Tensor .i32))
    (c : Leaf #[2] (Tensor .i32))
  : Stage (Scalar .i32) := do
  let x := params.first
  (← (← x * x) + (← x * c.leaf)).sum

private def sharedInputs : Args (Pair #[2] #[2]) (Leaf #[2]) (Value Int32) :=
  { params := ⟨⟨#[3, -2], rfl⟩, ⟨#[5, 5], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def shared : Option (Solution (Pair #[2] #[2]) fun _ => Array Int32) :=
  evalCpu (solve sharedLoss) sharedInputs

#guard shared.map (·.grads.first) == some #[7, -3]
#guard shared.map (·.grads.second) == some #[0, 0]

private def matmulLoss
    {d : DType}
    [NumericDType d]
    (params : Pair #[1, 2] #[2, 2] (Tensor d))
    (c : Leaf #[1, 2] (Tensor d))
  : Stage (Scalar d) := do
  (← (← matmul params.first params.second) * c.leaf).sum

private def matmulLossInputs : Args (Pair #[1, 2] #[2, 2]) (Leaf #[1, 2]) (Value Float32) :=
  { params := ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def matmulLossF16Inputs : Args (Pair #[1, 2] #[2, 2]) (Leaf #[1, 2]) (Value Float16) :=
  { params := ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def matmulLossBF16Inputs : Args (Pair #[1, 2] #[2, 2]) (Leaf #[1, 2]) (Value BFloat16) :=
  { params := ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def matmulGrads : Option (Solution (Pair #[1, 2] #[2, 2]) fun _ => Array Float32) :=
  evalCpu (solve (d := .f32) matmulLoss) matmulLossInputs

#guard matmulGrads.map (·.grads.first) == some #[2.0, 3.5]
#guard matmulGrads.map (·.grads.second) == some #[1.5, 1.5, 2.0, 2.0]
#guard (evalCpu (solve (d := .f16) matmulLoss) matmulLossF16Inputs).map (·.grads.first) ==
  some #[2.0, 3.5]
#guard (evalCpu (solve (d := .bf16) matmulLoss) matmulLossBF16Inputs).map (·.grads.first) ==
  some #[2.0, 3.5]

private def emptyLoss
    (x : Leaf #[3, 0] (Tensor .i32))
    (_ : Leaf #[] (Tensor .i32))
  : Stage (Scalar .i32) :=
  x.leaf.sum

private def emptyInputs : Args (Leaf #[3, 0]) (Leaf #[]) (Value Int32) :=
  { params := ⟨⟨#[], rfl⟩⟩, consts := ⟨⟨#[0], rfl⟩⟩ }

#guard (evalCpu (solve emptyLoss) emptyInputs).map
  (fun s => (s.loss, s.grads.leaf)) == some (#[0], #[])

--
-- Optimizers
--

private structure Quadratic (F : Shape → Type) where
  weight : F #[2]
deriving PyTree

private def quadraticLoss
    (params target : Quadratic (Tensor .f32))
  : Stage (Scalar .f32) :=
  sumSquaredError params.weight target.weight

private def quadraticInputs
    {State : (Shape → Type) → Type}
    (state : State (Value Float32))
  : StepInputs Quadratic Quadratic State (Value Float32) :=
  { params := ⟨⟨#[3, -1], rfl⟩⟩, state, batch := ⟨⟨#[1, 1], rfl⟩⟩ }

private def sgdOpt : Optimizer .f32 Quadratic NoState :=
  sgd (0.25 : Float32)

private def momentumOpt : Optimizer .f32 Quadratic (MomentumState Quadratic) :=
  momentum (0.25 : Float32) 0.5

#guard (evalCpu (sgdOpt.step quadraticLoss)
  (quadraticInputs sgdOpt.init)).map (·.params.weight) == some #[2, 0]
#guard (evalCpu (momentumOpt.step quadraticLoss)
  (quadraticInputs { velocity := ⟨⟨#[2, 0], rfl⟩⟩ })).map (·.params.weight) == some #[1.75, 0]

--
-- Vulkan differential tests against `Interp` and `Term.evalClosed`
--

private def checkGpuMatchesCpu
    {d : DType}
    [NumericDType d]
    [GpuScalar d.Host]
    [BEq d.Host]
    [ToString d.Host]
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (ctx : Context)
    (label : String)
    (f : I (Tensor d) → Stage (O (Tensor d)))
    (batches : List (I (Value d.Host)))
  : IO Unit := do
  let program ← IO.ofExcept (Program.stage f)
  let fused := program.fuse
  let execUnfused ← Vulkan.compile ctx program
  let execFused ← Vulkan.compile ctx fused
  for (inputs, idx) in batches.zipIdx do
    let cpuOut ← IO.ofExcept (Interp.run program inputs)
    let cpuFusedOut ← IO.ofExcept (Interp.run fused inputs)
    let gpuUnfusedOut ← execUnfused.run inputs
    let gpuFusedOut ← execFused.run inputs
    let cpuLeaves := PyTree.toList (fun _ v => v.toArray) cpuOut
    let cpuFusedLeaves := PyTree.toList (fun _ v => v.toArray) cpuFusedOut
    let gpuUnfusedLeaves := PyTree.toList (fun _ v => v.toArray) gpuUnfusedOut
    let gpuFusedLeaves := PyTree.toList (fun _ v => v.toArray) gpuFusedOut
    unless cpuLeaves == cpuFusedLeaves do
      throw (.userError
        s!"{label} (dispatch {idx}): fused CPU {cpuFusedLeaves} != unfused CPU {cpuLeaves}")
    unless cpuLeaves == gpuUnfusedLeaves do
      throw (.userError
        s!"{label} (dispatch {idx}): unfused GPU {gpuUnfusedLeaves} != CPU {cpuLeaves}")
    unless cpuLeaves == gpuFusedLeaves do
      throw (.userError
        s!"{label} (dispatch {idx}): fused GPU {gpuFusedLeaves} != CPU {cpuLeaves}")

private def checkTermVulkanSuite (ctx : Context) : IO Unit := do
  -- `sumTo` (Elgot `iter` on UInt32).
  let sumTerm ← IO.ofExcept sumToTerm
  let sumExec ← TermVulkan.compile ctx sumTerm
  for n in ([0, 1, 10, 100] : List UInt32) do
    let cpu ← IO.ofExcept (sumTerm.evalClosed ⟨#[n], rfl⟩)
    let gpu ← sumExec.run ⟨#[n], rfl⟩
    unless cpu.toArray == gpu.toArray do
      throw (.userError s!"sumTo({n}): GPU {gpu.toArray} != CPU {cpu.toArray}")
  -- `gcd` (multi-branch `iter` over packed tuple `(UInt32, UInt32)`).
  let gTerm ← IO.ofExcept gcdTerm
  let gExec ← TermVulkan.compile ctx gTerm
  for (a, b) in ([(48, 18), (1071, 462), (17, 13)] : List (UInt32 × UInt32)) do
    let inp : Ty.Denote _ := (⟨#[a], rfl⟩, ⟨#[b], rfl⟩, PUnit.unit)
    let cpu ← IO.ofExcept (gTerm.evalClosed inp)
    let gpu ← gExec.run inp
    unless cpu.toArray == gpu.toArray do
      throw (.userError s!"gcd({a}, {b}): GPU {gpu.toArray} != CPU {cpu.toArray}")
  -- 3DGS-style transmittance loop (mixed UInt32/Float32/Bool, skip + early exit).
  let tTerm ← IO.ofExcept transmittanceTerm
  let tExec ← TermVulkan.compile ctx tTerm
  for (n, skipK, alpha, eps) in
      ([(10, 1, 0.5, 0.2), (0, 1, 0.5, 0.2), (5, 2, 0.25, 0.01)] :
        List (UInt32 × UInt32 × Float32 × Float32)) do
    let inp := mkTransmittanceInput n skipK alpha eps
    let cpu ← IO.ofExcept (tTerm.evalClosed inp)
    let gpu ← tExec.run inp
    unless cpu.toArray == gpu.toArray do
      throw (.userError s!"transmittance({n}): GPU {gpu.toArray} != CPU {cpu.toArray}")
  -- Tagged union (`Ty.sum` + `matchSum`).
  let uTerm ← IO.ofExcept taggedUnionTerm
  let uExec ← TermVulkan.compile ctx uTerm
  for x in ([-3, 0, 5] : List Int32) do
    let cpu ← IO.ofExcept (uTerm.evalClosed ⟨#[x], rfl⟩)
    let gpu ← uExec.run ⟨#[x], rfl⟩
    unless cpu.toArray == gpu.toArray do
      throw (.userError s!"taggedUnion({x}): GPU {gpu.toArray} != CPU {cpu.toArray}")
  IO.println "TermVulkan (iter, branch, case, mixed dtypes) differential tests passed!"

private def checkFusionCounts : IO Unit := do
  -- matmul + bias + relu: 3 inputs + 1 fused GEMM-bias-relu step = 4 steps total.
  let prog ← IO.ofExcept (Program.stage (d := .i32) (O := Leaf #[2, 2])
    fun (args : Args Mlp (Leaf #[2, 1]) (Tensor .i32)) => do
      let bEnc : Tensor .i32 #[2, 2] ← args.params.bEnc.broadcast #[2]
      pure ⟨← (← (← matmul args.params.x args.params.wEnc) + bEnc).relu⟩)
  let fused := prog.fuse
  unless fused.steps.size == 4 && fused.steps.size < prog.steps.size do
    throw (.userError
      s!"expected matmul+bias+relu to fuse from {prog.steps.size} to 4, got {fused.steps.size}")
  -- Full MLP forward + backward should shrink substantially after fusion.
  let mlpProg ← IO.ofExcept (Program.stage (solve mlpLoss))
  let mlpFused := mlpProg.fuse
  unless mlpFused.steps.size < mlpProg.steps.size do
    throw (.userError
      s!"expected mlpGrad to fuse fewer steps: {mlpFused.steps.size} >= {mlpProg.steps.size}")
  IO.println (s!"Fusion: matmul+bias+relu {prog.steps.size} -> {fused.steps.size} steps, " ++
    s!"mlpGrad {mlpProg.steps.size} -> {mlpFused.steps.size} steps")

private def isContractionOp
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
  : LowerOp In DType shape → Bool
  | .reduce body op axis _ _ _ _ => (matchContraction body op axis).isSome
  | _ => false

private def countContractions
    {DType : Type}
    {I O : (Shape → Type) → Type}
    [PyTree I]
    (program : Program DType I O)
  : Nat :=
  program.steps.foldl (init := 0) fun acc step =>
    if isContractionOp step.op then acc + 1 else acc

private def checkContractionRecognition : IO Unit := do
  -- matmul + bias + relu fuses into 1 contraction with fused epilogue.
  let mbrProg ← IO.ofExcept (Program.stage (d := .i32) (O := Leaf #[2, 2])
    fun (args : Args Mlp (Leaf #[2, 1]) (Tensor .i32)) => do
      let bEnc : Tensor .i32 #[2, 2] ← args.params.bEnc.broadcast #[2]
      pure ⟨← (← (← matmul args.params.x args.params.wEnc) + bEnc).relu⟩)
  let mbrFused := mbrProg.fuse
  let mbrCount := countContractions mbrFused
  unless mbrCount == 1 do
    throw (.userError s!"expected 1 contraction in matmul+bias+relu, got {mbrCount}")
  -- 3-layer MLP forward + backward has 3 forward + 6 backward = 9 contractions.
  let mlpProg ← IO.ofExcept (Program.stage (solve mlpLoss))
  let mlpFused := mlpProg.fuse
  let mlpCount := countContractions mlpFused
  unless mlpCount == 9 do
    throw (.userError s!"expected 9 contractions in mlpGrad (3 fwd + 6 bwd), got {mlpCount}")
  -- Non-contraction reduction (sumSquaredError) must not match as a contraction.
  let sseProg ← IO.ofExcept (Program.stage (d := .f32) (O := Leaf #[])
    fun (p : Pair #[4] #[4] (Tensor .f32)) => do
      pure ⟨← sumSquaredError p.first p.second⟩)
  let sseCount := countContractions sseProg.fuse
  unless sseCount == 0 do
    throw (.userError s!"expected 0 contractions in sumSquaredError, got {sseCount}")
  IO.println (s!"Contractions recognized: matmul+bias+relu = {mbrCount}, " ++
    s!"mlpGrad = {mlpCount}, sumSquaredError = {sseCount}")

private def detInt32 (shape : Shape) (seed : Nat) : Value Int32 shape :=
  Vector.ofFn fun i =>
    let x : Int := Int.ofNat ((i.val * 37 + seed * 13 + 7) % 19) - 9
    Int32.ofInt x

private def detFloat32 (shape : Shape) (seed : Nat) : Value Float32 shape :=
  Vector.ofFn fun i =>
    let x : Int := Int.ofNat ((i.val * 37 + seed * 13 + 7) % 19) - 9
    x.toFloat.toFloat32 * (0.125 : Float32)

private def checkGpuFloat32Close
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (ctx : Context)
    (label : String)
    (tol : Float)
    (f : I (Tensor .f32) → Stage (O (Tensor .f32)))
    (inputs : I (Value Float32))
  : IO Unit := do
  let program ← IO.ofExcept (Program.stage f)
  let fused := program.fuse
  let execFused ← Vulkan.compile ctx fused
  let cpuOut ← IO.ofExcept (Interp.run fused inputs)
  let gpuOut ← execFused.run inputs
  let cpuLeaves := PyTree.toList (fun _ v => v.toArray) cpuOut
  let gpuLeaves := PyTree.toList (fun _ v => v.toArray) gpuOut
  for (cpuArr, gpuArr) in cpuLeaves.zip gpuLeaves do
    if cpuArr.size != gpuArr.size then
      throw (.userError s!"{label}: size mismatch {gpuArr.size} != {cpuArr.size}")
    for i in [0:cpuArr.size] do
      let diff := Float.abs (cpuArr[i]!.toFloat - gpuArr[i]!.toFloat)
      if diff > tol then
        throw (.userError
          s!"{label}[{i}]: GPU {gpuArr[i]!} != CPU {cpuArr[i]!} (diff {diff} > {tol})")

private def matmulBiasReluShape
    {d : DType}
    [NumericDType d]
    {m k n : Nat}
    (inputs : Args (Pair #[m, k] #[k, n]) (Leaf #[n]) (Tensor d))
  : Stage (Leaf #[m, n] (Tensor d)) := do
  let bias : Tensor d #[m, n] ← inputs.consts.leaf.broadcast #[m]
  pure ⟨← (← (← matmul inputs.params.first inputs.params.second) + bias).relu⟩

private theorem swapAxes2D (a b : Nat) : Shape.swapAxes #[a, b] 0 1 = #[b, a] := by
  apply Array.ext
  · simp [Shape.swapAxes, Shape.permute]
  · intro i hi₁ hi₂
    simp only [Shape.swapAxes, Shape.permute, Perm.swap, Array.getElem_ofFn]
    have hlt : i < 2 := by simpa using hi₂
    match i, hlt with
    | 0, _ => rfl
    | 1, _ => rfl

private def transposedMatmuls
    {d : DType}
    [NumericDType d]
    {m k n : Nat}
    (inputs : Pair #[k, m] #[n, k] (Tensor d))
  : Stage (Leaf #[m, n] (Tensor d)) := do
  -- Exercises col-major A^T @ B^T tile loads on both operands.
  let aT : Tensor d #[m, k] := swapAxes2D k m ▸ (← inputs.first.swapAxes 0 1)
  let bT : Tensor d #[k, n] := swapAxes2D n k ▸ (← inputs.second.swapAxes 0 1)
  pure ⟨← matmul aT bT⟩

private def bmatmul4D
    {d : DType}
    [NumericDType d]
    {b0 b1 m k n : Nat}
    (inputs : Pair (#[b0, b1] ++ #[m, k]) (#[b0, b1] ++ #[k, n]) (Tensor d))
  : Stage (Leaf (#[b0, b1] ++ #[m, n]) (Tensor d)) := do
  pure ⟨← bmatmul (batch := #[b0, b1]) inputs.first inputs.second⟩

private def broadcastBatchMatmul
    {d : DType}
    [NumericDType d]
    {b m k n : Nat}
    (inputs : Pair (#[b] ++ #[m, k]) #[k, n] (Tensor d))
  : Stage (Leaf (#[b] ++ #[m, n]) (Tensor d)) := do
  let wBcast : Tensor d (#[b] ++ #[k, n]) ← inputs.second.broadcast #[b]
  pure ⟨← bmatmul (batch := #[b]) inputs.first wBcast⟩

private def aliasedMatmul
    {d : DType}
    [NumericDType d]
    {n : Nat}
    (x : Leaf #[n, n] (Tensor d))
  : Stage (Leaf #[n, n] (Tensor d)) := do
  pure ⟨← matmul x.leaf x.leaf⟩

private def mediumMatmulLoss
    (params : Pair #[19, 23] #[23, 17] (Tensor .i32))
    (c : Leaf #[19, 17] (Tensor .i32))
  : Stage (Scalar .i32) := do
  (← (← matmul params.first params.second) * c.leaf).sum

private def middleAxisReduce
    (x : Leaf #[5, 11, 7] (Tensor .i32))
  : Stage (Leaf (Shape.eraseAxis #[7, 11, 5] 1) (Tensor .i32)) := do
  let swapped : Tensor .i32 #[7, 11, 5] :=
    (by decide : Shape.swapAxes #[5, 11, 7] 0 2 = #[7, 11, 5]) ▸ (← x.leaf.swapAxes 0 2)
  pure ⟨← swapped.reduce .add 1⟩

private def checkMappedBufferRoundTrip (ctx : Context) : IO Unit := do
  let raw := ByteArray.mk #[1, 2, 3, 4, 5, 6, 7, 8]
  let buf ← ctx.allocBuffer raw.size.toUSize
  buf.writeBytes raw
  let back ← buf.readBytes
  unless back == raw do
    throw (.userError "mapped buffer ByteArray round-trip failed")

private def checkFloat16Suite (ctx : Context) : IO Unit := do
  checkGpuMatchesCpu (d := .f16) ctx "matmulFloat16" matmulLeaf [matmulF16Inputs]
  checkGpuMatchesCpu (d := .bf16) ctx "matmulBFloat16" matmulLeaf [matmulBF16Inputs]
  checkGpuMatchesCpu (d := .f16) ctx "elemFloat16" elemSuite [elemF16Inputs]
  checkGpuMatchesCpu (d := .bf16) ctx "elemBFloat16" elemSuite [elemBF16Inputs, elemBF16TieInputs]
  checkGpuMatchesCpu (d := .f16) ctx "matmulBiasReluFloat16" matmulBiasReluLeaf
    [matmulBiasReluF16Inputs]
  checkGpuMatchesCpu (d := .bf16) ctx "matmulBiasReluBFloat16" matmulBiasReluLeaf
    [matmulBiasReluBF16Inputs]
  checkGpuMatchesCpu (d := .f16) ctx "matmulTransposedFloat16" matmulTransposedLeaf
    [matmulF16Inputs]
  checkGpuMatchesCpu (d := .bf16) ctx "matmulTransposedBFloat16" matmulTransposedLeaf
    [matmulBF16Inputs]
  checkGpuMatchesCpu (d := .f16) ctx "matmulGradFloat16" (solve matmulLoss) [matmulLossF16Inputs]
  checkGpuMatchesCpu (d := .bf16) ctx "matmulGradBFloat16" (solve matmulLoss)
    [matmulLossBF16Inputs]

private def checkTiledGemmSuite (ctx : Context) : IO Unit := do
  -- Tiled GEMM stress tests across all adaptive tile sizes (16x16, 32x32, 64x64),
  -- non-multiple dimensions, transposes, 4D batching, broadcasted batches, aliasing,
  -- fused epilogues, backward contractions, and hoisted non-contraction reductions.
  checkGpuMatchesCpu (d := .i32) ctx "gemmSmall16x16NonMult"
    (matmulLeaf (m := 13) (k := 19) (n := 11))
    [⟨detInt32 #[13, 19] 1, detInt32 #[19, 11] 2⟩]
  checkGpuMatchesCpu (d := .i32) ctx "gemmMnistOutBiasRelu"
    (matmulBiasReluShape (m := 32) (k := 64) (n := 10))
    [{ params := ⟨detInt32 #[32, 64] 3, detInt32 #[64, 10] 4⟩, consts := ⟨detInt32 #[10] 5⟩ }]
  checkGpuMatchesCpu (d := .i32) ctx "gemmMedium32x32NonMult"
    (matmulLeaf (m := 45) (k := 37) (n := 51))
    [⟨detInt32 #[45, 37] 6, detInt32 #[37, 51] 7⟩]
  checkGpuMatchesCpu (d := .i32) ctx "gemmLarge64x64NonMultInt32"
    (matmulLeaf (m := 70) (k := 49) (n := 67))
    [⟨detInt32 #[70, 49] 8, detInt32 #[49, 67] 9⟩]
  checkGpuFloat32Close ctx "gemmLarge64x64NonMultF32" 1e-4
    (matmulLeaf (m := 70) (k := 49) (n := 67))
    ⟨detFloat32 #[70, 49] 8, detFloat32 #[49, 67] 9⟩
  checkGpuFloat32Close ctx "gemmMnistHiddenF32BiasRelu" 1e-4
    (matmulBiasReluShape (m := 32) (k := 196) (n := 64))
    { params := ⟨detFloat32 #[32, 196] 10, detFloat32 #[196, 64] 11⟩
      consts := ⟨detFloat32 #[64] 12⟩ }
  checkGpuMatchesCpu (d := .i32) ctx "gemmTransposedATBT"
    (transposedMatmuls (m := 21) (k := 35) (n := 19))
    [⟨detInt32 #[35, 21] 13, detInt32 #[19, 35] 14⟩]
  checkGpuMatchesCpu (d := .i32) ctx "gemm4DBatched"
    (bmatmul4D (b0 := 2) (b1 := 3) (m := 19) (k := 25) (n := 17))
    [⟨detInt32 (#[2, 3] ++ #[19, 25]) 15, detInt32 (#[2, 3] ++ #[25, 17]) 16⟩]
  checkGpuMatchesCpu (d := .i32) ctx "gemmBroadcastBatch"
    (broadcastBatchMatmul (b := 3) (m := 17) (k := 21) (n := 13))
    [⟨detInt32 (#[3] ++ #[17, 21]) 17, detInt32 #[21, 13] 18⟩]
  checkGpuMatchesCpu (d := .i32) ctx "gemmAliased" (aliasedMatmul (n := 23))
    [⟨detInt32 #[23, 23] 19⟩]
  checkGpuMatchesCpu (d := .i32) ctx "gemmBackwardGradNonMult" (solve mediumMatmulLoss)
    [{ params := ⟨detInt32 #[19, 23] 20, detInt32 #[23, 17] 21⟩
       consts := ⟨detInt32 #[19, 17] 22⟩ }]
  checkGpuMatchesCpu (d := .i32) ctx "hoistedMiddleAxisReduce" middleAxisReduce
    [⟨detInt32 #[5, 11, 7] 23⟩]

def main : IO Unit := do
  let ctx ← Context.create
  IO.println s!"Vulkan device: {← ctx.deviceName}"
  checkMappedBufferRoundTrip ctx
  checkFusionCounts
  checkContractionRecognition
  checkTermVulkanSuite ctx
  -- Exercise repeated dispatch of the same compiled graph on different inputs.
  let reluBiasInputs2 : Pair #[2, 2] #[2] (Value Int32) :=
    ⟨⟨#[-5, 4, 0, -1], rfl⟩, ⟨#[10, -2], rfl⟩⟩
  checkGpuMatchesCpu (d := .i32) ctx "reluBias" reluBiasLeaf [reluBiasInputs, reluBiasInputs2]
  checkGpuMatchesCpu (d := .i32) ctx "stagedLamBiasRelu" stagedLamBiasRelu
    [reluBiasInputs, reluBiasInputs2]
  checkGpuMatchesCpu (d := .i32) ctx "reluBiasTransposed" reluBiasTransposedLeaf
    [reluBiasInputs, reluBiasInputs2]
  checkGpuMatchesCpu (d := .i32) ctx "unusedFailingMax" unusedFailingMax [reluBiasInputs]
  checkGpuMatchesCpu (d := .i32) ctx "matmulInt32" matmulLeaf [matmulIntInputs]
  checkGpuMatchesCpu (d := .f32) ctx "matmulFloat32" matmulLeaf [matmulF32Inputs]
  checkFloat16Suite ctx
  checkGpuMatchesCpu (d := .i32) ctx "bmatmulInt32" bmatmulLeaf [bmatmulIntInputs]
  checkGpuMatchesCpu (d := .i32) ctx "mlpGrad" (solve mlpLoss) [mlpInputs]
  checkGpuMatchesCpu (d := .i32) ctx "sharedGrad" (solve sharedLoss) [sharedInputs]
  checkGpuMatchesCpu (d := .f32) ctx "matmulGrad" (solve matmulLoss) [matmulLossInputs]
  checkGpuMatchesCpu (d := .i32) ctx "emptyGrad" (solve emptyLoss) [emptyInputs]
  checkGpuMatchesCpu (d := .f32) ctx "sgdStep" (sgdOpt.step quadraticLoss)
    [quadraticInputs sgdOpt.init]
  -- Two consecutive momentum steps reusing one compiled graph.
  let mProgram ← IO.ofExcept (Program.stage (momentumOpt.step quadraticLoss))
  let mExec ← Vulkan.compile ctx mProgram
  let mIn1 := quadraticInputs { velocity := ⟨⟨#[2, 0], rfl⟩⟩ }
  let mCpu1 ← IO.ofExcept (Interp.run mProgram mIn1)
  let mGpu1 ← mExec.run mIn1
  let mIn2 : StepInputs Quadratic Quadratic (MomentumState Quadratic) (Value Float32) :=
    { params := mGpu1.params, state := mGpu1.state, batch := mIn1.batch }
  let mCpu2 ← IO.ofExcept (Interp.run mProgram mIn2)
  let mGpu2 ← mExec.run mIn2
  unless mGpu1.params.weight.toArray == mCpu1.params.weight.toArray &&
         mGpu2.params.weight.toArray == mCpu2.params.weight.toArray do
    throw (.userError "multi-step momentum reuse mismatch")
  checkTiledGemmSuite ctx
  IO.println "All Vulkan differential tests passed!"

import Glean.Std.NN
import Glean.Lower.Interp
import Glean.Lower.Program
import Glean.Lower.WebGPU

open Glean Glean.Std Glean.Lower Glean.Lower.WebGPU

--
-- Helpers
--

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

private def evalCpu
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (f : {σ : Type} → I (Tensor σ) → Stage σ (O (Tensor σ)))
    (inputs : I Data)
  : Option (O fun d _ => Array d.Host) :=
  let result : Except String (O fun d _ => Array d.Host) := do
    let program ← Program.stage f
    let out ← Interp.run program inputs
    pure (PyTree.map (fun _ _ v => v.toArray) out)
  result.toOption

--
-- Operations
--

private def reluBias
    {σ : Type}
    (inputs : Pair .i32 #[2, 2] #[2] (Tensor σ))
  : Stage σ (Tensor σ Int32 #[2, 2]) := do
  let b : Tensor σ Int32 #[2, 2] ← inputs.second.broadcast #[2]
  (← inputs.first + b).relu

private def reluBiasInputs : Pair .i32 #[2, 2] #[2] Data :=
  ⟨⟨#[1, -3, 2, 0], rfl⟩, ⟨#[-1, 2], rfl⟩⟩

private def reluBiasLeaf
    {σ : Type}
    (inputs : Pair .i32 #[2, 2] #[2] (Tensor σ))
  : Stage σ (Leaf .i32 #[2, 2] (Tensor σ)) := do
  pure ⟨← reluBias inputs⟩

private def reluBiasTransposedLeaf
    {σ : Type}
    (inputs : Pair .i32 #[2, 2] #[2] (Tensor σ))
  : Stage σ (Leaf .i32 (Shape.swapAxes #[2, 2] 0 1) (Tensor σ)) := do
  pure ⟨← (← reluBias inputs).swapAxes 0 1⟩

#guard (evalCpu reluBiasLeaf reluBiasInputs).map (·.leaf) == some #[0, 0, 1, 2]
#guard (evalCpu reluBiasTransposedLeaf reluBiasInputs).map (·.leaf) == some #[0, 1, 0, 2]

/-- Reducing `max` over an empty axis fails, unless lowering prunes it as undemanded. -/
private def failingMax {σ : Type} : Stage σ (Tensor σ Int32 (Shape.eraseAxis #[0] 0)) := do
  let empty : Tensor σ Int32 #[0] ← literal ⟨#[], rfl⟩
  empty.reduce .max 0

private def unusedFailingMax
    {σ : Type}
    (inputs : Pair .i32 #[2, 2] #[2] (Tensor σ))
  : Stage σ (Leaf .i32 #[2, 2] (Tensor σ)) := do
  let _ ← failingMax
  pure ⟨← reluBias inputs⟩

#guard (evalCpu (O := Leaf .i32 _) (fun _ => do pure ⟨← failingMax⟩) reluBiasInputs).isNone
#guard (evalCpu unusedFailingMax reluBiasInputs).map (·.leaf) == some #[0, 0, 1, 2]

/-- Statements the result does not depend on are pruned before lowering, whatever their dtype. -/
private def unusedMixedDType
    {σ : Type}
    (inputs : Pair .i32 #[2, 2] #[2] (Tensor σ))
  : Stage σ (Leaf .i32 #[2, 2] (Tensor σ)) := do
  let _ ← Scalar.lit (7 : UInt32)
  pure ⟨← reluBias inputs⟩

#guard (evalCpu unusedMixedDType reluBiasInputs).map (·.leaf) == some #[0, 0, 1, 2]

private def Glean.Term.lets
    {c : Context}
    {tys : List Ty}
  : Term c tys → Nat
  | .exit _ => 0
  | .let_ _ _ body => body.lets + 1
  | .branch _ ifNonzero ifZero => ifNonzero.lets + ifZero.lets
  | .loop _ body rest => body.lets + rest.lets
  | .recur _ _ => 0

/-- A saturated `Prim` stages one statement per operation. -/
private def countAddStmts : Option Nat :=
  let doubled := stageTerm (inputs := [.tensor .i32 #[2]]) fun
    | .cons (x : Tensor _ Int32 #[2]) .nil => do pure (.cons (← x + x) .nil)
  doubled.toOption.map (·.lets)

#guard countAddStmts == some 1

private def matmulLeaf
    {σ : Type}
    {d : DType}
    {m k n : Nat}
    (inputs : Pair d #[m, k] #[k, n] (Tensor σ))
  : Stage σ (Leaf d #[m, n] (Tensor σ)) := do
  pure ⟨← matmul inputs.first inputs.second⟩

private def bmatmulLeaf
    {σ : Type}
    (inputs : Pair .i32 (#[2] ++ #[1, 2]) (#[2] ++ #[2, 1]) (Tensor σ))
  : Stage σ (Leaf .i32 (#[2] ++ #[1, 1]) (Tensor σ)) := do
  pure ⟨← bmatmul inputs.first inputs.second⟩

private def matmulIntInputs : Pair .i32 #[2, 2] #[2, 2] Data :=
  ⟨⟨#[1, 2, 3, 4], rfl⟩, ⟨#[5, 6, 7, 8], rfl⟩⟩

private def matmulF32Inputs : Pair .f32 #[1, 2] #[2, 2] Data :=
  ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩

private def matmulF16Inputs : Pair .f16 #[2, 3] #[3, 2] Data :=
  ⟨⟨#[1.5, -2.0, 0.25, 0.1, 3.0, -0.5], rfl⟩,
   ⟨#[2.0, 0.5, -1.0, 3.0, 4.0, -0.25], rfl⟩⟩

private def bmatmulIntInputs : Pair .i32 (#[2] ++ #[1, 2]) (#[2] ++ #[2, 1]) Data :=
  ⟨⟨#[1, 2, 5, 6], rfl⟩, ⟨#[3, 4, 7, 8], rfl⟩⟩

#guard (evalCpu (matmulLeaf (d := Int32)) matmulIntInputs).map (·.leaf) == some #[19, 22, 43, 50]
#guard (evalCpu (matmulLeaf (d := Float32)) matmulF32Inputs).map (·.leaf) == some #[4.0, 6.0]
#guard (evalCpu (matmulLeaf (d := Float16)) matmulF16Inputs).map (·.leaf) ==
  some #[6.0, -5.3125, -4.80078125, 9.171875]
#guard (evalCpu bmatmulLeaf bmatmulIntInputs).map (·.leaf) == some #[11, 83]

private def elemSuite
    {σ : Type}
    {d : DType}
    (inputs : Pair d #[4] #[4] (Tensor σ))
  : Stage σ (Leaf d #[4] (Tensor σ)) := do
  let a := inputs.first
  let b := inputs.second
  let sum ← a + b
  let diff ← a - b
  let prod ← sum * diff
  let zero ← fill (d := d) #[4] Datatype.zero
  let one ← fill (d := d) #[4] Datatype.one
  let absB ← Rep.select (← b.lt zero) (← b.neg) b
  let quot : Tensor σ d #[4] ← prod / (← absB + one)
  let negA ← a.neg
  let below ← Rep.select (← negA.lt zero) (← one.neg) zero
  let signNegA ← Rep.select (← zero.lt negA) one below
  pure ⟨← (← quot.relu) + signNegA⟩

private def reluLeaf
    {σ : Type}
    {d : DType}
    {shape : Shape}
    (inputs : Leaf d shape (Tensor σ))
  : Stage σ (Leaf d shape (Tensor σ)) := do
  pure ⟨← inputs.leaf.relu⟩

private def reluEdges : Leaf .f32 #[5] Data :=
  ⟨⟨#[(-1.0 : Float32) / 0.0, -1.5, -0.0, 2.5, (1.0 : Float32) / 0.0], rfl⟩⟩

-- `select` keeps `-inf` out of the product that `x * (0 < x)` would make a NaN.
#guard (evalCpu (reluLeaf (d := .f32)) reluEdges).map (·.leaf) ==
  some #[0, 0, 0, 2.5, (1.0 : Float32) / 0.0]

private def elemF16Inputs : Pair .f16 #[4] #[4] Data :=
  ⟨⟨#[0.1, -1.5, 3.25, 0.0], rfl⟩, ⟨#[0.2, 0.3, -2.5, 1.0], rfl⟩⟩

private def lessThan
    {σ : Type}
    {d : DType}
    (inputs : Pair d #[4] #[4] (Tensor σ))
  : Stage σ (Leaf .i32 #[4] (Tensor σ)) := do
  pure ⟨← inputs.first.lt inputs.second⟩

private def lessThanInputs
    {d : DType}
    [OfNat d.Host 0]
    [OfNat d.Host 2]
    [OfNat d.Host 5]
  : Pair d #[4] #[4] Data :=
  ⟨⟨#[0, 2, 5, 2], rfl⟩, ⟨#[2, 2, 0, 5], rfl⟩⟩

#guard (evalCpu (lessThan (d := Int32)) lessThanInputs).map (·.leaf) == some #[1, 0, 0, 1]
-- An unsigned difference wraps, so `lt` is a comparison and not the sign of one.
#guard (evalCpu (lessThan (d := UInt32)) lessThanInputs).map (·.leaf) == some #[1, 0, 0, 1]
#guard (evalCpu (lessThan (d := Float16)) elemF16Inputs).map (·.leaf) == some #[1, 1, 0, 1]

private def matmulBiasReluLeaf
    {σ : Type}
    {d : DType}
    (inputs : Args (Pair d #[2, 3] #[3, 2]) (Leaf d #[2]) (Tensor σ))
  : Stage σ (Leaf d #[2, 2] (Tensor σ)) := do
  let bias : Tensor σ d #[2, 2] ← inputs.consts.leaf.broadcast #[2]
  pure ⟨← (← (← matmul inputs.params.first inputs.params.second) + bias).relu⟩

private def matmulBiasReluF16Inputs :
    Args (Pair .f16 #[2, 3] #[3, 2]) (Leaf .f16 #[2]) Data :=
  { params := matmulF16Inputs, consts := ⟨⟨#[-1.0, 6.0], rfl⟩⟩ }

private def matmulTransposedLeaf
    {σ : Type}
    {d : DType}
    (inputs : Pair d #[2, 3] #[3, 2] (Tensor σ))
  : Stage σ (Leaf d (Shape.swapAxes #[2, 2] 0 1) (Tensor σ)) := do
  pure ⟨← (← matmul inputs.first inputs.second).swapAxes 0 1⟩

--
-- Gradients
--

private def solve
    {σ : Type}
    {d : DType}
    {P C : (DType → Shape → Type) → Type}
    [PyTree P]
    [PyTree C]
    (f : {σ : Type} → P (Tensor σ) → C (Tensor σ) → Stage σ (Scalar σ d))
    (args : Args P C (Tensor σ))
  : Stage σ (Solution d P (Tensor σ)) := do
  let (loss, grads) ← valueAndGrad f args.params args.consts
  pure { loss, grads }

private structure Mlp (d : DType) (F : DType → Shape → Type) where
  x : F d #[2, 2]
  wEnc : F d #[2, 2]
  bEnc : F d #[2]
  wProj : F d #[2, 2]
  wOut : F d #[2, 1]
  bOut : F d #[1]
deriving PyTree

private def mlpLoss
    {σ : Type}
    (m : Mlp .i32 (Tensor σ))
    (y : Leaf .i32 #[2, 1] (Tensor σ))
  : Stage σ (Scalar σ Int32) := do
  let bEnc : Tensor σ Int32 #[2, 2] ← m.bEnc.broadcast #[2]
  let enc ← (← (← matmul m.x m.wEnc) + bEnc).relu
  let proj ← matmul enc m.wProj
  let bOut : Tensor σ Int32 #[2, 1] ← m.bOut.broadcast #[2]
  let diff ← (← (← matmul proj m.wOut) + bOut) - y.leaf
  (← diff * diff).sum

private def mlpInputs : Args (Mlp .i32) (Leaf .i32 #[2, 1]) Data := {
  params := {
    x := ⟨#[1, 1, 0, -1], rfl⟩
    wEnc := ⟨#[1, -1, 2, 1], rfl⟩
    bEnc := ⟨#[0, -2], rfl⟩
    wProj := ⟨#[1, 1, 0, 2], rfl⟩
    wOut := ⟨#[3, -1], rfl⟩
    bOut := ⟨#[1], rfl⟩ }
  consts := ⟨⟨#[4, 0], rfl⟩⟩ }

private def mlp : Option (Solution .i32 (Mlp .i32) fun d _ => Array d.Host) :=
  evalCpu (solve mlpLoss) mlpInputs

#guard mlp.map (·.loss) == some #[10]
#guard mlp.map (·.grads.x) == some #[12, 24, 0, 0]
#guard mlp.map (·.grads.wEnc) == some #[12, 0, 12, 0]
#guard mlp.map (·.grads.bEnc) == some #[12, 0]
#guard mlp.map (·.grads.wProj) == some #[54, -18, 0, 0]
#guard mlp.map (·.grads.wOut) == some #[18, 18]
#guard mlp.map (·.grads.bOut) == some #[8]

private def sharedLoss
    {σ : Type}
    (params : Pair .i32 #[2] #[2] (Tensor σ))
    (c : Leaf .i32 #[2] (Tensor σ))
  : Stage σ (Scalar σ Int32) := do
  let x := params.first
  (← (← x * x) + (← x * c.leaf)).sum

private def sharedInputs : Args (Pair .i32 #[2] #[2]) (Leaf .i32 #[2]) Data :=
  { params := ⟨⟨#[3, -2], rfl⟩, ⟨#[5, 5], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def shared : Option (Solution .i32 (Pair .i32 #[2] #[2]) fun d _ => Array d.Host) :=
  evalCpu (solve sharedLoss) sharedInputs

#guard shared.map (·.grads.first) == some #[7, -3]
#guard shared.map (·.grads.second) == some #[0, 0]

private def matmulLoss
    {σ : Type}
    {d : DType}
    (params : Pair d #[1, 2] #[2, 2] (Tensor σ))
    (c : Leaf d #[1, 2] (Tensor σ))
  : Stage σ (Scalar σ d) := do
  (← (← matmul params.first params.second) * c.leaf).sum

private def matmulLossInputs : Args (Pair .f32 #[1, 2] #[2, 2]) (Leaf .f32 #[1, 2]) Data :=
  { params := ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def matmulLossF16Inputs : Args (Pair .f16 #[1, 2] #[2, 2]) (Leaf .f16 #[1, 2]) Data :=
  { params := ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def matmulGrads :
    Option (Solution .f32 (Pair .f32 #[1, 2] #[2, 2]) fun d _ => Array d.Host) :=
  evalCpu (solve (d := Float32) matmulLoss) matmulLossInputs

#guard matmulGrads.map (·.grads.first) == some #[2.0, 3.5]
#guard matmulGrads.map (·.grads.second) == some #[1.5, 1.5, 2.0, 2.0]
#guard (evalCpu (solve (d := Float16) matmulLoss) matmulLossF16Inputs).map (·.grads.first) ==
  some #[2.0, 3.5]

private def emptyLoss
    {σ : Type}
    (x : Leaf .i32 #[3, 0] (Tensor σ))
    (_ : Leaf .i32 #[] (Tensor σ))
  : Stage σ (Scalar σ Int32) :=
  x.leaf.sum

private def emptyInputs : Args (Leaf .i32 #[3, 0]) (Leaf .i32 #[]) Data :=
  { params := ⟨⟨#[], rfl⟩⟩, consts := ⟨⟨#[0], rfl⟩⟩ }

#guard (evalCpu (solve emptyLoss) emptyInputs).map
  (fun s => (s.loss, s.grads.leaf)) == some (#[0], #[])

/-- A comparison is flat wherever it is defined, so it passes no gradient to its operands. -/
private def maskedLoss
    {σ : Type}
    (params : Pair .i32 #[2] #[2] (Tensor σ))
    (c : Leaf .i32 #[2] (Tensor σ))
  : Stage σ (Scalar σ Int32) := do
  (← params.first * (← params.first.lt c.leaf)).sum

#guard (evalCpu (solve maskedLoss) sharedInputs).map (·.grads.first) == some #[0, 1]

--
-- Views and scatter
--

private def sliced
    {σ : Type}
    {d : DType}
    {shape out : Shape}
    (t : Tensor σ d shape)
    (axis : Fin shape.size)
    (start count : Nat)
    (step : Nat := 1)
    (same : shape.set axis.val count = out := by decide)
  : Stage σ (Tensor σ d out) := do
  pure (same ▸ (← t.slice axis start count step))

private def picked
    {σ : Type}
    {d : DType}
    {shape out : Shape}
    (t : Tensor σ d shape)
    (axis : Fin shape.size)
    (index : Nat)
    (same : shape.eraseAxis axis = out := by simp [Shape.eraseAxis])
  : Stage σ (Tensor σ d out) := do
  pure (same ▸ (← t.pick axis index))

private def six : Leaf .i32 #[6] Data :=
  ⟨⟨#[10, 20, 30, 40, 50, 60], rfl⟩⟩

private def twoByThree : Leaf .i32 #[2, 3] Data :=
  ⟨⟨#[1, 2, 3, 4, 5, 6], rfl⟩⟩

private def weights3 : Leaf .i32 #[3] Data :=
  ⟨⟨#[1, 2, 3], rfl⟩⟩

/-- Every other element from the second, and four from the fifth, which is past the end. -/
private def slices
    {σ : Type}
    (x : Leaf .i32 #[6] (Tensor σ))
  : Stage σ (Pair .i32 #[3] #[4] (Tensor σ)) := do
  pure ⟨← sliced x.leaf 0 1 3 2, ← sliced x.leaf 0 4 4⟩

#guard (evalCpu slices six).map (fun out => (out.first, out.second)) ==
  some (#[20, 40, 60], #[50, 60, 0, 0])

/-- A slice of a slice is 0 where it is past the inner slice, though inside the buffer. -/
private def sliceOfSlice
    {σ : Type}
    (x : Leaf .i32 #[6] (Tensor σ))
  : Stage σ (Leaf .i32 #[4] (Tensor σ)) := do
  let inner : Tensor σ Int32 #[3] ← sliced x.leaf 0 0 3
  pure ⟨← sliced inner 0 1 4⟩

#guard (evalCpu sliceOfSlice six).map (·.leaf) == some #[20, 30, 0, 0]

private def rowAndColumn
    {σ : Type}
    (x : Leaf .i32 #[2, 3] (Tensor σ))
  : Stage σ (Pair .i32 #[3] #[2] (Tensor σ)) := do
  pure ⟨← picked x.leaf 0 1, ← picked x.leaf 1 2⟩

#guard (evalCpu rowAndColumn twoByThree).map (fun out => (out.first, out.second)) ==
  some (#[4, 5, 6], #[3, 6])

/-- The view that reads every other element of six from the second. -/
private def everyOther : AxisMap #[6] #[3] :=
  (by decide : (#[6] : Shape).set 0 3 = #[3]) ▸ AxisMap.narrow #[6] 0 1 3 2

/-- The view of a 2 × 2 matrix's diagonal: both of its axes step along the view's one. -/
private def diagonal : AxisMap #[2, 2] #[2] :=
  ⟨⟨#[{ source := some 0 }, { source := some 0 }], rfl⟩⟩

/--
A scatter puts each element where a view reads it and 0 elsewhere, and adds up what a view reads
at one element: the columns, through a view that repeats a row.
-/
private def scatters
    {σ : Type}
    (x : Pair .i32 #[3] #[2, 3] (Tensor σ))
  : Stage σ (Pair .i32 #[6] #[3] (Tensor σ)) := do
  pure ⟨← x.first.scatterAdd everyOther, ← x.second.scatterAdd ((AxisMap.id #[3]).broadcast #[2])⟩

private def scattersInputs : Pair .i32 #[3] #[2, 3] Data :=
  ⟨⟨#[1, 2, 3], rfl⟩, twoByThree.leaf⟩

#guard (evalCpu scatters scattersInputs).map (fun out => (out.first, out.second)) ==
  some (#[0, 1, 0, 2, 0, 3], #[5, 7, 9])

/-- A view of a broadcast literal past its end is 0 there, like any view: `[7, 7, 7][2:5] + x`. -/
private def slicedFill
    {σ : Type}
    (x : Leaf .i32 #[3] (Tensor σ))
  : Stage σ (Leaf .i32 #[3] (Tensor σ)) := do
  let sevens : Tensor σ Int32 #[3] ← fill #[3] 7
  let tail : Tensor σ Int32 #[3] ← sliced sevens 0 2 3
  pure ⟨← tail + x.leaf⟩

#guard (evalCpu slicedFill weights3).map (·.leaf) == some #[8, 2, 3]

/-- A view with no axes that reads outside its buffer is 0: the fourth column of a row of three. -/
private def pickedOutside
    {σ : Type}
    (x : Leaf .i32 #[2, 3] (Tensor σ))
  : Stage σ (Leaf .i32 #[] (Tensor σ)) := do
  let column : Tensor σ Int32 #[2] ← picked x.leaf 1 3
  pure ⟨← picked column 0 0⟩

#guard (evalCpu pickedOutside twoByThree).map (·.leaf) == some #[0]

/-- Two scatters in one kernel: the even elements from one operand, the odd from the other. -/
private def interleaved
    {σ : Type}
    (x : Pair .i32 #[3] #[3] (Tensor σ))
  : Stage σ (Leaf .i32 #[6] (Tensor σ)) := do
  let evens : AxisMap #[6] #[3] :=
    (by decide : (#[6] : Shape).set 0 3 = #[3]) ▸ AxisMap.narrow #[6] 0 0 3 2
  pure ⟨← (← x.first.scatterAdd evens) + (← x.second.scatterAdd everyOther)⟩

private def interleavedInputs : Pair .i32 #[3] #[3] Data :=
  ⟨⟨#[1, 2, 3], rfl⟩, ⟨#[10, 20, 30], rfl⟩⟩

#guard (evalCpu interleaved interleavedInputs).map (·.leaf) == some #[1, 10, 2, 20, 3, 30]

/-- A scatter of a view that reads nowhere is 0 everywhere, and loads nothing. -/
private def scatterOfNothing
    {σ : Type}
    (x : Leaf .i32 #[3] (Tensor σ))
  : Stage σ (Leaf .i32 #[2] (Tensor σ)) := do
  let outside : Tensor σ Int32 #[] ← picked x.leaf 0 5
  pure ⟨← outside.scatterAdd ⟨⟨#[{ source := none }], rfl⟩⟩⟩

#guard (evalCpu scatterOfNothing weights3).map (·.leaf) == some #[0, 0]

/--
A shifted scatter folded into the body of a sum, whose first iteration is at the constant
coordinate 0, below the scatter's offset.
-/
private def shiftedSum
    {σ : Type}
    (x : Leaf .i32 #[3] (Tensor σ))
  : Stage σ (Leaf .i32 #[] (Tensor σ)) := do
  let shifted : AxisMap #[4] #[3] :=
    (by decide : (#[4] : Shape).set 0 3 = #[3]) ▸ AxisMap.narrow #[4] 0 1 3 1
  pure ⟨← (← x.leaf.scatterAdd shifted).sum⟩

#guard (evalCpu shiftedSum weights3).map (·.leaf) == some #[6]

/--
The gradient of a scatter through a view past the end of its buffer reaches only the elements the
view reads inside it: the adjoint is a view of a broadcast literal, which is 0 past the end too.
-/
private def scatterPastEndLoss
    {σ : Type}
    (params : Leaf .i32 #[4] (Tensor σ))
    (c : Leaf .i32 #[4] (Tensor σ))
  : Stage σ (Scalar σ Int32) := do
  let pastEnd : AxisMap #[6] #[4] :=
    (by decide : (#[6] : Shape).set 0 4 = #[4]) ▸ AxisMap.narrow #[6] 0 4 4
  let scattered ← (← params.leaf.scatterAdd pastEnd).sum
  scattered + (← (← params.leaf * c.leaf).sum)

private def scatterPastEndInputs : Args (Leaf .i32 #[4]) (Leaf .i32 #[4]) Data :=
  { params := ⟨⟨#[1, 2, 3, 4], rfl⟩⟩, consts := ⟨⟨#[10, 20, 30, 40], rfl⟩⟩ }

#guard (evalCpu (solve scatterPastEndLoss) scatterPastEndInputs).map
  (fun s => (s.loss, s.grads.leaf)) == some (#[303], #[11, 21, 30, 40])

/-- The gradient through two views of one parameter: each element gets its neighbour. -/
private def neighbourLoss
    {σ : Type}
    (params : Leaf .i32 #[6] (Tensor σ))
    (_ : Leaf .i32 #[3] (Tensor σ))
  : Stage σ (Scalar σ Int32) := do
  let odds : Tensor σ Int32 #[3] ← sliced params.leaf 0 1 3 2
  let evens : Tensor σ Int32 #[3] ← sliced params.leaf 0 0 3 2
  (← odds * evens).sum

private def oneToSix : Leaf .i32 #[6] Data :=
  ⟨⟨#[1, 2, 3, 4, 5, 6], rfl⟩⟩

#guard (evalCpu (solve neighbourLoss) { params := oneToSix, consts := weights3 }).map
  (fun s => (s.loss, s.grads.leaf)) == some (#[44], #[2, 1, 4, 3, 6, 5])

/-- The gradient of a view is the scatter through it: 0 at what the loss never read. -/
private def stridedLoss
    {σ : Type}
    (params : Leaf .i32 #[6] (Tensor σ))
    (c : Leaf .i32 #[3] (Tensor σ))
  : Stage σ (Scalar σ Int32) := do
  (← (← params.leaf.view everyOther) * c.leaf).sum

#guard (evalCpu (solve stridedLoss) { params := six, consts := weights3 }).map
  (fun s => (s.loss, s.grads.leaf)) == some (#[280], #[0, 1, 0, 2, 0, 3])

/-- The gradient of a slice past the end reaches only what is inside the buffer. -/
private def pastEndLoss
    {σ : Type}
    (params : Leaf .i32 #[6] (Tensor σ))
    (c : Leaf .i32 #[3] (Tensor σ))
  : Stage σ (Scalar σ Int32) := do
  let tail : Tensor σ Int32 #[3] ← sliced params.leaf 0 4 3
  (← tail * c.leaf).sum

#guard (evalCpu (solve pastEndLoss) { params := six, consts := weights3 }).map
  (fun s => (s.loss, s.grads.leaf)) == some (#[170], #[0, 0, 0, 0, 1, 2])

/-- A view may read one axis of the view along two of its buffer: the gradient is on them. -/
private def diagonalLoss
    {σ : Type}
    (params : Leaf .i32 #[2, 2] (Tensor σ))
    (c : Leaf .i32 #[2] (Tensor σ))
  : Stage σ (Scalar σ Int32) := do
  (← (← params.leaf.view diagonal) * c.leaf).sum

private def diagonalInputs : Args (Leaf .i32 #[2, 2]) (Leaf .i32 #[2]) Data :=
  { params := ⟨⟨#[1, 2, 3, 4], rfl⟩⟩, consts := ⟨⟨#[5, 7], rfl⟩⟩ }

#guard (evalCpu (solve diagonalLoss) diagonalInputs).map (fun s => (s.loss, s.grads.leaf)) ==
  some (#[33], #[5, 0, 0, 7])

private def rowLoss
    {σ : Type}
    (params : Leaf .i32 #[2, 3] (Tensor σ))
    (c : Leaf .i32 #[3] (Tensor σ))
  : Stage σ (Scalar σ Int32) := do
  let row : Tensor σ Int32 #[3] ← picked params.leaf 0 1
  (← row * c.leaf).sum

#guard (evalCpu (solve rowLoss) { params := twoByThree, consts := weights3 }).map
  (fun s => (s.loss, s.grads.leaf)) == some (#[32], #[0, 0, 0, 1, 2, 3])

/-- The gradient of a scatter is the view through it. -/
private def scatterLoss
    {σ : Type}
    (params : Leaf .i32 #[3] (Tensor σ))
    (c : Leaf .i32 #[6] (Tensor σ))
  : Stage σ (Scalar σ Int32) := do
  (← (← params.leaf.scatterAdd everyOther) * c.leaf).sum

#guard (evalCpu (solve scatterLoss) { params := weights3, consts := six }).map
  (fun s => (s.loss, s.grads.leaf)) == some (#[280], #[20, 40, 60])

--
-- Kernels
--

/--
A reduction and a diagonal of one product: the reduction's kernel adds the diagonal in its
epilogue, so the product stays a buffer and does not move into the reduction's body.
-/
private def rowSumsPlusDiagonal
    {σ : Type}
    (x : Leaf .i32 #[2, 2] (Tensor σ))
  : Stage σ (Leaf .i32 #[2] (Tensor σ)) := do
  let squares ← x.leaf * x.leaf
  let sums : Tensor σ Int32 #[2] :=
    (by simp [Shape.eraseAxis] : Shape.eraseAxis #[2, 2] 1 = #[2]) ▸ (← squares.reduce .add 1)
  let diagonal : Tensor σ Int32 #[2] ←
    squares.view ⟨⟨#[{ source := some 0 }, { source := some 0 }], rfl⟩⟩
  pure ⟨← sums + diagonal⟩

private def twoByTwo : Leaf .i32 #[2, 2] Data :=
  ⟨⟨#[1, 2, 3, 4], rfl⟩⟩

#guard (evalCpu rowSumsPlusDiagonal twoByTwo).map (·.leaf) == some #[6, 41]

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

private def eights (shape : Shape) : Eight shape Data :=
  let leaf (value : Int32) : Data .i32 shape := Vector.replicate shape.numel value
  { a := leaf 1, b := leaf 2, c := leaf 3, e := leaf 4, f := leaf 5, g := leaf 6, h := leaf 7,
    i := leaf 8 }

/--
Nine buffers for one chain of sums: eight inputs, all still read after it, and the sum. A kernel
binds eight at most, so the chain is two kernels.
-/
private def sumOfEight
    {σ : Type}
    (x : Eight #[4] (Tensor σ))
  : Stage σ (EightAnd #[4] #[4] (Tensor σ)) := do
  let sum ← (← (← (← (← (← (← x.a + x.b) + x.c) + x.e) + x.f) + x.g) + x.h) + x.i
  pure { inputs := x, sum, reduced := sum }

#guard (evalCpu sumOfEight (eights #[4])).map (·.sum) == some #[36, 36, 36, 36]

/--
A reduction that leaves two of the values it needs in their kernel, which then writes them beside
its own result: with its seven loads that is too many, so nothing moves into the reduction.
-/
private def cutByReduction
    {σ : Type}
    (x : Eight #[2, 2] (Tensor σ))
  : Stage σ (EightAnd #[2, 2] #[2] (Tensor σ)) := do
  let left ← x.a + x.b
  let right ← x.c + x.e
  let reduced : Tensor σ Int32 #[2] :=
    (by simp [Shape.eraseAxis] : Shape.eraseAxis #[2, 2] 1 = #[2]) ▸
      (← (← left * right).reduce .add 1)
  let sum ← (← (← (← left + right) + x.f) + x.g) + x.h
  pure { inputs := x, sum, reduced }

#guard (evalCpu cutByReduction (eights #[2, 2])).map (fun out => (out.sum, out.reduced)) ==
  some (#[28, 28, 28, 28], #[42, 42])

--
-- Optimizers
--

private structure Quadratic (d : DType) (F : DType → Shape → Type) where
  weight : F d #[2]
deriving PyTree

private def quadraticLoss
    {σ : Type}
    {d : DType}
    (params target : Quadratic d (Tensor σ))
  : Stage σ (Scalar σ d) :=
  sumSquaredError params.weight target.weight

private def quadraticInputs
    {d : DType}
    [OfScientific d.Host]
    [Neg d.Host]
    {State : (DType → Shape → Type) → Type}
    (state : State Data)
  : StepInputs (Quadratic d) (Quadratic d) State Data :=
  { params := ⟨⟨#[3.0, -1.0], rfl⟩⟩, state, batch := ⟨⟨#[1.0, 1.0], rfl⟩⟩ }

private def sgdStep
    {σ : Type}
    {d : DType}
    (rate : Float)
    (inputs : StepInputs (Quadratic d) (Quadratic d) NoState (Tensor σ))
  : Stage σ (StepOutputs d (Quadratic d) NoState (Tensor σ)) :=
  (sgd rate).step quadraticLoss inputs

private def momentumStep
    {σ : Type}
    {d : DType}
    (rate decay : Float)
    (inputs : StepInputs (Quadratic d) (Quadratic d) (MomentumState (Quadratic d)) (Tensor σ))
  : Stage σ (StepOutputs d (Quadratic d) (MomentumState (Quadratic d)) (Tensor σ)) :=
  (momentum rate decay).step quadraticLoss inputs

/-- One definition of a training step, staged and run at the dtype `d`. -/
private def trainsAt
    (d : DType)
    [OfScientific d.Host]
    [Neg d.Host]
    [BEq d.Host]
  : Bool :=
  let sgdWeight := (evalCpu (sgdStep (d := d) 0.25) (quadraticInputs {})).map (·.params.weight)
  let momentumWeight :=
    (evalCpu (momentumStep (d := d) 0.25 0.5)
      (quadraticInputs { velocity := ⟨⟨#[2.0, 0.0], rfl⟩⟩ })).map (·.params.weight)
  sgdWeight == some #[2.0, 0.0] && momentumWeight == some #[1.75, 0.0]

#guard trainsAt Float32
#guard trainsAt Float16

--
-- Loops
--

/-- `while_` that returns its last state. -/
private def loopWhile
    {σ : Type}
    {S : (DType → Shape → Type) → Type}
    [PyTree S]
    (init : S (Tensor σ))
    (cond : S (Tensor σ) → Stage σ (Scalar σ .i32))
    (body : S (Tensor σ) → Stage σ (S (Tensor σ)))
  : Stage σ (S (Tensor σ)) :=
  while_ init cond body pure

/-- A count of type `i32` beside a value of type `d`. -/
private structure Countdown (d : DType) (shape : Shape) (F : DType → Shape → Type) where
  left : F .i32 #[]
  value : F d shape
deriving PyTree

/-- `left` times `value`: zeros, with `value` added once for each unit of `left`. -/
private def addTimes
    {σ : Type}
    {d : DType}
    {shape : Shape}
    (inputs : Countdown d shape (Tensor σ))
  : Stage σ (Countdown d shape (Tensor σ)) := do
  let one ← Scalar.lit (1 : Int32)
  let zeros ← fill (d := d) shape Datatype.zero
  loopWhile (S := Countdown d shape) { left := inputs.left, value := zeros }
    (fun state => pure state.left)
    (fun state => do
      pure { left := ← state.left - one, value := ← state.value + inputs.value })

private def addTimesInputs
    {d : DType}
    [OfNat d.Host 1]
    [OfNat d.Host 2]
    [OfNat d.Host 3]
    (left : Int32)
  : Countdown d #[3] Data :=
  ⟨⟨#[left], rfl⟩, ⟨#[1, 2, 3], rfl⟩⟩

#guard (evalCpu (addTimes (d := Int32)) (addTimesInputs 4)).map (·.value) == some #[4, 8, 12]
#guard (evalCpu (addTimes (d := Int32)) (addTimesInputs 0)).map (·.value) == some #[0, 0, 0]
#guard (evalCpu (addTimes (d := Float16)) (addTimesInputs 2)).map (·.value) == some #[2, 4, 6]

/--
How many times `value` halves before it is 1 or less: the condition compares floats into an
integer mask.
-/
private def halvings
    {σ : Type}
    {d : DType}
    (inputs : Leaf d #[] (Tensor σ))
  : Stage σ (Leaf .i32 #[] (Tensor σ)) := do
  let one ← Scalar.lit (d := d) Datatype.one
  let two ← Scalar.lit (d := d) (Datatype.add Datatype.one Datatype.one)
  let start : Countdown d #[] (Tensor σ) :=
    { left := ← Scalar.lit (0 : Int32), value := inputs.leaf }
  let last ← loopWhile start
    (fun state => one.lt state.value)
    (fun state => do
      pure { left := ← state.left + (← Scalar.lit (1 : Int32)), value := ← state.value / two })
  pure ⟨last.left⟩

#guard (evalCpu (halvings (d := .f32)) ⟨⟨#[10], rfl⟩⟩).map (·.leaf) == some #[4]
#guard (evalCpu (halvings (d := .f16)) ⟨⟨#[10], rfl⟩⟩).map (·.leaf) == some #[4]
#guard (evalCpu (halvings (d := .f32)) ⟨⟨#[0.5], rfl⟩⟩).map (·.leaf) == some #[0]

private structure Tally (d : DType) (F : DType → Shape → Type) where
  left : F d #[]
  total : F d #[]
deriving PyTree

/-- `first * second`, counted by a loop over `second` inside a loop over `first`. -/
private def countCells
    {σ : Type}
    (inputs : Pair .i32 #[] #[] (Tensor σ))
  : Stage σ (Leaf .i32 #[] (Tensor σ)) := do
  let one ← Scalar.lit (1 : Int32)
  let rows ← loopWhile (S := Tally .i32) { left := inputs.first, total := ← Scalar.lit (0 : Int32) }
    (fun row => pure row.left)
    (fun row => do
      let cells ← loopWhile (S := Tally .i32) { left := inputs.second, total := row.total }
        (fun cell => pure cell.left)
        (fun cell => do pure { left := ← cell.left - one, total := ← cell.total + one })
      pure { left := ← row.left - one, total := cells.total })
  pure ⟨rows.total⟩

private def cells (first second : Int32) : Pair .i32 #[] #[] Data :=
  ⟨⟨#[first], rfl⟩, ⟨#[second], rfl⟩⟩

#guard (evalCpu countCells (cells 3 4)).map (·.leaf) == some #[12]
#guard (evalCpu countCells (cells 0 4)).map (·.leaf) == some #[0]
#guard (evalCpu countCells (cells 3 0)).map (·.leaf) == some #[0]

private structure Fibonacci (d : DType) (F : DType → Shape → Type) where
  current : F d #[]
  next : F d #[]
  left : F d #[]
deriving PyTree

/-- The Fibonacci number at `leaf`. Each iteration moves `next` to `current`, so no buffer
keeps its role from one iteration to the next. -/
private def fibonacci
    {σ : Type}
    (inputs : Leaf .i32 #[] (Tensor σ))
  : Stage σ (Leaf .i32 #[] (Tensor σ)) := do
  let one ← Scalar.lit (1 : Int32)
  let start : Fibonacci .i32 (Tensor σ) :=
    { current := ← Scalar.lit (0 : Int32), next := one, left := inputs.leaf }
  let last ← loopWhile start
    (fun fib => pure fib.left)
    (fun fib => do
      pure { current := fib.next, next := ← fib.current + fib.next, left := ← fib.left - one })
  pure ⟨last.current⟩

#guard (evalCpu fibonacci ⟨⟨#[10], rfl⟩⟩).map (·.leaf) == some #[55]
#guard (evalCpu fibonacci ⟨⟨#[0], rfl⟩⟩).map (·.leaf) == some #[0]

/-- `value` transposed once for each unit of `left`: the next state is a view of this one. -/
private def transposeTimes
    {σ : Type}
    (inputs : Countdown .i32 #[2, 2] (Tensor σ))
  : Stage σ (Leaf .i32 #[2, 2] (Tensor σ)) := do
  let one ← Scalar.lit (1 : Int32)
  let last ← loopWhile inputs
    (fun state => pure state.left)
    (fun state => do
      let flipped : Tensor σ Int32 #[2, 2] :=
        (by decide : Shape.swapAxes #[2, 2] 0 1 = #[2, 2]) ▸ (← state.value.swapAxes 0 1)
      pure { left := ← state.left - one, value := flipped })
  pure ⟨last.value⟩

private def transposeInputs (left : Int32) : Countdown .i32 #[2, 2] Data :=
  ⟨⟨#[left], rfl⟩, ⟨#[1, 2, 3, 4], rfl⟩⟩

#guard (evalCpu transposeTimes (transposeInputs 3)).map (·.leaf) == some #[1, 3, 2, 4]
#guard (evalCpu transposeTimes (transposeInputs 2)).map (·.leaf) == some #[1, 2, 3, 4]

/--
Values from before a loop outlive it or every iteration of it, whatever buffers its own values
reuse: `limit` is read by the condition, `doubled` by the body, and `tripled` only afterwards.
-/
private def loopInvariants
    {σ : Type}
    (inputs : Countdown .i32 #[3] (Tensor σ))
  : Stage σ (Leaf .i32 #[3] (Tensor σ)) := do
  let one ← Scalar.lit (1 : Int32)
  let doubled ← inputs.value + inputs.value
  let tripled ← doubled + inputs.value
  let limit ← inputs.left + inputs.left
  let start : Countdown .i32 #[3] (Tensor σ) :=
    { left := ← Scalar.lit (0 : Int32), value := inputs.value }
  let last ← loopWhile start
    (fun state => state.left.lt limit)
    (fun state => do
      let sum ← state.value + doubled
      let twice ← sum + sum
      pure { left := ← state.left + one, value := ← twice - sum })
  pure ⟨← last.value + tripled⟩

#guard (evalCpu loopInvariants (addTimesInputs 2)).map (·.leaf) == some #[12, 24, 36]

/-- An inner loop reads a value from before the outer loop, and one from the outer iteration. -/
private def nestedInvariants
    {σ : Type}
    (inputs : Countdown .i32 #[3] (Tensor σ))
  : Stage σ (Leaf .i32 #[3] (Tensor σ)) := do
  let one ← Scalar.lit (1 : Int32)
  let doubled ← inputs.value + inputs.value
  let rows ← loopWhile inputs
    (fun row => pure row.left)
    (fun row => do
      let shifted ← row.value + doubled
      let cells ← loopWhile (S := Countdown .i32 #[3]) { left := inputs.left, value := row.value }
        (fun cell => pure cell.left)
        (fun cell => do
          let sum ← cell.value + shifted
          pure { left := ← cell.left - one, value := ← sum + doubled })
      pure { left := ← row.left - one, value := ← cells.value - shifted })
  pure ⟨rows.value⟩

#guard (evalCpu nestedInvariants (addTimesInputs 2)).map (·.leaf) == some #[22, 44, 66]

private structure Twins (d : DType) (F : DType → Shape → Type) where
  left : F d #[]
  first : F d #[3]
  second : F d #[3]
deriving PyTree

/-- One value starts two variables of a loop's state, and one value is the next of both. -/
private def sharedState
    {σ : Type}
    (inputs : Countdown .i32 #[3] (Tensor σ))
  : Stage σ (Pair .i32 #[3] #[3] (Tensor σ)) := do
  let one ← Scalar.lit (1 : Int32)
  let start ← inputs.value + inputs.value
  let last ← loopWhile (S := Twins .i32) { left := inputs.left, first := start, second := start }
    (fun twins => pure twins.left)
    (fun twins => do
      let sum ← twins.first + twins.second
      pure { left := ← twins.left - one, first := sum, second := sum })
  pure ⟨last.first, last.second⟩

#guard (evalCpu sharedState (addTimesInputs 3)).map (fun out => (out.first, out.second)) ==
  some (#[16, 32, 48], #[16, 32, 48])

private def twins (left : Int32) : Twins .i32 Data :=
  ⟨⟨#[left], rfl⟩, ⟨#[1, 2, 3], rfl⟩, ⟨#[10, 20, 30], rfl⟩⟩

/-- Two loops in a row: the second starts from the first's state, and `sum` outlives both. -/
private def loopsInARow
    {σ : Type}
    (inputs : Twins .i32 (Tensor σ))
  : Stage σ (Pair .i32 #[3] #[3] (Tensor σ)) := do
  let one ← Scalar.lit (1 : Int32)
  let sum ← inputs.first + inputs.second
  let once ← loopWhile (S := Twins .i32) { inputs with first := sum }
    (fun state => pure state.left)
    (fun state => do
      pure { state with left := ← state.left - one, first := ← state.first + state.second })
  let twice ← loopWhile (S := Twins .i32)
      { left := inputs.left, first := once.first, second := once.first }
    (fun state => pure state.left)
    (fun state => do
      let sum ← state.first + state.second
      pure { left := ← state.left - one, first := sum, second := state.first })
  pure ⟨← twice.first + sum, twice.second⟩

#guard (evalCpu loopsInARow (twins 1)).map (fun out => (out.first, out.second)) ==
  some (#[53, 106, 159], #[21, 42, 63])

/-- The next state comes from outside the loop: a value from before it, and a literal. -/
private def resetState
    {σ : Type}
    (inputs : Twins .i32 (Tensor σ))
  : Stage σ (Twins .i32 (Tensor σ)) := do
  let one ← Scalar.lit (1 : Int32)
  let doubled ← inputs.first + inputs.first
  let sevens ← fill (d := Int32) #[3] 7
  loopWhile inputs
    (fun state => pure state.left)
    (fun state => do pure { left := ← state.left - one, first := doubled, second := sevens })

#guard (evalCpu resetState (twins 2)).map (fun out => (out.first, out.second)) ==
  some (#[2, 4, 6], #[7, 7, 7])

private structure Counted (d : DType) (F : DType → Shape → Type) where
  seen : F d #[]
  count : F d #[]
  value : F d #[3]
deriving PyTree

/-- The condition is a comparison of what the body counted, and not a variable of the state. -/
private def countUntil
    {σ : Type}
    (inputs : Countdown .i32 #[3] (Tensor σ))
  : Stage σ (Leaf .i32 #[3] (Tensor σ)) := do
  let one ← Scalar.lit (1 : Int32)
  let zero ← Scalar.lit (0 : Int32)
  let last ← loopWhile (S := Counted .i32) { seen := zero, count := zero, value := inputs.value }
    (fun state => do (← state.seen + one).lt inputs.left)
    (fun state => do
      let count ← state.count + one
      pure { seen := count, count, value := ← state.value + inputs.value })
  pure ⟨last.value⟩

#guard (evalCpu countUntil (addTimesInputs 3)).map (·.leaf) == some #[3, 6, 9]
#guard (evalCpu countUntil (addTimesInputs 0)).map (·.leaf) == some #[1, 2, 3]

private structure Rows (d : DType) (F : DType → Shape → Type) where
  left : F d #[]
  matrix : F d #[3, 3]
  sums : F d #[3]
deriving PyTree

/-- A reduction's kernel updates a variable of the state, and the next matrix views this one. -/
private def sumRows
    {σ : Type}
    (inputs : Rows .i32 (Tensor σ))
  : Stage σ (Pair .i32 #[3] #[3, 3] (Tensor σ)) := do
  let one ← Scalar.lit (1 : Int32)
  let last ← loopWhile inputs
    (fun state => pure state.left)
    (fun state => do
      let rowSums : Tensor σ Int32 #[3] :=
        (by simp [Shape.eraseAxis] : Shape.eraseAxis #[3, 3] 1 = #[3]) ▸
          (← state.matrix.reduce .add 1)
      let flipped : Tensor σ Int32 #[3, 3] :=
        (by decide : Shape.swapAxes #[3, 3] 0 1 = #[3, 3]) ▸ (← state.matrix.swapAxes 0 1)
      let spread : Tensor σ Int32 #[3, 3] ← state.sums.broadcast #[3]
      pure { left := ← state.left - one, matrix := ← flipped + spread,
             sums := ← rowSums + state.sums })
  pure ⟨last.sums, last.matrix⟩

private def rows (left : Int32) : Rows .i32 Data :=
  ⟨⟨#[left], rfl⟩, ⟨#[1, 2, 3, 4, 5, 6, 7, 8, 9], rfl⟩, ⟨#[1, 0, -1], rfl⟩⟩

#guard (evalCpu sumRows (rows 1)).map (fun out => (out.first, out.second)) ==
  some (#[7, 15, 23], #[2, 4, 6, 3, 5, 7, 4, 6, 8])

/-- A loop nothing reads is pruned like any other statement, even one that would never stop. -/
private def unusedEndlessLoop
    {σ : Type}
    (inputs : Pair .i32 #[2, 2] #[2] (Tensor σ))
  : Stage σ (Leaf .i32 #[2, 2] (Tensor σ)) := do
  let _ ← loopWhile (S := Leaf .i32 #[]) ⟨← Scalar.lit (1 : Int32)⟩ (pure ·.leaf) pure
  pure ⟨← reluBias inputs⟩

#guard (evalCpu unusedEndlessLoop reluBiasInputs).map (·.leaf) == some #[0, 0, 1, 2]

/-- How many times `first` doubles before it reaches `second`: the loop leaves with the count. -/
private def doublingsBelow
    {σ : Type}
    (inputs : Pair .i32 #[] #[] (Tensor σ))
  : Stage σ (Leaf .i32 #[] (Tensor σ)) := do
  let one ← Scalar.lit (1 : Int32)
  let start : Countdown .i32 #[] (Tensor σ) :=
    { left := ← Scalar.lit (0 : Int32), value := inputs.first }
  loop start fun again state => do
    branch (← state.value.lt inputs.second)
      (do again { left := ← state.left + one, value := ← state.value + state.value })
      (pure ⟨state.left⟩)

#guard (evalCpu doublingsBelow (cells 1 10)).map (·.leaf) == some #[4]
#guard (evalCpu doublingsBelow (cells 10 10)).map (·.leaf) == some #[0]

/-- `first * second` as in `countCells`, but the inner loop goes on with the outer one itself. -/
private def countCellsByJumps
    {σ : Type}
    (inputs : Pair .i32 #[] #[] (Tensor σ))
  : Stage σ (Leaf .i32 #[] (Tensor σ)) := do
  let one ← Scalar.lit (1 : Int32)
  let start : Tally .i32 (Tensor σ) := { left := inputs.first, total := ← Scalar.lit (0 : Int32) }
  loop start fun nextRow row => do
    branch row.left
      (loop (S := Tally .i32) { left := inputs.second, total := row.total } fun nextCell cell => do
        branch cell.left
          (do nextCell { left := ← cell.left - one, total := ← cell.total + one })
          (do nextRow { left := ← row.left - one, total := cell.total }))
      (pure ⟨row.total⟩)

#guard (evalCpu countCellsByJumps (cells 3 4)).map (·.leaf) == some #[12]
#guard (evalCpu countCellsByJumps (cells 0 4)).map (·.leaf) == some #[0]
#guard (evalCpu countCellsByJumps (cells 3 0)).map (·.leaf) == some #[0]

/--
`value` added once for each unit of `left` from 3 up. Below 3 the body goes on early, from a
branch whose results nothing reads, which stays because it can recur.
-/
private def addTimesFromThree
    {σ : Type}
    (inputs : Countdown .i32 #[3] (Tensor σ))
  : Stage σ (Countdown .i32 #[3] (Tensor σ)) := do
  let one ← Scalar.lit (1 : Int32)
  let three ← Scalar.lit (3 : Int32)
  let zeros ← fill (d := Int32) #[3] 0
  loop (S := Countdown .i32 #[3]) { left := inputs.left, value := zeros } fun again state => do
    branch state.left
      (do
        let left ← state.left - one
        let _ ← branch (← state.left.lt three) (again { state with left }) (pure state)
        again { left, value := ← state.value + inputs.value })
      (pure state)

#guard (evalCpu addTimesFromThree (addTimesInputs 5)).map (·.value) == some #[3, 6, 9]
#guard (evalCpu addTimesFromThree (addTimesInputs 2)).map (·.value) == some #[0, 0, 0]

--
-- Branches
--

/-- The square of `value` where `left` is nonzero, and its double where it is zero. -/
private def squareOrDouble
    {σ : Type}
    {d : DType}
    (inputs : Countdown d #[3] (Tensor σ))
  : Stage σ (Leaf d #[3] (Tensor σ)) :=
  branch inputs.left
    (do pure ⟨← inputs.value * inputs.value⟩)
    (do pure ⟨← inputs.value + inputs.value⟩)

#guard (evalCpu (squareOrDouble (d := .i32)) (addTimesInputs 1)).map (·.leaf) == some #[1, 4, 9]
#guard (evalCpu (squareOrDouble (d := .f16)) (addTimesInputs 0)).map (·.leaf) == some #[2, 4, 6]

/--
A sum that passes through a loop that never recurs, and is then read by a reduction and by a
product: the reduction leaves the sum's kernel to write it for the product.
-/
private def passedThrough
    {σ : Type}
    (inputs : Pair .i32 #[2] #[2] (Tensor σ))
  : Stage σ (Pair .i32 (Shape.eraseAxis #[2] 0) #[2] (Tensor σ)) := do
  let sum ← inputs.first + inputs.second
  let passed ← loop (S := Leaf .i32 #[2]) (O := Leaf .i32 #[2]) ⟨sum⟩ fun _ state => pure state
  let total ← passed.leaf.reduce .add 0
  pure ⟨total, ← passed.leaf * passed.leaf⟩

private def passedThroughInputs : Pair .i32 #[2] #[2] Data :=
  ⟨⟨#[1, 2], rfl⟩, ⟨#[3, 4], rfl⟩⟩

#guard (evalCpu passedThrough passedThroughInputs).map (fun out => (out.first, out.second)) ==
  some (#[10], #[16, 36])

-- A branch is total: it runs one arm once.
#guard match stageFn (O := Leaf .i32 #[3]) (squareOrDouble (d := .i32)) with
  | .ok term => decide term.Total
  | .error _ => false

/--
`c` times the sum of squares of `w` where `flag` is nonzero, and `c * (c + c)` where it is zero:
only the first arm reads `w`, so its gradient is zero after the second.
-/
private def branchLoss
    {σ : Type}
    (params : Leaf .i32 #[3] (Tensor σ))
    (consts : Pair .i32 #[] #[] (Tensor σ))
  : Stage σ (Scalar σ Int32) := do
  let c := consts.second
  let out : Leaf .i32 #[] (Tensor σ) ← branch consts.first
    (do pure ⟨← (← params.leaf * params.leaf).sum⟩)
    (do pure ⟨← c + c⟩)
  out.leaf * c

private def branchLossArgs (flag : Int32) : Args (Leaf .i32 #[3]) (Pair .i32 #[] #[]) Data :=
  { params := ⟨⟨#[1, 2, 3], rfl⟩⟩, consts := cells flag 2 }

#guard (evalCpu (solve branchLoss) (branchLossArgs 1)).map
  (fun out => (out.loss, out.grads.leaf)) == some (#[28], #[4, 8, 12])
#guard (evalCpu (solve branchLoss) (branchLossArgs 0)).map
  (fun out => (out.loss, out.grads.leaf)) == some (#[8], #[0, 0, 0])

--
-- Loops and gradients
--

/-- `x` doubled once for each unit of `times`. -/
private def doubleTimes
    {σ : Type}
    (x times : Leaf .i32 #[] (Tensor σ))
  : Stage σ (Scalar σ Int32) := do
  let one ← Scalar.lit (1 : Int32)
  let last ← loopWhile (S := Countdown .i32 #[]) { left := times.leaf, value := x.leaf }
    (fun state => pure state.left)
    (fun state => do
      pure { left := ← state.left - one, value := ← state.value + state.value })
  pure last.value

/-- A function that loops stages, and its term is not total. -/
private def doubleTimesTerm
  : Except String (Term ⟨[.tensor .i32 #[], .tensor .i32 #[]], []⟩ [.tensor .i32 #[]]) :=
  stageTerm fun
    | .cons x (.cons times .nil) => do pure (.cons (← doubleTimes ⟨x⟩ ⟨times⟩) .nil)

#guard match doubleTimesTerm with
  | .ok term => !decide term.Total
  | .error _ => false

private def mentions (message part : String) : Bool :=
  (message.splitOn part).length > 1

/-- `grad` takes a total term, so a loss that depends on a loop that recurs fails, and says why. -/
private def loopedLossError : Option String :=
  match Program.stage (solve doubleTimes) with
  | .ok _ => none
  | .error message => some message

#guard loopedLossError.any fun message => mentions message "grad" && mentions message "loop"

/-- A loop the loss does not depend on is pruned before the loss has to be total. -/
private def unusedLoopLoss
    {σ : Type}
    (x times : Leaf .i32 #[] (Tensor σ))
  : Stage σ (Scalar σ Int32) := do
  let _ ← doubleTimes x times
  x.leaf * x.leaf

#guard (evalCpu (solve unusedLoopLoss) { params := ⟨⟨#[3], rfl⟩⟩, consts := ⟨⟨#[2], rfl⟩⟩ }).map
  (fun out => (out.loss, out.grads.leaf)) == some (#[9], #[6])

--
-- Training loops
--

private def momentumTrain
    {σ : Type}
    {d : DType}
    (rate decay : Float)
    (inputs : TrainInputs (Quadratic d) (Quadratic d) (MomentumState (Quadratic d)) (Tensor σ))
  : Stage σ (StepOutputs d (Quadratic d) (MomentumState (Quadratic d)) (Tensor σ)) :=
  (momentum rate decay).train quadraticLoss inputs

private def momentumTrainInputs
    {d : DType}
    [OfScientific d.Host]
    [Neg d.Host]
    (steps : Int32)
  : TrainInputs (Quadratic d) (Quadratic d) (MomentumState (Quadratic d)) Data :=
  let start := quadraticInputs { velocity := ⟨⟨#[2.0, 0.0], rfl⟩⟩ }
  { params := start.params, state := start.state, batch := start.batch, steps := ⟨#[steps], rfl⟩ }

private abbrev Trained := Array Float32 × Array Float32 × Array Float32

private def trained
    (out : StepOutputs .f32 (Quadratic .f32) (MomentumState (Quadratic .f32)) Data)
  : Trained :=
  (out.loss.toArray, out.params.weight.toArray, out.state.velocity.weight.toArray)

/-- `steps` momentum steps, each a run of the one-step program on the outputs of the last. -/
private def trainedByRuns (steps : Nat) : Option Trained :=
  let result : Except String Trained := do
    let program ← Program.stage (momentumStep (d := .f32) 0.25 0.5)
    let start := momentumTrainInputs (d := .f32) 0
    let first : StepOutputs .f32 (Quadratic .f32) (MomentumState (Quadratic .f32)) Data :=
      { loss := ⟨#[0], rfl⟩, params := start.params, state := start.state }
    let last ← (List.range steps).foldlM (init := first) fun now _ =>
      Interp.run program { params := now.params, state := now.state, batch := start.batch }
    pure (trained last)
  result.toOption

/-- `steps` momentum steps as one run of the program that loops. -/
private def trainedByLoop (steps : Int32) : Option Trained :=
  let result : Except String Trained := do
    let program ← Program.stage (momentumTrain (d := .f32) 0.25 0.5)
    pure (trained (← Interp.run program (momentumTrainInputs steps)))
  result.toOption

#guard trainedByLoop 0 == trainedByRuns 0
#guard trainedByLoop 1 == trainedByRuns 1
#guard trainedByLoop 5 == trainedByRuns 5
#guard (trainedByLoop 1).map (·.2.1) == some #[1.75, 0.0]

private def mlpTrain
    {σ : Type}
    (inputs : TrainInputs (Mlp .i32) (Leaf .i32 #[2, 1]) NoState (Tensor σ))
  : Stage σ (StepOutputs .i32 (Mlp .i32) NoState (Tensor σ)) :=
  (sgd 1).train mlpLoss inputs

private def mlpTrainInputs (steps : Int32) :
    TrainInputs (Mlp .i32) (Leaf .i32 #[2, 1]) NoState Data :=
  { params := mlpInputs.params, state := {}, batch := mlpInputs.consts, steps := ⟨#[steps], rfl⟩ }

--
-- WebGPU differential tests against `Interp`
--

/-- The bytes of each leaf of `tree`, which tell apart `-0` and each NaN. -/
private def leafBytes
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (tree : P Data)
  : List (Array UInt8) :=
  PyTree.toList (fun d _ values => (encodeData d values.toArray).data) tree

private def leafValues
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (tree : P Data)
  : List (Array Float) :=
  PyTree.toList (fun _ _ values => values.toArray.map Datatype.toFloat) tree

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

private def checkGpuMatchesCpu
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (device : Device)
    (label : String)
    (f : {σ : Type} → I (Tensor σ) → Stage σ (O (Tensor σ)))
    (batches : List (I Data))
  : IO Unit := do
  let program ← IO.ofExcept (Program.stage f)
  checkWellFormed label program
  let exec ← compile device program
  for (inputs, idx) in batches.zipIdx do
    let cpuOut ← IO.ofExcept (Interp.run program inputs)
    let gpuOut ← exec.run inputs
    unless leafBytes cpuOut == leafBytes gpuOut do
      throw (.userError (s!"{label} (dispatch {idx}): GPU {leafValues gpuOut} != " ++
        s!"CPU {leafValues cpuOut}"))

/-- The steps of `program` that run a kernel. -/
private def kernelSteps
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    (program : Program I O)
  : Array (Step (PyTree.Pos I)) :=
  program.steps.filter fun step => step matches .elementwise .. || step matches .reduce ..

private def checkFusionCounts : IO Unit := do
  -- matmul + bias + relu: one kernel.
  let prog ← IO.ofExcept (Program.stage (O := Leaf .i32 #[2, 2])
    fun (args : Args (Mlp .i32) (Leaf .i32 #[2, 1]) (Tensor _)) => do
      let bEnc : Tensor _ Int32 #[2, 2] ← args.params.bEnc.broadcast #[2]
      pure ⟨← (← (← matmul args.params.x args.params.wEnc) + bEnc).relu⟩)
  unless (kernelSteps prog).size == 1 do
    throw (.userError s!"expected matmul+bias+relu in 1 kernel, got {(kernelSteps prog).size}")
  let mlpProg ← IO.ofExcept (Program.stage (solve mlpLoss))
  IO.println s!"Fusion: matmul+bias+relu in 1 kernel, mlpGrad in {(kernelSteps mlpProg).size}"
  -- Two values over one space come from one kernel that writes both.
  let pair ← IO.ofExcept (Program.stage (O := Pair .i32 #[2, 2] #[2, 2])
    fun (args : Pair .i32 #[2, 2] #[2, 2] (Tensor _)) => do
      let sum ← args.first + args.second
      pure ⟨sum, ← sum * sum⟩)
  let kernels := kernelSteps pair
  unless kernels.size == 1 && (kernels.flatMap (·.made)).size == 2 do
    throw (.userError s!"expected one kernel to write a sum and its square")
  -- Two values over one space that read the same buffers come from one kernel too, though
  -- neither reads the other.
  let siblings ← IO.ofExcept (Program.stage (O := Pair .i32 #[2, 2] #[2, 2])
    fun (args : Pair .i32 #[2, 2] #[2, 2] (Tensor _)) => do
      pure ⟨← args.first + args.second, ← args.first - args.second⟩)
  unless (kernelSteps siblings).size == 1 do
    throw (.userError s!"expected a sum and a difference in 1 kernel")
  -- A matmul reads its operand through a view that broadcasts it, so the operand's kernel does not
  -- go into the matmul's, which would compute each element of it once for each output column.
  let layers ← IO.ofExcept (Program.stage (O := Leaf .i32 #[2, 2])
    fun (args : Args (Mlp .i32) (Leaf .i32 #[2, 1]) (Tensor _)) => do
      let hidden ← (← args.params.x + args.params.wEnc).relu
      pure ⟨← matmul hidden args.params.wProj⟩)
  unless (kernelSteps layers).size == 2 do
    throw (.userError
      s!"expected an activation and a matmul in 2 kernels, got {(kernelSteps layers).size}")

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

private def checkKernelSuite (device : Device) : IO Unit := do
  checkGpuMatchesCpu device "rowSumsPlusDiagonal" rowSumsPlusDiagonal [twoByTwo]
  checkGpuMatchesCpu device "sumOfEight" sumOfEight [eights #[4]]
  checkGpuMatchesCpu device "cutByReduction" cutByReduction [eights #[2, 2]]

private def checkViewSuite (device : Device) : IO Unit := do
  checkGpuMatchesCpu device "slices" slices [six]
  checkGpuMatchesCpu device "sliceOfSlice" sliceOfSlice [six]
  checkGpuMatchesCpu device "rowAndColumn" rowAndColumn [twoByThree]
  checkGpuMatchesCpu device "scatters" scatters [scattersInputs]
  checkGpuMatchesCpu device "slicedFill" slicedFill [weights3]
  checkGpuMatchesCpu device "pickedOutside" pickedOutside [twoByThree]
  checkGpuMatchesCpu device "interleaved" interleaved [interleavedInputs]
  checkGpuMatchesCpu device "scatterOfNothing" scatterOfNothing [weights3]
  checkGpuMatchesCpu device "shiftedSum" shiftedSum [weights3]
  checkGpuMatchesCpu device "scatterPastEndLoss" (solve scatterPastEndLoss) [scatterPastEndInputs]
  checkGpuMatchesCpu device "neighbourLoss" (solve neighbourLoss)
    [{ params := oneToSix, consts := weights3 }]
  let sixWeighted : Args (Leaf .i32 #[6]) (Leaf .i32 #[3]) Data :=
    { params := six, consts := weights3 }
  checkGpuMatchesCpu device "stridedLoss" (solve stridedLoss) [sixWeighted]
  checkGpuMatchesCpu device "pastEndLoss" (solve pastEndLoss) [sixWeighted]
  checkGpuMatchesCpu device "diagonalLoss" (solve diagonalLoss) [diagonalInputs]
  checkGpuMatchesCpu device "rowLoss" (solve rowLoss) [{ params := twoByThree, consts := weights3 }]
  checkGpuMatchesCpu device "scatterLoss" (solve scatterLoss)
    [{ params := weights3, consts := six }]

private def checkLoopSuite (device : Device) : IO Unit := do
  checkGpuMatchesCpu device "passedThrough" passedThrough [passedThroughInputs]
  checkGpuMatchesCpu device "addTimesInt32" (addTimes (d := Int32))
    [addTimesInputs 4, addTimesInputs 0, addTimesInputs 1]
  checkGpuMatchesCpu device "addTimesUInt32" (addTimes (d := UInt32))
    [addTimesInputs 3, addTimesInputs 0]
  checkGpuMatchesCpu device "addTimesFloat32" (addTimes (d := Float32)) [addTimesInputs 3]
  checkGpuMatchesCpu device "addTimesFloat16" (addTimes (d := Float16)) [addTimesInputs 3]
  checkGpuMatchesCpu device "halvingsFloat32" (halvings (d := .f32))
    [⟨⟨#[10], rfl⟩⟩, ⟨⟨#[0.5], rfl⟩⟩, ⟨⟨#[0.0 / 0.0], rfl⟩⟩]
  checkGpuMatchesCpu device "halvingsFloat16" (halvings (d := .f16)) [⟨⟨#[10], rfl⟩⟩]
  checkGpuMatchesCpu device "reluEdges" (reluLeaf (d := .f32)) [reluEdges]
  checkGpuMatchesCpu device "nestedLoops" countCells
    [cells 3 4, cells 0 4, cells 3 0, cells 5 5]
  checkGpuMatchesCpu device "fibonacci" fibonacci
    [⟨⟨#[10], rfl⟩⟩, ⟨⟨#[0], rfl⟩⟩, ⟨⟨#[1], rfl⟩⟩]
  checkGpuMatchesCpu device "transposeTimes" transposeTimes
    [transposeInputs 3, transposeInputs 2, transposeInputs 0]
  checkGpuMatchesCpu device "loopInvariants" loopInvariants
    [addTimesInputs 2, addTimesInputs 0, addTimesInputs 5]
  checkGpuMatchesCpu device "nestedInvariants" nestedInvariants
    [addTimesInputs 2, addTimesInputs 0, addTimesInputs 4]
  checkGpuMatchesCpu device "sharedState" sharedState
    [addTimesInputs 3, addTimesInputs 0]
  checkGpuMatchesCpu device "loopsInARow" loopsInARow [twins 1, twins 0, twins 4]
  checkGpuMatchesCpu device "resetState" resetState [twins 2, twins 0]
  checkGpuMatchesCpu device "countUntil" countUntil
    [addTimesInputs 3, addTimesInputs 0, addTimesInputs 1]
  checkGpuMatchesCpu device "sumRows" sumRows [rows 1, rows 0, rows 4]
  checkGpuMatchesCpu device "unusedEndlessLoop" unusedEndlessLoop [reluBiasInputs]
  checkGpuMatchesCpu device "doublingsBelow" doublingsBelow
    [cells 1 10, cells 10 10, cells 3 1000]
  checkGpuMatchesCpu device "countCellsByJumps" countCellsByJumps
    [cells 3 4, cells 0 4, cells 3 0]
  checkGpuMatchesCpu device "addTimesFromThree" addTimesFromThree
    [addTimesInputs 5, addTimesInputs 2, addTimesInputs 0]
  checkGpuMatchesCpu device "squareOrDouble" (squareOrDouble (d := .i32))
    [addTimesInputs 1, addTimesInputs 0]
  checkGpuMatchesCpu device "squareOrDoubleFloat32" (squareOrDouble (d := .f32))
    [addTimesInputs 1, addTimesInputs 0]
  checkGpuMatchesCpu device "branchLoss" (solve (d := Int32) branchLoss)
    [branchLossArgs 1, branchLossArgs 0]
  -- One loaded program takes any number of steps: the count is an input.
  checkGpuMatchesCpu device "momentumTrain" (momentumTrain (d := Float32) 0.25 0.5)
    [momentumTrainInputs 0, momentumTrainInputs 1, momentumTrainInputs 5]
  checkGpuMatchesCpu device "momentumTrainFloat16" (momentumTrain (d := Float16) 0.25 0.5)
    [momentumTrainInputs 2]
  checkGpuMatchesCpu device "mlpTrain" mlpTrain
    [mlpTrainInputs 3, mlpTrainInputs 0]

private def detInt32 (shape : Shape) (seed : Nat) : Value Int32 shape :=
  Vector.ofFn fun i =>
    let x : Int := Int.ofNat ((i.val * 37 + seed * 13 + 7) % 19) - 9
    Int32.ofInt x

private def detFloat32 (shape : Shape) (seed : Nat) : Value Float32 shape :=
  Vector.ofFn fun i =>
    let x : Int := Int.ofNat ((i.val * 37 + seed * 13 + 7) % 19) - 9
    x.toFloat.toFloat32 * (0.125 : Float32)

private def checkGpuFloat32Close
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (device : Device)
    (label : String)
    (tol : Float)
    (f : {σ : Type} → I (Tensor σ) → Stage σ (O (Tensor σ)))
    (inputs : I Data)
  : IO Unit := do
  let program ← IO.ofExcept (Program.stage f)
  let exec ← compile device program
  let cpuOut ← IO.ofExcept (Interp.run program inputs)
  let gpuOut ← exec.run inputs
  for (cpuArr, gpuArr) in (leafValues cpuOut).zip (leafValues gpuOut) do
    if cpuArr.size != gpuArr.size then
      throw (.userError s!"{label}: size mismatch {gpuArr.size} != {cpuArr.size}")
    for i in [0:cpuArr.size] do
      let diff := Float.abs (cpuArr[i]! - gpuArr[i]!)
      if diff > tol then
        throw (.userError
          s!"{label}[{i}]: GPU {gpuArr[i]!} != CPU {cpuArr[i]!} (diff {diff} > {tol})")

private def matmulBiasReluShape
    {σ : Type}
    {d : DType}
    {m k n : Nat}
    (inputs : Args (Pair d #[m, k] #[k, n]) (Leaf d #[n]) (Tensor σ))
  : Stage σ (Leaf d #[m, n] (Tensor σ)) := do
  let bias : Tensor σ d #[m, n] ← inputs.consts.leaf.broadcast #[m]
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
    {σ : Type}
    {d : DType}
    {m k n : Nat}
    (inputs : Pair d #[k, m] #[n, k] (Tensor σ))
  : Stage σ (Leaf d #[m, n] (Tensor σ)) := do
  -- Exercises col-major A^T @ B^T tile loads on both operands.
  let aT : Tensor σ d #[m, k] := swapAxes2D k m ▸ (← inputs.first.swapAxes 0 1)
  let bT : Tensor σ d #[k, n] := swapAxes2D n k ▸ (← inputs.second.swapAxes 0 1)
  pure ⟨← matmul aT bT⟩

private def bmatmul4D
    {σ : Type}
    {d : DType}
    {b0 b1 m k n : Nat}
    (inputs : Pair d (#[b0, b1] ++ #[m, k]) (#[b0, b1] ++ #[k, n]) (Tensor σ))
  : Stage σ (Leaf d (#[b0, b1] ++ #[m, n]) (Tensor σ)) := do
  pure ⟨← bmatmul (batch := #[b0, b1]) inputs.first inputs.second⟩

private def broadcastBatchMatmul
    {σ : Type}
    {d : DType}
    {b m k n : Nat}
    (inputs : Pair d (#[b] ++ #[m, k]) #[k, n] (Tensor σ))
  : Stage σ (Leaf d (#[b] ++ #[m, n]) (Tensor σ)) := do
  let wBcast : Tensor σ d (#[b] ++ #[k, n]) ← inputs.second.broadcast #[b]
  pure ⟨← bmatmul (batch := #[b]) inputs.first wBcast⟩

private def aliasedMatmul
    {σ : Type}
    {d : DType}
    {n : Nat}
    (x : Leaf d #[n, n] (Tensor σ))
  : Stage σ (Leaf d #[n, n] (Tensor σ)) := do
  pure ⟨← matmul x.leaf x.leaf⟩

private def mediumMatmulLoss
    {σ : Type}
    (params : Pair .i32 #[19, 23] #[23, 17] (Tensor σ))
    (c : Leaf .i32 #[19, 17] (Tensor σ))
  : Stage σ (Scalar σ Int32) := do
  (← (← matmul params.first params.second) * c.leaf).sum

private def middleAxisReduce
    {σ : Type}
    (x : Leaf .i32 #[5, 11, 7] (Tensor σ))
  : Stage σ (Leaf .i32 (Shape.eraseAxis #[7, 11, 5] 1) (Tensor σ)) := do
  let swapped : Tensor σ Int32 #[7, 11, 5] :=
    (by decide : Shape.swapAxes #[5, 11, 7] 0 2 = #[7, 11, 5]) ▸ (← x.leaf.swapAxes 0 2)
  pure ⟨← swapped.reduce .add 1⟩

private def checkFloat16Suite (device : Device) : IO Unit := do
  checkGpuMatchesCpu device "lessThanFloat16" (lessThan (d := Float16)) [elemF16Inputs]
  checkGpuMatchesCpu device "matmulFloat16" (matmulLeaf (d := Float16)) [matmulF16Inputs]
  checkGpuMatchesCpu device "elemFloat16" (elemSuite (d := Float16)) [elemF16Inputs]
  checkGpuMatchesCpu device "matmulBiasReluFloat16" (matmulBiasReluLeaf (d := Float16))
    [matmulBiasReluF16Inputs]
  checkGpuMatchesCpu device "matmulTransposedFloat16" (matmulTransposedLeaf (d := Float16))
    [matmulF16Inputs]
  checkGpuMatchesCpu device "matmulGradFloat16" (solve (d := Float16) matmulLoss)
    [matmulLossF16Inputs]
  checkGpuMatchesCpu device "sgdStepFloat16" (sgdStep (d := Float16) 0.25) [quadraticInputs {}]
  checkGpuMatchesCpu device "momentumStepFloat16" (momentumStep (d := Float16) 0.25 0.5)
    [quadraticInputs { velocity := ⟨⟨#[2.0, 0.0], rfl⟩⟩ }]

private def checkMatmulSuite (device : Device) : IO Unit := do
  -- Matmuls with odd sizes, transposes, 4D and broadcast batches, aliasing, fused epilogues
  -- and backward passes.
  checkGpuMatchesCpu device "matmulSmall16x16NonMult"
    (matmulLeaf (d := Int32) (m := 13) (k := 19) (n := 11))
    [⟨detInt32 #[13, 19] 1, detInt32 #[19, 11] 2⟩]
  checkGpuMatchesCpu device "matmulMnistOutBiasRelu"
    (matmulBiasReluShape (d := Int32) (m := 32) (k := 64) (n := 10))
    [{ params := ⟨detInt32 #[32, 64] 3, detInt32 #[64, 10] 4⟩, consts := ⟨detInt32 #[10] 5⟩ }]
  checkGpuMatchesCpu device "matmulMedium32x32NonMult"
    (matmulLeaf (d := Int32) (m := 45) (k := 37) (n := 51))
    [⟨detInt32 #[45, 37] 6, detInt32 #[37, 51] 7⟩]
  checkGpuMatchesCpu device "matmulLarge64x64NonMultInt32"
    (matmulLeaf (d := Int32) (m := 70) (k := 49) (n := 67))
    [⟨detInt32 #[70, 49] 8, detInt32 #[49, 67] 9⟩]
  checkGpuFloat32Close device "matmulLarge64x64NonMultF32" 1e-4
    (matmulLeaf (m := 70) (k := 49) (n := 67))
    ⟨detFloat32 #[70, 49] 8, detFloat32 #[49, 67] 9⟩
  checkGpuFloat32Close device "matmulMnistHiddenF32BiasRelu" 1e-4
    (matmulBiasReluShape (m := 32) (k := 196) (n := 64))
    { params := ⟨detFloat32 #[32, 196] 10, detFloat32 #[196, 64] 11⟩
      consts := ⟨detFloat32 #[64] 12⟩ }
  checkGpuMatchesCpu device "matmulTransposedATBT"
    (transposedMatmuls (d := Int32) (m := 21) (k := 35) (n := 19))
    [⟨detInt32 #[35, 21] 13, detInt32 #[19, 35] 14⟩]
  checkGpuMatchesCpu device "matmul4DBatched"
    (bmatmul4D (d := Int32) (b0 := 2) (b1 := 3) (m := 19) (k := 25) (n := 17))
    [⟨detInt32 (#[2, 3] ++ #[19, 25]) 15, detInt32 (#[2, 3] ++ #[25, 17]) 16⟩]
  checkGpuMatchesCpu device "matmulBroadcastBatch"
    (broadcastBatchMatmul (d := Int32) (b := 3) (m := 17) (k := 21) (n := 13))
    [⟨detInt32 (#[3] ++ #[17, 21]) 17, detInt32 #[21, 13] 18⟩]
  checkGpuMatchesCpu device "matmulAliased" (aliasedMatmul (d := Int32) (n := 23))
    [⟨detInt32 #[23, 23] 19⟩]
  checkGpuMatchesCpu device "matmulBackwardGradNonMult" (solve (d := Int32) mediumMatmulLoss)
    [{ params := ⟨detInt32 #[19, 23] 20, detInt32 #[23, 17] 21⟩
       consts := ⟨detInt32 #[19, 17] 22⟩ }]
  checkGpuMatchesCpu device "hoistedMiddleAxisReduce" middleAxisReduce
    [⟨detInt32 #[5, 11, 7] 23⟩]

def main : IO Unit := do
  let device ← Device.create
  IO.println s!"WebGPU device: {← device.name}"
  checkFusionCounts
  -- Exercise repeated dispatch of the same compiled graph on different inputs.
  let reluBiasInputs2 : Pair .i32 #[2, 2] #[2] Data :=
    ⟨⟨#[-5, 4, 0, -1], rfl⟩, ⟨#[10, -2], rfl⟩⟩
  checkGpuMatchesCpu device "reluBias" reluBiasLeaf [reluBiasInputs, reluBiasInputs2]
  checkGpuMatchesCpu device "reluBiasTransposed" reluBiasTransposedLeaf
    [reluBiasInputs, reluBiasInputs2]
  checkGpuMatchesCpu device "unusedFailingMax" unusedFailingMax [reluBiasInputs]
  checkGpuMatchesCpu device "unusedMixedDType" unusedMixedDType [reluBiasInputs]
  checkGpuMatchesCpu device "matmulInt32" (matmulLeaf (d := Int32)) [matmulIntInputs]
  checkGpuMatchesCpu device "matmulFloat32" (matmulLeaf (d := Float32)) [matmulF32Inputs]
  checkGpuMatchesCpu device "lessThanInt32" (lessThan (d := Int32)) [lessThanInputs]
  checkGpuMatchesCpu device "lessThanUInt32" (lessThan (d := UInt32)) [lessThanInputs]
  checkGpuMatchesCpu device "lessThanFloat32" (lessThan (d := Float32)) [lessThanInputs]
  checkFloat16Suite device
  checkGpuMatchesCpu device "bmatmulInt32" bmatmulLeaf [bmatmulIntInputs]
  checkGpuMatchesCpu device "mlpGrad" (solve (d := Int32) mlpLoss) [mlpInputs]
  checkGpuMatchesCpu device "sharedGrad" (solve (d := Int32) sharedLoss) [sharedInputs]
  checkGpuMatchesCpu device "matmulGrad" (solve (d := Float32) matmulLoss) [matmulLossInputs]
  checkGpuMatchesCpu device "emptyGrad" (solve (d := Int32) emptyLoss) [emptyInputs]
  checkGpuMatchesCpu device "sgdStep" (sgdStep (d := Float32) 0.25) [quadraticInputs {}]
  -- Two consecutive momentum steps reusing one compiled graph.
  let mProgram ← IO.ofExcept (Program.stage (momentumStep (d := .f32) 0.25 0.5))
  let mExec ← compile device mProgram
  let mIn1 : StepInputs (Quadratic .f32) (Quadratic .f32) (MomentumState (Quadratic .f32)) Data
      :=
    quadraticInputs { velocity := ⟨⟨#[2, 0], rfl⟩⟩ }
  let mCpu1 ← IO.ofExcept (Interp.run mProgram mIn1)
  let mGpu1 ← mExec.run mIn1
  let mIn2 : StepInputs (Quadratic .f32) (Quadratic .f32) (MomentumState (Quadratic .f32)) Data
      :=
    { params := mGpu1.params, state := mGpu1.state, batch := mIn1.batch }
  let mCpu2 ← IO.ofExcept (Interp.run mProgram mIn2)
  let mGpu2 ← mExec.run mIn2
  unless mGpu1.params.weight.toArray == mCpu1.params.weight.toArray &&
         mGpu2.params.weight.toArray == mCpu2.params.weight.toArray do
    throw (.userError "multi-step momentum reuse mismatch")
  checkMatmulSuite device
  checkLoopReuse
  checkKernelSuite device
  checkViewSuite device
  checkLoopSuite device
  -- More elements than one dispatch dimension of 64-wide workgroups covers.
  checkGpuMatchesCpu device "flatDispatchSpill" (reluLeaf (d := .i32))
    [⟨detInt32 #[65535 * 64 + 1000] 24⟩]
  IO.println "All WebGPU differential tests passed!"

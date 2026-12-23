import Glean.Std.Image
import Glean.Std.NN
import Glean.Std.Sort
import Glean.Lower.Interp
import Glean.Lower.Program
import Glean.Lower.Backend
import Splat.Colmap
import Splat.Density
import Splat.Ply
import Splat.Tiles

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
    (f : I Tensor → O Tensor)
    (inputs : I HostData)
  : Option (O fun d _ => Array d.Host) :=
  let result : Except String (O fun d _ => Array d.Host) := do
    let program ← Program.stage f
    let out ← Interp.run program inputs
    pure (PyTree.map (fun _ _ v => v.toArray) out)
  result.toOption

private def detInt32 (shape : Shape) (seed : Nat) : Value Int32 shape :=
  Vector.ofFn fun i =>
    let x : Int := Int.ofNat ((i.val * 37 + seed * 13 + 7) % 19) - 9
    Int32.ofInt x

private def detFloat32 (shape : Shape) (seed : Nat) : Value Float32 shape :=
  Vector.ofFn fun i =>
    let x : Int := Int.ofNat ((i.val * 37 + seed * 13 + 7) % 19) - 9
    x.toFloat.toFloat32 * (0.125 : Float32)

/-- Whether each of `got` is within `tolerance` of the one of `wanted` in its place. -/
private def close (tolerance : Float) (got : Option (Array Float32)) (wanted : Array Float)
  : Bool :=
  got.any fun got => got.size == wanted.size &&
    (got.zip wanted).all fun (got, wanted) => (got.toFloat - wanted).abs ≤ tolerance

--
-- Operations
--

private def reluBias
    (inputs : Pair .i32 #[2, 2] #[2] Tensor)
  : Tensor Int32 #[2, 2] :=
  let b : Tensor Int32 #[2, 2] := inputs.second.broadcast #[2]
  (inputs.first + b).relu

private def reluBiasInputs : Pair .i32 #[2, 2] #[2] HostData :=
  ⟨⟨#[1, -3, 2, 0], rfl⟩, ⟨#[-1, 2], rfl⟩⟩

private def reluBiasLeaf
    (inputs : Pair .i32 #[2, 2] #[2] Tensor)
  : Leaf .i32 #[2, 2] Tensor :=
  ⟨reluBias inputs⟩

private def reluBiasTransposedLeaf
    (inputs : Pair .i32 #[2, 2] #[2] Tensor)
  : Leaf .i32 (Shape.swapAxes #[2, 2] 0 1) Tensor :=
  ⟨(reluBias inputs).swapAxes 0 1⟩

#guard (evalCpu reluBiasLeaf reluBiasInputs).map (·.leaf) == some #[0, 0, 1, 2]
#guard (evalCpu reluBiasTransposedLeaf reluBiasInputs).map (·.leaf) == some #[0, 1, 0, 2]

/-- Reducing `max` over an empty axis fails, unless lowering prunes it as undemanded. -/
private def failingMax : Tensor Int32 (Shape.eraseAxis #[0] 0) :=
  let empty : Tensor Int32 #[0] := literal ⟨#[], rfl⟩
  empty.reduce .max 0

private def unusedFailingMax
    (inputs : Pair .i32 #[2, 2] #[2] Tensor)
  : Leaf .i32 #[2, 2] Tensor :=
  let _ := failingMax
  ⟨reluBias inputs⟩

#guard (evalCpu (O := Leaf .i32 _) (fun _ => ⟨failingMax⟩) reluBiasInputs).isNone
#guard (evalCpu unusedFailingMax reluBiasInputs).map (·.leaf) == some #[0, 0, 1, 2]

/-- Statements the result does not depend on are pruned before lowering, whatever their dtype. -/
private def unusedMixedDType
    (inputs : Pair .i32 #[2, 2] #[2] Tensor)
  : Leaf .i32 #[2, 2] Tensor :=
  let _ := Scalar.lit (7 : UInt32)
  ⟨reluBias inputs⟩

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
    | .cons (x : Tensor Int32 #[2]) .nil => .cons (x + x) .nil
  doubled.toOption.map (·.lets)

#guard countAddStmts == some 1

/-- One graph built twice is one value, with one binding. -/
private def countSharedStmts : Option Nat :=
  let squared := stageTerm (inputs := [.tensor .i32 #[2]]) fun
    | .cons (x : Tensor Int32 #[2]) .nil => .cons ((x + x) * (x + x)) .nil
  squared.toOption.map (·.lets)

#guard countSharedStmts == some 2

/-- The bindings inside the loops of a term. -/
private def Glean.Term.letsInLoops
    {c : Context}
    {tys : List Ty}
  : Term c tys → Nat
  | .exit _ => 0
  | .let_ _ _ body => body.letsInLoops
  | .branch _ ifNonzero ifZero => ifNonzero.letsInLoops + ifZero.letsInLoops
  | .loop _ body rest => body.lets + rest.letsInLoops
  | .recur _ _ => 0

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

private def matmulIntInputs : Pair .i32 #[2, 2] #[2, 2] HostData :=
  ⟨⟨#[1, 2, 3, 4], rfl⟩, ⟨#[5, 6, 7, 8], rfl⟩⟩

private def matmulF32Inputs : Pair .f32 #[1, 2] #[2, 2] HostData :=
  ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩

private def matmulF16Inputs : Pair .f16 #[2, 3] #[3, 2] HostData :=
  ⟨⟨#[1.5, -2.0, 0.25, 0.1, 3.0, -0.5], rfl⟩,
   ⟨#[2.0, 0.5, -1.0, 3.0, 4.0, -0.25], rfl⟩⟩

private def bmatmulIntInputs : Pair .i32 (#[2] ++ #[1, 2]) (#[2] ++ #[2, 1]) HostData :=
  ⟨⟨#[1, 2, 5, 6], rfl⟩, ⟨#[3, 4, 7, 8], rfl⟩⟩

#guard (evalCpu (matmulLeaf (d := Int32)) matmulIntInputs).map (·.leaf) == some #[19, 22, 43, 50]
#guard (evalCpu (matmulLeaf (d := Float32)) matmulF32Inputs).map (·.leaf) == some #[4.0, 6.0]
#guard (evalCpu (matmulLeaf (d := Float16)) matmulF16Inputs).map (·.leaf) ==
  some #[6.0, -5.3125, -4.80078125, 9.171875]
#guard (evalCpu bmatmulLeaf bmatmulIntInputs).map (·.leaf) == some #[11, 83]

private def elemSuite
    {d : DType}
    (inputs : Pair d #[4] #[4] Tensor)
  : Leaf d #[4] Tensor :=
  let a := inputs.first
  let b := inputs.second
  let sum := a + b
  let diff := a - b
  let prod := sum * diff
  let absB := Rep.select (b.lt 0) (-b) b
  let quot := prod / (absB + 1)
  let negA := -a
  let below := Rep.select (negA.lt 0) (-1) 0
  let signNegA := Rep.select (Rep.lt 0 negA) 1 below
  ⟨(quot.relu) + signNegA⟩

private def reluLeaf
    {d : DType}
    {shape : Shape}
    (inputs : Leaf d shape Tensor)
  : Leaf d shape Tensor :=
  ⟨inputs.leaf.relu⟩

private def reluEdges : Leaf .f32 #[5] HostData :=
  ⟨⟨#[(-1.0 : Float32) / 0.0, -1.5, -0.0, 2.5, (1.0 : Float32) / 0.0], rfl⟩⟩

-- `select` keeps `-inf` out of the product that `x * (0 < x)` would make a NaN.
#guard (evalCpu (reluLeaf (d := .f32)) reluEdges).map (·.leaf) ==
  some #[0, 0, 0, 2.5, (1.0 : Float32) / 0.0]

private def elemF16Inputs : Pair .f16 #[4] #[4] HostData :=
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
  : Pair d #[4] #[4] HostData :=
  ⟨⟨#[0, 2, 5, 2], rfl⟩, ⟨#[2, 2, 0, 5], rfl⟩⟩

#guard (evalCpu (lessThan (d := Int32)) lessThanInputs).map (·.leaf) == some #[1, 0, 0, 1]
-- An unsigned difference wraps, so `lt` is a comparison and not the sign of one.
#guard (evalCpu (lessThan (d := UInt32)) lessThanInputs).map (·.leaf) == some #[1, 0, 0, 1]
#guard (evalCpu (lessThan (d := Float16)) elemF16Inputs).map (·.leaf) == some #[1, 1, 0, 1]

private def matmulBiasReluLeaf
    {d : DType}
    (inputs : Args (Pair d #[2, 3] #[3, 2]) (Leaf d #[2]) Tensor)
  : Leaf d #[2, 2] Tensor :=
  let bias : Tensor d #[2, 2] := inputs.consts.leaf.broadcast #[2]
  ⟨((matmul inputs.params.first inputs.params.second) + bias).relu⟩

private def matmulBiasReluF16Inputs :
    Args (Pair .f16 #[2, 3] #[3, 2]) (Leaf .f16 #[2]) HostData :=
  { params := matmulF16Inputs, consts := ⟨⟨#[-1.0, 6.0], rfl⟩⟩ }

private def matmulTransposedLeaf
    {d : DType}
    (inputs : Pair d #[2, 3] #[3, 2] Tensor)
  : Leaf d (Shape.swapAxes #[2, 2] 0 1) Tensor :=
  ⟨(matmul inputs.first inputs.second).swapAxes 0 1⟩

--
-- Gradients
--

private def solve
    {d : DType}
    {P C : (DType → Shape → Type) → Type}
    [PyTree P]
    [PyTree C]
    (f : P Tensor → C Tensor → Scalar d)
    (args : Args P C Tensor)
  : Solution d P Tensor :=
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
    (m : Mlp .i32 Tensor)
    (y : Leaf .i32 #[2, 1] Tensor)
  : Scalar Int32 :=
  let bEnc : Tensor Int32 #[2, 2] := m.bEnc.broadcast #[2]
  let enc := ((matmul m.x m.wEnc) + bEnc).relu
  let proj := matmul enc m.wProj
  let bOut : Tensor Int32 #[2, 1] := m.bOut.broadcast #[2]
  let diff := ((matmul proj m.wOut) + bOut) - y.leaf
  (diff * diff).sum

private def mlpInputs : Args (Mlp .i32) (Leaf .i32 #[2, 1]) HostData := {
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
    (params : Pair .i32 #[2] #[2] Tensor)
    (c : Leaf .i32 #[2] Tensor)
  : Scalar Int32 :=
  let x := params.first
  ((x * x) + (x * c.leaf)).sum

private def sharedInputs : Args (Pair .i32 #[2] #[2]) (Leaf .i32 #[2]) HostData :=
  { params := ⟨⟨#[3, -2], rfl⟩, ⟨#[5, 5], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def shared : Option (Solution .i32 (Pair .i32 #[2] #[2]) fun d _ => Array d.Host) :=
  evalCpu (solve sharedLoss) sharedInputs

#guard shared.map (·.grads.first) == some #[7, -3]
#guard shared.map (·.grads.second) == some #[0, 0]

private def matmulLoss
    {d : DType}
    (params : Pair d #[1, 2] #[2, 2] Tensor)
    (c : Leaf d #[1, 2] Tensor)
  : Scalar d :=
  ((matmul params.first params.second) * c.leaf).sum

private def matmulLossInputs : Args (Pair .f32 #[1, 2] #[2, 2]) (Leaf .f32 #[1, 2]) HostData :=
  { params := ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def matmulLossF16Inputs : Args (Pair .f16 #[1, 2] #[2, 2]) (Leaf .f16 #[1, 2]) HostData :=
  { params := ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def matmulGrads :
    Option (Solution .f32 (Pair .f32 #[1, 2] #[2, 2]) fun d _ => Array d.Host) :=
  evalCpu (solve (d := Float32) matmulLoss) matmulLossInputs

#guard matmulGrads.map (·.grads.first) == some #[2.0, 3.5]
#guard matmulGrads.map (·.grads.second) == some #[1.5, 1.5, 2.0, 2.0]
#guard (evalCpu (solve (d := Float16) matmulLoss) matmulLossF16Inputs).map (·.grads.first) ==
  some #[2.0, 3.5]

private def emptyLoss
    (x : Leaf .i32 #[3, 0] Tensor)
    (_ : Leaf .i32 #[] Tensor)
  : Scalar Int32 :=
  x.leaf.sum

private def emptyInputs : Args (Leaf .i32 #[3, 0]) (Leaf .i32 #[]) HostData :=
  { params := ⟨⟨#[], rfl⟩⟩, consts := ⟨⟨#[0], rfl⟩⟩ }

#guard (evalCpu (solve emptyLoss) emptyInputs).map
  (fun s => (s.loss, s.grads.leaf)) == some (#[0], #[])

/-- A comparison is flat wherever it is defined, so it passes no gradient to its operands. -/
private def maskedLoss
    (params : Pair .i32 #[2] #[2] Tensor)
    (c : Leaf .i32 #[2] Tensor)
  : Scalar Int32 :=
  (params.first * (params.first.lt c.leaf)).sum

#guard (evalCpu (solve maskedLoss) sharedInputs).map (·.grads.first) == some #[0, 1]

--
-- Views and scatter
--

private def sliced
    {d : DType}
    {shape out : Shape}
    (t : Tensor d shape)
    (axis : Fin shape.size)
    (start count : Nat)
    (step : Nat := 1)
    (same : shape.set axis.val count = out := by decide)
  : Tensor d out :=
  (same ▸ (t.slice axis start count step))

private def picked
    {d : DType}
    {shape out : Shape}
    (t : Tensor d shape)
    (axis : Fin shape.size)
    (index : Nat)
    (same : shape.eraseAxis axis = out := by simp [Shape.eraseAxis_eq])
  : Tensor d out :=
  (same ▸ (t.pick axis index))

private def six : Leaf .i32 #[6] HostData :=
  ⟨⟨#[10, 20, 30, 40, 50, 60], rfl⟩⟩

private def twoByThree : Leaf .i32 #[2, 3] HostData :=
  ⟨⟨#[1, 2, 3, 4, 5, 6], rfl⟩⟩

private def weights3 : Leaf .i32 #[3] HostData :=
  ⟨⟨#[1, 2, 3], rfl⟩⟩

/-- Every other element from the second, and four from the fifth, which is past the end. -/
private def slices
    (x : Leaf .i32 #[6] Tensor)
  : Pair .i32 #[3] #[4] Tensor :=
  ⟨sliced x.leaf 0 1 3 2, sliced x.leaf 0 4 4⟩

#guard (evalCpu slices six).map (fun out => (out.first, out.second)) ==
  some (#[20, 40, 60], #[50, 60, 0, 0])

/-- A slice of a slice is 0 where it is past the inner slice, though inside the buffer. -/
private def sliceOfSlice
    (x : Leaf .i32 #[6] Tensor)
  : Leaf .i32 #[4] Tensor :=
  let inner : Tensor Int32 #[3] := sliced x.leaf 0 0 3
  ⟨sliced inner 0 1 4⟩

#guard (evalCpu sliceOfSlice six).map (·.leaf) == some #[20, 30, 0, 0]

private def rowAndColumn
    (x : Leaf .i32 #[2, 3] Tensor)
  : Pair .i32 #[3] #[2] Tensor :=
  ⟨picked x.leaf 0 1, picked x.leaf 1 2⟩

#guard (evalCpu rowAndColumn twoByThree).map (fun out => (out.first, out.second)) ==
  some (#[4, 5, 6], #[3, 6])

/-- The view that reads every other element of six from the second. -/
private def everyOther : View #[6] #[3] :=
  (by decide : (#[6] : Shape).set 0 3 = #[3]) ▸ View.narrow #[6] 0 1 3 2

/-- The view of a 2 × 2 matrix's diagonal: both of its axes step along the view's one. -/
private def diagonal : View #[2, 2] #[2] :=
  ⟨⟨#[{ source := some 0 }, { source := some 0 }], rfl⟩⟩

/--
A scatter puts each element where a view reads it and 0 elsewhere, and adds up what a view reads
at one element: the columns, through a view that repeats a row.
-/
private def scatters
    (x : Pair .i32 #[3] #[2, 3] Tensor)
  : Pair .i32 #[6] #[3] Tensor :=
  ⟨x.first.scatterAdd everyOther, x.second.scatterAdd ((View.id #[3]).broadcast #[2])⟩

private def scattersInputs : Pair .i32 #[3] #[2, 3] HostData :=
  ⟨⟨#[1, 2, 3], rfl⟩, twoByThree.leaf⟩

#guard (evalCpu scatters scattersInputs).map (fun out => (out.first, out.second)) ==
  some (#[0, 1, 0, 2, 0, 3], #[5, 7, 9])

/-- A view of a broadcast literal past its end is 0 there, like any view: `[7, 7, 7][2:5] + x`. -/
private def slicedFill
    (x : Leaf .i32 #[3] Tensor)
  : Leaf .i32 #[3] Tensor :=
  let sevens : Tensor Int32 #[3] := fill #[3] 7
  let tail : Tensor Int32 #[3] := sliced sevens 0 2 3
  ⟨tail + x.leaf⟩

#guard (evalCpu slicedFill weights3).map (·.leaf) == some #[8, 2, 3]

/-- A view with no axes that reads outside its buffer is 0: the fourth column of a row of three. -/
private def pickedOutside
    (x : Leaf .i32 #[2, 3] Tensor)
  : Leaf .i32 #[] Tensor :=
  let column : Tensor Int32 #[2] := picked x.leaf 1 3
  ⟨picked column 0 0⟩

#guard (evalCpu pickedOutside twoByThree).map (·.leaf) == some #[0]

/-- Two scatters in one kernel: the even elements from one operand, the odd from the other. -/
private def interleaved
    (x : Pair .i32 #[3] #[3] Tensor)
  : Leaf .i32 #[6] Tensor :=
  let evens : View #[6] #[3] :=
    (by decide : (#[6] : Shape).set 0 3 = #[3]) ▸ View.narrow #[6] 0 0 3 2
  ⟨(x.first.scatterAdd evens) + (x.second.scatterAdd everyOther)⟩

private def interleavedInputs : Pair .i32 #[3] #[3] HostData :=
  ⟨⟨#[1, 2, 3], rfl⟩, ⟨#[10, 20, 30], rfl⟩⟩

#guard (evalCpu interleaved interleavedInputs).map (·.leaf) == some #[1, 10, 2, 20, 3, 30]

/-- A scatter of a view that reads nowhere is 0 everywhere, and loads nothing. -/
private def scatterOfNothing
    (x : Leaf .i32 #[3] Tensor)
  : Leaf .i32 #[2] Tensor :=
  let outside : Tensor Int32 #[] := picked x.leaf 0 5
  ⟨outside.scatterAdd ⟨⟨#[{ source := none }], rfl⟩⟩⟩

#guard (evalCpu scatterOfNothing weights3).map (·.leaf) == some #[0, 0]

/--
A shifted scatter folded into the body of a sum, whose first iteration is at the constant
coordinate 0, below the scatter's offset.
-/
private def shiftedSum
    (x : Leaf .i32 #[3] Tensor)
  : Leaf .i32 #[] Tensor :=
  let shifted : View #[4] #[3] :=
    (by decide : (#[4] : Shape).set 0 3 = #[3]) ▸ View.narrow #[4] 0 1 3 1
  ⟨(x.leaf.scatterAdd shifted).sum⟩

#guard (evalCpu shiftedSum weights3).map (·.leaf) == some #[6]

/--
The gradient of a scatter through a view past the end of its buffer reaches only the elements the
view reads inside it: the adjoint is a view of a broadcast literal, which is 0 past the end too.
-/
private def scatterPastEndLoss
    (params : Leaf .i32 #[4] Tensor)
    (c : Leaf .i32 #[4] Tensor)
  : Scalar Int32 :=
  let pastEnd : View #[6] #[4] :=
    (by decide : (#[6] : Shape).set 0 4 = #[4]) ▸ View.narrow #[6] 0 4 4
  let scattered := (params.leaf.scatterAdd pastEnd).sum
  scattered + ((params.leaf * c.leaf).sum)

private def scatterPastEndInputs : Args (Leaf .i32 #[4]) (Leaf .i32 #[4]) HostData :=
  { params := ⟨⟨#[1, 2, 3, 4], rfl⟩⟩, consts := ⟨⟨#[10, 20, 30, 40], rfl⟩⟩ }

#guard (evalCpu (solve scatterPastEndLoss) scatterPastEndInputs).map
  (fun s => (s.loss, s.grads.leaf)) == some (#[303], #[11, 21, 30, 40])

/-- The gradient through two views of one parameter: each element gets its neighbour. -/
private def neighbourLoss
    (params : Leaf .i32 #[6] Tensor)
    (_ : Leaf .i32 #[3] Tensor)
  : Scalar Int32 :=
  let odds : Tensor Int32 #[3] := sliced params.leaf 0 1 3 2
  let evens : Tensor Int32 #[3] := sliced params.leaf 0 0 3 2
  (odds * evens).sum

private def oneToSix : Leaf .i32 #[6] HostData :=
  ⟨⟨#[1, 2, 3, 4, 5, 6], rfl⟩⟩

#guard (evalCpu (solve neighbourLoss) { params := oneToSix, consts := weights3 }).map
  (fun s => (s.loss, s.grads.leaf)) == some (#[44], #[2, 1, 4, 3, 6, 5])

/-- The gradient of a view is the scatter through it: 0 at what the loss never read. -/
private def stridedLoss
    (params : Leaf .i32 #[6] Tensor)
    (c : Leaf .i32 #[3] Tensor)
  : Scalar Int32 :=
  ((params.leaf.view everyOther) * c.leaf).sum

#guard (evalCpu (solve stridedLoss) { params := six, consts := weights3 }).map
  (fun s => (s.loss, s.grads.leaf)) == some (#[280], #[0, 1, 0, 2, 0, 3])

/-- The gradient of a slice past the end reaches only what is inside the buffer. -/
private def pastEndLoss
    (params : Leaf .i32 #[6] Tensor)
    (c : Leaf .i32 #[3] Tensor)
  : Scalar Int32 :=
  let tail : Tensor Int32 #[3] := sliced params.leaf 0 4 3
  (tail * c.leaf).sum

#guard (evalCpu (solve pastEndLoss) { params := six, consts := weights3 }).map
  (fun s => (s.loss, s.grads.leaf)) == some (#[170], #[0, 0, 0, 0, 1, 2])

/-- A view may read one axis of the view along two of its buffer: the gradient is on them. -/
private def diagonalLoss
    (params : Leaf .i32 #[2, 2] Tensor)
    (c : Leaf .i32 #[2] Tensor)
  : Scalar Int32 :=
  ((params.leaf.view diagonal) * c.leaf).sum

private def diagonalInputs : Args (Leaf .i32 #[2, 2]) (Leaf .i32 #[2]) HostData :=
  { params := ⟨⟨#[1, 2, 3, 4], rfl⟩⟩, consts := ⟨⟨#[5, 7], rfl⟩⟩ }

#guard (evalCpu (solve diagonalLoss) diagonalInputs).map (fun s => (s.loss, s.grads.leaf)) ==
  some (#[33], #[5, 0, 0, 7])

private def rowLoss
    (params : Leaf .i32 #[2, 3] Tensor)
    (c : Leaf .i32 #[3] Tensor)
  : Scalar Int32 :=
  let row : Tensor Int32 #[3] := picked params.leaf 0 1
  (row * c.leaf).sum

#guard (evalCpu (solve rowLoss) { params := twoByThree, consts := weights3 }).map
  (fun s => (s.loss, s.grads.leaf)) == some (#[32], #[0, 0, 0, 1, 2, 3])

/-- The gradient of a scatter is the view through it. -/
private def scatterLoss
    (params : Leaf .i32 #[3] Tensor)
    (c : Leaf .i32 #[6] Tensor)
  : Scalar Int32 :=
  ((params.leaf.scatterAdd everyOther) * c.leaf).sum

#guard (evalCpu (solve scatterLoss) { params := weights3, consts := six }).map
  (fun s => (s.loss, s.grads.leaf)) == some (#[280], #[20, 40, 60])

--
-- Math and conversions
--

private def expAndSqrt {d : DType} (x : Leaf d #[4] Tensor) : Pair d #[4] #[4] Tensor :=
  ⟨x.leaf.exp, x.leaf.sqrt⟩

private def expAndSqrtInputs : Leaf .f32 #[4] HostData :=
  ⟨⟨#[0, 0.25, 1, 2.25], rfl⟩⟩

/-- None has an exponential or a root next to a whole number, where a device's last bit decides. -/
private def expAndSqrtInts : Leaf .i32 #[4] HostData :=
  ⟨⟨#[2, 3, 5, 10], rfl⟩⟩

#guard (evalCpu expAndSqrt expAndSqrtInputs).map (fun out => (out.first, out.second)) ==
  some (#[0, 0.25, 1, 2.25].map fun x : Float => x.exp.toFloat32, #[0, 0.5, 1, 1.5])
-- An integer's are those of the value as an `f32`, toward zero.
#guard (evalCpu expAndSqrt expAndSqrtInts).map (fun out => (out.first, out.second)) ==
  some (#[7, 20, 148, 22026], #[1, 1, 2, 3])

private def roots (x : Leaf .i32 #[4] Tensor) : Leaf .i32 #[4] Tensor :=
  ⟨x.leaf.sqrt⟩

-- Past where an `f32` holds every whole number: 16793603 is 4098² - 1, and 4098² as an `f32`.
#guard (evalCpu roots ⟨⟨#[16793603, 16793604, 1073741824, 2147483647], rfl⟩⟩).map (·.leaf) ==
  some #[4098, 4098, 32768, 46340]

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

private def convertedInputs : Leaf .f32 #[6] HostData :=
  ⟨⟨#[0, 1.75, -1.75, 3e9, -3e9, 5e9], rfl⟩⟩

private def convertedOutputs : Option (Converted fun d _ => Array d.Host) :=
  evalCpu converted convertedInputs

#guard convertedOutputs.map (·.signed) == some #[0, 1, -1, 2147483647, -2147483648, 2147483647]
#guard convertedOutputs.map (·.unsigned) == some #[0, 1, 0, 3000000000, 0, 4294967295]
#guard convertedOutputs.map (·.bits) == some (convertedInputs.leaf.toArray.map Float32.toBits)
#guard convertedOutputs.map (·.back) == some convertedInputs.leaf.toArray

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

private def convertedIntsInputs : Leaf .i32 #[4] HostData :=
  ⟨⟨#[-7, 0, 7, 1000], rfl⟩⟩

private def convertedIntsOutputs : Option (ConvertedInts fun d _ => Array d.Host) :=
  evalCpu convertedInts convertedIntsInputs

#guard convertedIntsOutputs.map (·.floats) == some #[-7, 0, 7, 1000]
#guard convertedIntsOutputs.map (·.halves) == some #[-7, 0, 7, 1000]
#guard convertedIntsOutputs.map (·.unsigned) == some #[0, 0, 7, 1000]
#guard convertedIntsOutputs.map (·.bits) == some #[4294967289, 0, 7, 1000]
#guard convertedIntsOutputs.map (·.saturated) == some #[2147483647, 0, 7, 1000]

private structure Halves (F : DType → Shape → Type) where
  halves : F .f16 #[4]
  bits : F .u32 #[4]
  back : F .f16 #[4]
deriving PyTree

/-- The bits of a 16-bit float are the low bits of a word. -/
private def halves (x : Leaf .f32 #[4] Tensor) : Halves Tensor :=
  let halves := x.leaf.cast .f16
  { halves, bits := halves.bitcast .u32, back := (halves.bitcast .u32).bitcast .f16 }

private def halvesInputs : Leaf .f32 #[4] HostData :=
  ⟨⟨#[0.5, -1.5, 3.25, 1000.5], rfl⟩⟩

#guard (evalCpu halves halvesInputs).map (fun out => (out.halves, out.bits, out.back)) ==
  some (#[0.5, -1.5, 3.25, 1000.5], #[0x3800, 0xbe00, 0x4280, 0x63d1], #[0.5, -1.5, 3.25, 1000.5])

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

private def arithmeticInputs : Pair .i32 #[4] #[4] HostData :=
  ⟨⟨#[7, -7, 9, -1], rfl⟩, ⟨#[2, 2, -4, -4], rfl⟩⟩

private def arithmeticOutputs : Option (Arithmetic fun d _ => Array d.Host) :=
  evalCpu arithmetic arithmeticInputs

#guard arithmeticOutputs.map (·.magnitudes) == some #[7, 7, 9, 1]
#guard arithmeticOutputs.map (·.greater) == some #[7, 2, 9, -1]
#guard arithmeticOutputs.map (·.lesser) == some #[2, -7, -4, -4]
-- A remainder has the sign of what is divided, as the division rounds toward zero.
#guard arithmeticOutputs.map (·.remainders) == some #[1, -1, 1, -1]
#guard arithmeticOutputs.map (·.mean) == some #[2]
#guard arithmeticOutputs.map (·.trailing) == some #[7, 7, -7, -7, 9, 9, -1, -1]

private def unsignedRemainders (x : Pair .u32 #[2] #[2] Tensor) : Leaf .u32 #[2] Tensor :=
  ⟨x.first % x.second⟩

private def unsignedRemaindersInputs : Pair .u32 #[2] #[2] HostData :=
  ⟨⟨#[7, 4000000000], rfl⟩, ⟨#[4, 7], rfl⟩⟩

#guard (evalCpu unsignedRemainders unsignedRemaindersInputs).map (·.leaf) == some #[3, 3]

private def sigmoids (x : Leaf .f32 #[3] Tensor) : Leaf .f32 #[3] Tensor :=
  ⟨x.leaf.sigmoid⟩

#guard (evalCpu sigmoids ⟨⟨#[0, 20, -100], rfl⟩⟩).map (·.leaf) == some #[0.5, 1, 0]

/-- `exp` is its own derivative, and the derivative of `sqrt` is half its reciprocal. -/
private def expSqrtLoss
    (x : Pair .f32 #[2] #[2] Tensor)
    (c : Leaf .f32 #[2] Tensor)
  : Scalar .f32 :=
  (x.first.exp * c.leaf + x.second.sqrt).sum

private def expSqrtInputs : Args (Pair .f32 #[2] #[2]) (Leaf .f32 #[2]) HostData :=
  { params := ⟨⟨#[0, 0], rfl⟩, ⟨#[4, 0.25], rfl⟩⟩, consts := ⟨⟨#[3, 5], rfl⟩⟩ }

#guard (evalCpu (solve expSqrtLoss) expSqrtInputs).map
  (fun s => (s.loss, s.grads.first, s.grads.second)) == some (#[10.5], #[3, 5], #[0.25, 1])

/-- A cast between floats passes its cotangent back as a cast, and one to an integer passes none. -/
private def castLoss
    (x : Pair .f32 #[2] #[2] Tensor)
    (c : Leaf .f16 #[2] Tensor)
  : Scalar .f16 :=
  ((x.first.cast .f16 + (x.second.cast .i32).cast .f16) * c.leaf).sum

private def castInputs : Args (Pair .f32 #[2] #[2]) (Leaf .f16 #[2]) HostData :=
  { params := ⟨⟨#[1.5, 2], rfl⟩, ⟨#[4, 0.25], rfl⟩⟩, consts := ⟨⟨#[3, -0.5], rfl⟩⟩ }

#guard (evalCpu (solve castLoss) castInputs).map
  (fun s => (s.loss, s.grads.first, s.grads.second)) == some (#[15.5], #[3, -0.5], #[0, 0])

--
-- Indexed reads and writes
--

/-- A transpose, as a gather: element (i, j) is the matrix's element (j, i). -/
private def transposedByGather (x : Leaf .i32 #[2, 3] Tensor) : Leaf .i32 #[3, 2] Tensor :=
  ⟨x.leaf.gather (coordinate #[3, 2] 1 * 3 + coordinate #[3, 2] 0)⟩

#guard (evalCpu transposedByGather twoByThree).map (·.leaf) == some #[1, 4, 2, 5, 3, 6]

/-- A gather reads 0 at an index outside the tensor, and reads a view in the view's own order. -/
private def gathers (x : Pair .i32 #[2, 3] #[5] Tensor) : Pair .i32 #[5] #[5] Tensor :=
  ⟨x.first.gather x.second, (x.first.swapAxes 0 1).gather x.second⟩

private def gathersInputs : Pair .i32 #[2, 3] #[5] HostData :=
  ⟨twoByThree.leaf, ⟨#[5, 0, 6, -1, 2], rfl⟩⟩

#guard (evalCpu gathers gathersInputs).map (fun out => (out.first, out.second)) ==
  some (#[6, 1, 0, 0, 3], #[6, 1, 0, 0, 2])

/-- A scatter adds up the elements that share an index, and drops one whose index is outside. -/
private def scatteredAt
    {d : DType}
    {n : Nat}
    (raw : Shape)
    (x : Args (Leaf d #[n]) (Leaf .i32 #[n]) Tensor)
  : Leaf d raw Tensor :=
  ⟨x.params.leaf.scatterAddAt raw x.consts.leaf⟩

private def scatteredAtInputs {d : DType} : Args (Leaf d #[6]) (Leaf .i32 #[6]) HostData :=
  { params := ⟨Vector.ofFn fun i => Datatype.ofFloat ((i.val + 1) * 10).toFloat⟩
    consts := ⟨⟨#[3, 0, 3, 4, -1, 1], rfl⟩⟩ }

-- Each dtype, of which a kernel sums 16-bit floats as `f32`.
#guard [DType.i32, .u32, .f32, .f16].all fun d =>
  (evalCpu (scatteredAt (d := d) #[2, 2]) scatteredAtInputs).map
    (·.leaf.map Datatype.toFloat) == some #[20, 60, 0, 40]

/-- The cotangent of a gather is scattered to the elements it read. -/
private def gatherLoss
    (x : Leaf .i32 #[4] Tensor)
    (c : Pair .i32 #[5] #[5] Tensor)
  : Scalar .i32 :=
  (x.leaf.gather c.first * c.second).sum

private def gatherLossInputs : Args (Leaf .i32 #[4]) (Pair .i32 #[5] #[5]) HostData :=
  { params := ⟨⟨#[1, 2, 3, 4], rfl⟩⟩
    consts := ⟨⟨#[3, 0, 3, 7, 1], rfl⟩, ⟨#[1, 10, 100, 1000, 10000], rfl⟩⟩ }

#guard (evalCpu (solve gatherLoss) gatherLossInputs).map (fun s => (s.loss, s.grads.leaf)) ==
  some (#[20414], #[10, 10000, 0, 101])

/-- The cotangent of a scatter is gathered from the elements it added to. -/
private def scatterAtLoss
    (x : Leaf .i32 #[5] Tensor)
    (c : Pair .i32 #[5] #[4] Tensor)
  : Scalar .i32 :=
  (x.leaf.scatterAddAt #[4] c.first * c.second).sum

private def scatterAtLossInputs : Args (Leaf .i32 #[5]) (Pair .i32 #[5] #[4]) HostData :=
  { params := ⟨⟨#[1, 2, 3, 4, 5], rfl⟩⟩
    consts := ⟨⟨#[3, 0, 3, 7, 1], rfl⟩, ⟨#[1, 10, 100, 1000], rfl⟩⟩ }

#guard (evalCpu (solve scatterAtLoss) scatterAtLossInputs).map (fun s => (s.loss, s.grads.leaf)) ==
  some (#[4052], #[1000, 1, 1000, 0, 10])

--
-- Scans, sorts and compaction
--

private def shifted (x : Leaf .i32 #[6] Tensor) : Pair .i32 #[6] #[6] Tensor :=
  ⟨x.leaf.shift 0 2 9, x.leaf.shift 0 7 9⟩

#guard (evalCpu shifted six).map (fun out => (out.first, out.second)) ==
  some (#[9, 9, 10, 20, 30, 40], #[9, 9, 9, 9, 9, 9])

private structure Scans (F : DType → Shape → Type) where
  sums : F .i32 #[2, 3]
  downward : F .i32 #[2, 3]
  products : F .i32 #[2, 3]
  maxima : F .i32 #[2, 3]
  minima : F .i32 #[2, 3]
  sumsBefore : F .i32 #[2, 3]
deriving PyTree

private def scans (x : Leaf .i32 #[2, 3] Tensor) : Scans Tensor where
  sums := x.leaf.scan .add 1
  downward := x.leaf.scan .add 0
  products := x.leaf.scan .mul 1
  maxima := x.leaf.scan .max 1
  minima := x.leaf.scan .min 1
  sumsBefore := x.leaf.scanBefore .add 1 100

private def scansInputs : Leaf .i32 #[2, 3] HostData :=
  ⟨⟨#[3, 1, 2, -4, 5, 0], rfl⟩⟩

private def scansOutputs : Option (Scans fun d _ => Array d.Host) :=
  evalCpu scans scansInputs

#guard scansOutputs.map (·.sums) == some #[3, 4, 6, -4, 1, 1]
#guard scansOutputs.map (·.downward) == some #[3, 1, 2, -1, 6, 2]
#guard scansOutputs.map (·.products) == some #[3, 3, 6, -4, -20, 0]
#guard scansOutputs.map (·.maxima) == some #[3, 3, 3, -4, 5, 5]
#guard scansOutputs.map (·.minima) == some #[3, 1, 1, -4, -4, -4]
#guard scansOutputs.map (·.sumsBefore) == some #[100, 103, 104, 100, 96, 101]

private def prefixSums {n : Nat} (x : Leaf .i32 #[n] Tensor) : Leaf .i32 #[n] Tensor :=
  ⟨x.leaf.scan .add 0⟩

/-- A scan of `n` elements is their running fold, whether `n` and its halves are odd or even. -/
private def scansAsAFold (n : Nat) : Bool :=
  let values := detInt32 #[n] n
  (evalCpu prefixSums ⟨values⟩).map (·.leaf) ==
    some (values.toArray.foldl (fun sums x => sums.push (sums.back?.getD 0 + x)) #[])

#guard (List.range 14).all scansAsAFold

private def sortKeys (x : Leaf .f32 #[7] Tensor) : Leaf .u32 #[7] Tensor :=
  ⟨x.leaf.sortKey⟩

private def sortKeysInputs : Leaf .f32 #[7] HostData :=
  ⟨⟨#[(-1.0 : Float32) / 0.0, -2.5, -0.0, 0.0, 1e-30, 1, (1.0 : Float32) / 0.0], rfl⟩⟩

-- Keys rise as the floats do, from -∞ to ∞, and that of -0 is below that of 0.
#guard (evalCpu sortKeys sortKeysInputs).any fun keys =>
  (keys.leaf.zip (keys.leaf.extract 1)).all fun (low, high) => low < high

/-- `take` reads whole entries along the first axis, and 0 where an index names none. -/
private def taken (x : Pair .i32 #[3, 2] #[6] Tensor) : Pair .i32 #[2, 2, 2] #[3] Tensor :=
  ⟨x.first.take (literal (d := .i32) (shape := #[2, 2]) ⟨#[2, 0, 5, -1], rfl⟩),
   x.second.take (literal (d := .i32) (shape := #[3]) ⟨#[5, 0, 6], rfl⟩)⟩

private def takenInputs : Pair .i32 #[3, 2] #[6] HostData :=
  ⟨⟨#[1, 2, 3, 4, 5, 6], rfl⟩, six.leaf⟩

#guard (evalCpu taken takenInputs).map (fun out => (out.first, out.second)) ==
  some (#[5, 6, 1, 2, 0, 0, 0, 0], #[60, 10, 0])

private def stacked (x : Leaf .i32 #[3] Tensor) : Pair .i32 #[3, 2] #[2, 3] Tensor :=
  ⟨stack #v[x.leaf, x.leaf * 10] 1, stack #v[x.leaf, x.leaf * 10] 0⟩

#guard (evalCpu stacked weights3).map (fun out => (out.first, out.second)) ==
  some (#[1, 10, 2, 20, 3, 30], #[1, 2, 3, 10, 20, 30])

/-- Where the nonzero elements of each row are, as many as are asked for, and then -1. -/
private def nonzeros (mask : Leaf .i32 #[2, 5] Tensor) : Pair .i32 #[2, 2] #[2, 4] Tensor :=
  ⟨mask.leaf.nonzeroIndices 2, mask.leaf.nonzeroIndices 4⟩

private def nonzerosInputs : Leaf .i32 #[2, 5] HostData :=
  ⟨⟨#[0, 1, 1, 0, 7, 0, 0, 0, 1, 0], rfl⟩⟩

#guard (evalCpu nonzeros nonzerosInputs).map (fun out => (out.first, out.second)) ==
  some (#[1, 2, 3, -1], #[1, 2, 4, -1, 3, -1, -1, -1])

/-- A running product's cotangent reaches each element before it, and a maximum's the greatest. -/
private def scanLoss
    (op : ReduceOp)
    (x : Leaf .i32 #[6] Tensor)
    (_ : Leaf .i32 #[] Tensor)
  : Scalar .i32 :=
  (x.leaf.scan op 0).sum

private def scanLossInputs (values : HostData .i32 #[6])
  : Args (Leaf .i32 #[6]) (Leaf .i32 #[]) HostData :=
  { params := ⟨values⟩, consts := ⟨⟨#[0], rfl⟩⟩ }

#guard (evalCpu (solve (scanLoss .mul)) (scanLossInputs ⟨#[1, 2, 3, 4, 5, 6], rfl⟩)).map
  (fun s => (s.loss, s.grads.leaf)) == some (#[873], #[873, 436, 290, 216, 168, 120])
#guard (evalCpu (solve (scanLoss .max)) (scanLossInputs ⟨#[3, 1, 5, 2, 4, 0], rfl⟩)).map
  (fun s => (s.loss, s.grads.leaf)) == some (#[26], #[2, 0, 4, 0, 0, 0])

/-- An entry taken twice gets both cotangents, and an index that names none gets none. -/
private def takeLoss
    (x : Leaf .i32 #[6] Tensor)
    (c : Pair .i32 #[4] #[4] Tensor)
  : Scalar .i32 :=
  let taken : Tensor .i32 #[4] := x.leaf.take c.first
  (taken * c.second).sum

private def takeLossInputs : Args (Leaf .i32 #[6]) (Pair .i32 #[4] #[4]) HostData :=
  { params := ⟨⟨#[1, 2, 3, 4, 5, 6], rfl⟩⟩
    consts := ⟨⟨#[5, 0, 5, 9], rfl⟩, ⟨#[1, 10, 100, 1000], rfl⟩⟩ }

#guard (evalCpu (solve takeLoss) takeLossInputs).map (fun s => (s.loss, s.grads.leaf)) ==
  some (#[616], #[10, 0, 0, 0, 0, 101])

private def stackLoss
    (x : Leaf .i32 #[3] Tensor)
    (c : Leaf .i32 #[3, 2] Tensor)
  : Scalar .i32 :=
  let stacked : Tensor .i32 #[3, 2] := stack #v[x.leaf, x.leaf * x.leaf] 1
  (stacked * c.leaf).sum

private def stackLossInputs : Args (Leaf .i32 #[3]) (Leaf .i32 #[3, 2]) HostData :=
  { params := weights3, consts := ⟨⟨#[1, 2, 1, 2, 1, 2], rfl⟩⟩ }

#guard (evalCpu (solve stackLoss) stackLossInputs).map (fun s => (s.loss, s.grads.leaf)) ==
  some (#[34], #[5, 9, 13])

--
-- Images
--

private def convolved (x : Leaf .i32 #[2, 3] Tensor) : Pair .i32 #[2, 3] #[2, 3] Tensor :=
  ⟨x.leaf.convolve 1 #[1, 10, 100], x.leaf.convolve 0 #[1, 10, 100]⟩

-- Each element is itself ten times over, the one before it once and the one after it a hundred
-- times, where there is one.
#guard (evalCpu convolved twoByThree).map (fun out => (out.first, out.second)) ==
  some (#[210, 321, 32, 540, 654, 65], #[410, 520, 630, 41, 52, 63])

private def convolveLoss
    (x : Leaf .i32 #[6] Tensor)
    (c : Leaf .i32 #[6] Tensor)
  : Scalar .i32 :=
  (x.leaf.convolve 0 #[1, 10, 100] * c.leaf).sum

private def convolveLossInputs : Args (Leaf .i32 #[6]) (Leaf .i32 #[6]) HostData :=
  { params := six, consts := ⟨⟨#[1, 0, 0, 0, 0, 1], rfl⟩⟩ }

#guard (evalCpu (solve convolveLoss) convolveLossInputs).map (fun s => (s.loss, s.grads.leaf)) ==
  some (#[2750], #[10, 100, 0, 0, 1, 10])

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
    (a b : HostData .f32 #[height, width, 1])
  : Float :=
  let offsets := (List.range 11).map fun i => (i : Int) - 5
  let bell (offset : Int) := Float.exp (-(Float.ofInt (offset * offset)) / 4.5)
  let total := (offsets.map bell).foldl (· + ·) 0
  let pixel (image : HostData .f32 #[height, width, 1]) (y x : Int) : Float :=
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

private def speckled (seed : Nat) : HostData .f32 #[12, 12, 1] :=
  Vector.ofFn fun i => (((i.val * 7919 + seed) % 101).toFloat / 100).toFloat32

-- What the definition gives: of one pixel, all of whose surroundings are past an edge, and of many.
#guard close 1e-6
  ((evalCpu (similarity (height := 1) (width := 1)) ⟨⟨#[1], rfl⟩, ⟨#[0.5], rfl⟩⟩).map (·.leaf))
  #[similarityOnHost (height := 1) (width := 1) ⟨#[1], rfl⟩ ⟨#[0.5], rfl⟩]
#guard close 1e-5 ((evalCpu similarity ⟨speckled 0, speckled 50⟩).map (·.leaf))
  #[similarityOnHost (speckled 0) (speckled 50)]
-- An image is as similar to itself as any two can be, and the measure does not tell its operands
-- apart.
#guard close 1e-6 ((evalCpu similarity ⟨speckled 0, speckled 0⟩).map (·.leaf)) #[1]
#guard (evalCpu similarity ⟨speckled 0, speckled 50⟩).map (·.leaf) ==
  (evalCpu similarity ⟨speckled 50, speckled 0⟩).map (·.leaf)
#guard (evalCpu similarity ⟨speckled 0, speckled 50⟩).any (·.leaf.all (· < 0.5))

--
-- Kernels
--

/--
A reduction and a diagonal of one product: the reduction's kernel adds the diagonal in its
epilogue, so the product stays a buffer and does not move into the reduction's body.
-/
private def rowSumsPlusDiagonal
    (x : Leaf .i32 #[2, 2] Tensor)
  : Leaf .i32 #[2] Tensor :=
  let squares := x.leaf * x.leaf
  let sums : Tensor Int32 #[2] :=
    (by simp [Shape.eraseAxis_eq] : Shape.eraseAxis #[2, 2] 1 = #[2]) ▸ (squares.reduce .add 1)
  let diagonal : Tensor Int32 #[2] :=
    squares.view ⟨⟨#[{ source := some 0 }, { source := some 0 }], rfl⟩⟩
  ⟨sums + diagonal⟩

private def twoByTwo : Leaf .i32 #[2, 2] HostData :=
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

private def eights (shape : Shape) : Eight shape HostData :=
  let leaf (value : Int32) : HostData .i32 shape := Vector.replicate shape.numel value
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

#guard (evalCpu sumOfEight (eights #[4])).map (·.sum) == some #[36, 36, 36, 36]

/--
A reduction of a product whose operands something else reads too: only the product moves into its
body, which loads the operands from the kernel that sums them on.
-/
private def cutByReduction
    (x : Eight #[2, 2] Tensor)
  : EightAnd #[2, 2] #[2] Tensor :=
  let left := x.a + x.b
  let right := x.c + x.e
  let reduced : Tensor Int32 #[2] :=
    (by simp [Shape.eraseAxis_eq] : Shape.eraseAxis #[2, 2] 1 = #[2]) ▸
      ((left * right).reduce .add 1)
  let sum := (((left + right) + x.f) + x.g) + x.h
  { inputs := x, sum, reduced }

#guard (evalCpu cutByReduction (eights #[2, 2])).map (fun out => (out.sum, out.reduced)) ==
  some (#[28, 28, 28, 28], #[42, 42])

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
  let column {n : Nat} (t : Tensor .i32 #[2, n + 1]) : Tensor .i32 #[2] :=
    t.view ⟨⟨#[{ source := some 0 }, { source := none }], rfl⟩⟩
  let across {n : Nat} (t : Tensor .i32 #[2]) : Tensor .i32 #[2, n] :=
    t.view ⟨⟨#[{ source := some 0 }], rfl⟩⟩
  let small := x.small * x.small
  let wide := x.wide * x.wide
  let wider := x.wider * x.wider
  { small := small + column wide + column wider
    wide := wide + across small
    wider := wider + across small }

private def hubInputs : Hub HostData :=
  ⟨⟨#[1, 2], rfl⟩, ⟨#[1, 2, 3, 4, 5, 6], rfl⟩, ⟨#[1, 2, 3, 4, 5, 6, 7, 8], rfl⟩⟩

#guard (evalCpu hub hubInputs).map (fun out => (out.small, out.wide, out.wider)) ==
  some (#[3, 45], #[2, 5, 10, 20, 29, 40], #[2, 5, 10, 17, 29, 40, 53, 68])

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
    (state : State HostData)
  : StepInputs (Quadratic d) (Quadratic d) State HostData :=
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

private structure AdamStep (F : DType → Shape → Type) where
  params : Leaf .f32 #[3] F
  state : AdamState (Leaf .f32 #[3]) F
deriving PyTree

private def adamOptimizer : Optimizer (Leaf .f32 #[3]) (AdamState (Leaf .f32 #[3])) :=
  adam ⟨0.1⟩

private def adamStep (inputs : AdamStep Tensor) : AdamStep Tensor :=
  let grads : Leaf .f32 #[3] Tensor := ⟨literal ⟨#[5, -0.01, 0], rfl⟩⟩
  let (params, state) := adamOptimizer.update inputs.params grads inputs.state
  { params, state }

private def adamInputs : AdamStep HostData :=
  { params := ⟨⟨#[1, 1, 1], rfl⟩⟩, state := adamOptimizer.init }

private def adamOutputs : Option (AdamStep fun d _ => Array d.Host) :=
  evalCpu adamStep adamInputs

-- From a state of zeros, a step moves each parameter by its rate against the sign of its gradient,
-- however large the gradient is.
#guard close 1e-5 (adamOutputs.map (·.params.leaf)) #[0.9, 1.1, 1]
#guard close 1e-7 (adamOutputs.map (·.state.mean.leaf)) #[0.5, -0.001, 0]
#guard close 1e-7 (adamOutputs.map (·.state.meanSquare.leaf)) #[0.025, 1e-7, 0]
#guard close 1e-7 (adamOutputs.map (·.state.meanBias)) #[0.9]
#guard close 1e-7 (adamOutputs.map (·.state.squareBias)) #[0.999]

--
-- Loops
--

/-- A count of type `i32` beside a value of type `d`. -/
private structure Countdown (d : DType) (shape : Shape) (F : DType → Shape → Type) where
  left : F .i32 #[]
  value : F d shape
deriving PyTree

/-- `left` times `value`: zeros, with `value` added once for each unit of `left`. -/
private def addTimes
    {d : DType}
    {shape : Shape}
    (inputs : Countdown d shape Tensor)
  : Countdown d shape Tensor :=
  let zeros := fill (d := d) shape Datatype.zero
  while_ (S := Countdown d shape) { left := inputs.left, value := zeros }
    (fun state => state.left)
    (fun state =>
      { left := state.left - 1, value := state.value + inputs.value })

private def addTimesInputs
    {d : DType}
    [OfNat d.Host 1]
    [OfNat d.Host 2]
    [OfNat d.Host 3]
    (left : Int32)
  : Countdown d #[3] HostData :=
  ⟨⟨#[left], rfl⟩, ⟨#[1, 2, 3], rfl⟩⟩

#guard (evalCpu (addTimes (d := Int32)) (addTimesInputs 4)).map (·.value) == some #[4, 8, 12]
#guard (evalCpu (addTimes (d := Int32)) (addTimesInputs 0)).map (·.value) == some #[0, 0, 0]
#guard (evalCpu (addTimes (d := Float16)) (addTimesInputs 2)).map (·.value) == some #[2, 4, 6]

/--
`left` rounds, each of which scatters `value` and what the round before it left, the first and the
last of them to one place: a kernel clears what it scatters into every time round.
-/
private def scatterTimes {d : DType} (inputs : Countdown d #[3] Tensor) : Countdown d #[3] Tensor :=
  while_ inputs (·.left) fun state =>
    { left := state.left - 1
      value := (state.value + inputs.value).scatterAddAt #[3] (coordinate #[3] 0 % 2) }

#guard (evalCpu (scatterTimes (d := .i32)) (addTimesInputs 2)).map (·.value) == some #[12, 6, 0]
#guard (evalCpu (scatterTimes (d := .f32)) (addTimesInputs 0)).map (·.value) == some #[1, 2, 3]

/--
What a loop's body computes without its state is bound once, before the loop: here the doubled
value and the literal, which leaves the two bindings that read the state.
-/
private def invariantInBody
    (inputs : Countdown .i32 #[3] Tensor)
  : Countdown .i32 #[3] Tensor :=
  while_ inputs (·.left) fun state =>
    { left := state.left - 1
      value := state.value + (inputs.value + inputs.value) }

#guard (stageFn invariantInBody).toOption.map (·.letsInLoops) == some 2
#guard (evalCpu invariantInBody (addTimesInputs 2)).map (·.value) == some #[5, 10, 15]

/--
How many times `value` halves before it is 1 or less: the condition compares floats into an
integer mask.
-/
private def halvings
    {d : DType}
    (inputs : Leaf d #[] Tensor)
  : Leaf .i32 #[] Tensor :=
  let start : Countdown d #[] Tensor :=
    { left := 0, value := inputs.leaf }
  let last := while_ start
    (fun state => Rep.lt 1 state.value)
    (fun state =>
      { left := state.left + 1, value := state.value / 2 })
  ⟨last.left⟩

#guard (evalCpu (halvings (d := .f32)) ⟨⟨#[10], rfl⟩⟩).map (·.leaf) == some #[4]
#guard (evalCpu (halvings (d := .f16)) ⟨⟨#[10], rfl⟩⟩).map (·.leaf) == some #[4]
#guard (evalCpu (halvings (d := .f32)) ⟨⟨#[0.5], rfl⟩⟩).map (·.leaf) == some #[0]

private structure Tally (d : DType) (F : DType → Shape → Type) where
  left : F d #[]
  total : F d #[]
deriving PyTree

/-- `first * second`, counted by a loop over `second` inside a loop over `first`. -/
private def countCells
    (inputs : Pair .i32 #[] #[] Tensor)
  : Leaf .i32 #[] Tensor :=
  let rows := while_ (S := Tally .i32) { left := inputs.first, total := 0 }
    (fun row => row.left)
    (fun row =>
      let cells := while_ (S := Tally .i32) { left := inputs.second, total := row.total }
        (fun cell => cell.left)
        (fun cell => { left := cell.left - 1, total := cell.total + 1 })
      { left := row.left - 1, total := cells.total })
  ⟨rows.total⟩

private def cells (first second : Int32) : Pair .i32 #[] #[] HostData :=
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
    (inputs : Leaf .i32 #[] Tensor)
  : Leaf .i32 #[] Tensor :=
  let start : Fibonacci .i32 Tensor :=
    { current := 0, next := 1, left := inputs.leaf }
  let last := while_ start
    (fun fib => fib.left)
    (fun fib =>
      { current := fib.next, next := fib.current + fib.next, left := fib.left - 1 })
  ⟨last.current⟩

#guard (evalCpu fibonacci ⟨⟨#[10], rfl⟩⟩).map (·.leaf) == some #[55]
#guard (evalCpu fibonacci ⟨⟨#[0], rfl⟩⟩).map (·.leaf) == some #[0]

/-- `value` transposed once for each unit of `left`: the next state is a view of this one. -/
private def transposeTimes
    (inputs : Countdown .i32 #[2, 2] Tensor)
  : Leaf .i32 #[2, 2] Tensor :=
  let last := while_ inputs
    (fun state => state.left)
    (fun state =>
      let flipped : Tensor Int32 #[2, 2] :=
        (by decide : Shape.swapAxes #[2, 2] 0 1 = #[2, 2]) ▸ (state.value.swapAxes 0 1)
      { left := state.left - 1, value := flipped })
  ⟨last.value⟩

private def transposeInputs (left : Int32) : Countdown .i32 #[2, 2] HostData :=
  ⟨⟨#[left], rfl⟩, ⟨#[1, 2, 3, 4], rfl⟩⟩

#guard (evalCpu transposeTimes (transposeInputs 3)).map (·.leaf) == some #[1, 3, 2, 4]
#guard (evalCpu transposeTimes (transposeInputs 2)).map (·.leaf) == some #[1, 2, 3, 4]

/--
Values from before a loop outlive it or every iteration of it, whatever buffers its own values
reuse: `limit` is read by the condition, `doubled` by the body, and `tripled` only afterwards.
-/
private def loopInvariants
    (inputs : Countdown .i32 #[3] Tensor)
  : Leaf .i32 #[3] Tensor :=
  let doubled := inputs.value + inputs.value
  let tripled := doubled + inputs.value
  let limit := inputs.left + inputs.left
  let start : Countdown .i32 #[3] Tensor :=
    { left := 0, value := inputs.value }
  let last := while_ start
    (fun state => state.left.lt limit)
    (fun state =>
      let sum := state.value + doubled
      let twice := sum + sum
      { left := state.left + 1, value := twice - sum })
  ⟨last.value + tripled⟩

#guard (evalCpu loopInvariants (addTimesInputs 2)).map (·.leaf) == some #[12, 24, 36]

/-- An inner loop reads a value from before the outer loop, and one from the outer iteration. -/
private def nestedInvariants
    (inputs : Countdown .i32 #[3] Tensor)
  : Leaf .i32 #[3] Tensor :=
  let doubled := inputs.value + inputs.value
  let rows := while_ inputs
    (fun row => row.left)
    (fun row =>
      let shifted := row.value + doubled
      let cells := while_ (S := Countdown .i32 #[3]) { left := inputs.left, value := row.value }
        (fun cell => cell.left)
        (fun cell =>
          let sum := cell.value + shifted
          { left := cell.left - 1, value := sum + doubled })
      { left := row.left - 1, value := cells.value - shifted })
  ⟨rows.value⟩

#guard (evalCpu nestedInvariants (addTimesInputs 2)).map (·.leaf) == some #[22, 44, 66]

private structure Twins (d : DType) (F : DType → Shape → Type) where
  left : F d #[]
  first : F d #[3]
  second : F d #[3]
deriving PyTree

/-- One value starts two variables of a loop's state, and one value is the next of both. -/
private def sharedState
    (inputs : Countdown .i32 #[3] Tensor)
  : Pair .i32 #[3] #[3] Tensor :=
  let start := inputs.value + inputs.value
  let last := while_ (S := Twins .i32) { left := inputs.left, first := start, second := start }
    (fun twins => twins.left)
    (fun twins =>
      let sum := twins.first + twins.second
      { left := twins.left - 1, first := sum, second := sum })
  ⟨last.first, last.second⟩

#guard (evalCpu sharedState (addTimesInputs 3)).map (fun out => (out.first, out.second)) ==
  some (#[16, 32, 48], #[16, 32, 48])

private def twins (left : Int32) : Twins .i32 HostData :=
  ⟨⟨#[left], rfl⟩, ⟨#[1, 2, 3], rfl⟩, ⟨#[10, 20, 30], rfl⟩⟩

/-- Two loops in a row: the second starts from the first's state, and `sum` outlives both. -/
private def loopsInARow
    (inputs : Twins .i32 Tensor)
  : Pair .i32 #[3] #[3] Tensor :=
  let sum := inputs.first + inputs.second
  let once := while_ (S := Twins .i32) { inputs with first := sum }
    (fun state => state.left)
    (fun state =>
      { state with left := state.left - 1, first := state.first + state.second })
  let twice := while_ (S := Twins .i32)
      { left := inputs.left, first := once.first, second := once.first }
    (fun state => state.left)
    (fun state =>
      let sum := state.first + state.second
      { left := state.left - 1, first := sum, second := state.first })
  ⟨twice.first + sum, twice.second⟩

#guard (evalCpu loopsInARow (twins 1)).map (fun out => (out.first, out.second)) ==
  some (#[53, 106, 159], #[21, 42, 63])

/-- The next state comes from outside the loop: a value from before it, and a literal. -/
private def resetState
    (inputs : Twins .i32 Tensor)
  : Twins .i32 Tensor :=
  let doubled := inputs.first + inputs.first
  let sevens := fill (d := Int32) #[3] 7
  while_ inputs
    (fun state => state.left)
    (fun state => { left := state.left - 1, first := doubled, second := sevens })

#guard (evalCpu resetState (twins 2)).map (fun out => (out.first, out.second)) ==
  some (#[2, 4, 6], #[7, 7, 7])

private structure Counted (d : DType) (F : DType → Shape → Type) where
  seen : F d #[]
  count : F d #[]
  value : F d #[3]
deriving PyTree

/-- The condition is a comparison of what the body counted, and not a variable of the state. -/
private def countUntil
    (inputs : Countdown .i32 #[3] Tensor)
  : Leaf .i32 #[3] Tensor :=
  let last := while_ (S := Counted .i32) { seen := 0, count := 0, value := inputs.value }
    (fun state => (state.seen + 1).lt inputs.left)
    (fun state =>
      let count := state.count + 1
      { seen := count, count, value := state.value + inputs.value })
  ⟨last.value⟩

#guard (evalCpu countUntil (addTimesInputs 3)).map (·.leaf) == some #[3, 6, 9]
#guard (evalCpu countUntil (addTimesInputs 0)).map (·.leaf) == some #[1, 2, 3]

private structure Rows (d : DType) (F : DType → Shape → Type) where
  left : F d #[]
  matrix : F d #[3, 3]
  sums : F d #[3]
deriving PyTree

/-- A reduction's kernel updates a variable of the state, and the next matrix views this one. -/
private def sumRows
    (inputs : Rows .i32 Tensor)
  : Pair .i32 #[3] #[3, 3] Tensor :=
  let last := while_ inputs
    (fun state => state.left)
    (fun state =>
      let rowSums : Tensor Int32 #[3] :=
        (by simp [Shape.eraseAxis_eq] : Shape.eraseAxis #[3, 3] 1 = #[3]) ▸
          (state.matrix.reduce .add 1)
      let flipped : Tensor Int32 #[3, 3] :=
        (by decide : Shape.swapAxes #[3, 3] 0 1 = #[3, 3]) ▸ (state.matrix.swapAxes 0 1)
      let spread : Tensor Int32 #[3, 3] := state.sums.broadcast #[3]
      { left := state.left - 1, matrix := flipped + spread,
             sums := rowSums + state.sums })
  ⟨last.sums, last.matrix⟩

private def rows (left : Int32) : Rows .i32 HostData :=
  ⟨⟨#[left], rfl⟩, ⟨#[1, 2, 3, 4, 5, 6, 7, 8, 9], rfl⟩, ⟨#[1, 0, -1], rfl⟩⟩

#guard (evalCpu sumRows (rows 1)).map (fun out => (out.first, out.second)) ==
  some (#[7, 15, 23], #[2, 4, 6, 3, 5, 7, 4, 6, 8])

/-- A loop nothing reads is no part of the term, even one that would never stop. -/
private def unusedEndlessLoop
    (inputs : Pair .i32 #[2, 2] #[2] Tensor)
  : Leaf .i32 #[2, 2] Tensor :=
  let _ := while_ (S := Leaf .i32 #[]) ⟨1⟩ (·.leaf) id
  ⟨reluBias inputs⟩

#guard (evalCpu unusedEndlessLoop reluBiasInputs).map (·.leaf) == some #[0, 0, 1, 2]

/-- How many times `first` doubles before it reaches `second`: the loop leaves with the count. -/
private def doublingsBelow
    (inputs : Pair .i32 #[] #[] Tensor)
  : Leaf .i32 #[] Tensor :=
  let start : Countdown .i32 #[] Tensor :=
    { left := 0, value := inputs.first }
  loop start fun state =>
    if_ (state.value.lt inputs.second) {
      then_ := .again { left := state.left + 1, value := state.value + state.value }
      else_ := .done ⟨state.left⟩
    }

#guard (evalCpu doublingsBelow (cells 1 10)).map (·.leaf) == some #[4]
#guard (evalCpu doublingsBelow (cells 10 10)).map (·.leaf) == some #[0]

/-- `first * second` as in `countCells`, but the inner loop is done with the outer one's state. -/
private def countCellsByExits
    (inputs : Pair .i32 #[] #[] Tensor)
  : Leaf .i32 #[] Tensor :=
  let start : Tally .i32 Tensor := { left := inputs.first, total := 0 }
  loop start fun row =>
    .branch row.left
      (.again (loop (S := Tally .i32) { left := inputs.second, total := row.total } fun cell =>
        .branch cell.left
          (.again { left := cell.left - 1, total := cell.total + 1 })
          (.done ({ left := row.left - 1, total := cell.total } : Tally .i32 Tensor))))
      (.done ⟨row.total⟩)

#guard (evalCpu countCellsByExits (cells 3 4)).map (·.leaf) == some #[12]
#guard (evalCpu countCellsByExits (cells 0 4)).map (·.leaf) == some #[0]
#guard (evalCpu countCellsByExits (cells 3 0)).map (·.leaf) == some #[0]

/--
`value` added once for each unit of `left` from 3 up. Below 3 the body goes back without adding,
from a branch inside a branch.
-/
private def addTimesFromThree
    (inputs : Countdown .i32 #[3] Tensor)
  : Countdown .i32 #[3] Tensor :=
  let zeros := fill (d := Int32) #[3] 0
  loop (S := Countdown .i32 #[3]) { left := inputs.left, value := zeros } fun state =>
    let left := state.left - 1
    if_ state.left {
      then_ := if_ (state.left.lt 3) {
        then_ := .again { state with left }
        else_ := .again { left, value := state.value + inputs.value }
      }
      else_ := .done state
    }

#guard (evalCpu addTimesFromThree (addTimesInputs 5)).map (·.value) == some #[3, 6, 9]
#guard (evalCpu addTimesFromThree (addTimesInputs 2)).map (·.value) == some #[0, 0, 0]

--
-- Branches
--

/-- The square of `value` where `left` is nonzero, and its double where it is zero. -/
private def squareOrDouble
    {d : DType}
    (inputs : Countdown d #[3] Tensor)
  : Leaf d #[3] Tensor :=
  branch inputs.left inputs
    (fun inputs => ⟨inputs.value * inputs.value⟩)
    (fun inputs => ⟨inputs.value + inputs.value⟩)

#guard (evalCpu (squareOrDouble (d := .i32)) (addTimesInputs 1)).map (·.leaf) == some #[1, 4, 9]
#guard (evalCpu (squareOrDouble (d := .f16)) (addTimesInputs 0)).map (·.leaf) == some #[2, 4, 6]

/--
A sum that passes through a loop that never recurs, and is then read by a reduction and by a
product: the reduction leaves the sum's kernel to write it for the product.
-/
private def passedThrough
    (inputs : Pair .i32 #[2] #[2] Tensor)
  : Pair .i32 (Shape.eraseAxis #[2] 0) #[2] Tensor :=
  let sum := inputs.first + inputs.second
  let passed := loop (S := Leaf .i32 #[2]) (O := Leaf .i32 #[2]) ⟨sum⟩ fun state => .done state
  let total := passed.leaf.reduce .add 0
  ⟨total, passed.leaf * passed.leaf⟩

private def passedThroughInputs : Pair .i32 #[2] #[2] HostData :=
  ⟨⟨#[1, 2], rfl⟩, ⟨#[3, 4], rfl⟩⟩

#guard (evalCpu passedThrough passedThroughInputs).map (fun out => (out.first, out.second)) ==
  some (#[10], #[16, 36])

-- Each arm binds what it computes from the branch's arguments, inside the branch.
#guard (stageFn (O := Leaf .i32 #[3]) (squareOrDouble (d := .i32))).toOption.map
  (·.letsInLoops) == some 2

-- A branch is total: it runs one arm once.
#guard match stageFn (O := Leaf .i32 #[3]) (squareOrDouble (d := .i32)) with
  | .ok term => decide term.Total
  | .error _ => false

/--
The steps `leaf` takes down to zero where it is above zero, and zero elsewhere. The loop starts
from the branch's argument, so it is inside the arm: a `leaf` below zero, from which the loop
would not stop soon, never starts it.
-/
private def stepsToZero
    (inputs : Leaf .i32 #[] Tensor)
  : Leaf .i32 #[] Tensor :=
  branch (Rep.lt 0 inputs.leaf) inputs
    (fun inputs =>
      let counted := while_ (S := Tally .i32) { left := inputs.leaf, total := 0 }
        (fun state => state.left)
        (fun state => { left := state.left - 1, total := state.total + 1 })
      ⟨counted.total⟩)
    (fun _ => ⟨0⟩)

#guard (evalCpu stepsToZero ⟨⟨#[3], rfl⟩⟩).map (·.leaf) == some #[3]
#guard (evalCpu stepsToZero ⟨⟨#[-5], rfl⟩⟩).map (·.leaf) == some #[0]

/--
`c` times the sum of squares of `w` where `flag` is nonzero, and `c * (c + c)` where it is zero:
only the first arm reads `w`, so its gradient is zero after the second.
-/
private def branchLoss
    (params : Leaf .i32 #[3] Tensor)
    (consts : Pair .i32 #[] #[] Tensor)
  : Scalar Int32 :=
  let args : Args (Leaf .i32 #[3]) (Pair .i32 #[] #[]) Tensor := { params, consts }
  let out : Leaf .i32 #[] Tensor := branch consts.first args
    (fun args => ⟨(args.params.leaf * args.params.leaf).sum⟩)
    (fun args => ⟨args.consts.second + args.consts.second⟩)
  out.leaf * consts.second

private def branchLossArgs (flag : Int32) : Args (Leaf .i32 #[3]) (Pair .i32 #[] #[]) HostData :=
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
    (x times : Leaf .i32 #[] Tensor)
  : Scalar Int32 :=
  let last := while_ (S := Countdown .i32 #[]) { left := times.leaf, value := x.leaf }
    (fun state => state.left)
    (fun state =>
      { left := state.left - 1, value := state.value + state.value })
  last.value

/-- A function that loops stages, and its term is not total. -/
private def doubleTimesTerm
  : Except String (Term ⟨[.tensor .i32 #[], .tensor .i32 #[]], []⟩ [.tensor .i32 #[]]) :=
  stageTerm fun
    | .cons x (.cons times .nil) => (.cons (doubleTimes ⟨x⟩ ⟨times⟩) .nil)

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

/-- A loss is traced on its own, so one that reads a value it was not given fails, and says so. -/
private def capturedLossError : Option String :=
  let capturing (args : Args (Leaf .i32 #[]) (Leaf .i32 #[]) Tensor) :=
    solve (fun x _ => x.leaf * args.consts.leaf) args
  match Program.stage capturing with
  | .ok _ => none
  | .error message => some message

#guard capturedLossError.any (mentions · "outside")

/-- A loop the loss does not depend on is no part of its term, which is then total. -/
private def unusedLoopLoss
    (x times : Leaf .i32 #[] Tensor)
  : Scalar Int32 :=
  let _ := doubleTimes x times
  x.leaf * x.leaf

#guard (evalCpu (solve unusedLoopLoss) { params := ⟨⟨#[3], rfl⟩⟩, consts := ⟨⟨#[2], rfl⟩⟩ }).map
  (fun out => (out.loss, out.grads.leaf)) == some (#[9], #[6])

/-- `value` squared once for each unit of `left`, `bound` times at most. -/
private def squareAtMost
    (bound : Nat)
    (inputs : Countdown .i32 #[] Tensor)
  : Countdown .i32 #[] Tensor :=
  whileAtMost bound inputs
    (fun state => state.left)
    (fun state => { left := state.left - 1, value := state.value * state.value })

private def squareAtMostInputs (left : Int32) : Countdown .i32 #[] HostData :=
  ⟨⟨#[left], rfl⟩, ⟨#[3], rfl⟩⟩

-- The loop stops at its condition or at its bound, whichever it comes to first.
#guard (evalCpu (squareAtMost 3) (squareAtMostInputs 0)).map (·.value) == some #[3]
#guard (evalCpu (squareAtMost 3) (squareAtMostInputs 2)).map (·.value) == some #[81]
#guard (evalCpu (squareAtMost 3) (squareAtMostInputs 5)).map (fun out => (out.left, out.value)) ==
  some (#[2], #[6561])
#guard (evalCpu (squareAtMost 0) (squareAtMostInputs 5)).map (·.value) == some #[3]

/-- The bindings and the totality of `squareAtMost bound`. -/
private def squareAtMostTerm (bound : Nat) : Option (Nat × Bool) :=
  (stageFn (squareAtMost bound)).toOption.map fun term => (term.lets, decide term.Total)

-- Each iteration adds two bindings to the two that make the literal 1, and none of them recurs.
#guard squareAtMostTerm 1 == some (4, true)
#guard squareAtMostTerm 8 == some (18, true)

private def squareLoss
    (x times : Leaf .i32 #[] Tensor)
  : Scalar Int32 :=
  (squareAtMost 3 { left := times.leaf, value := x.leaf }).value

private def squareLossArgs (times : Int32) : Args (Leaf .i32 #[]) (Leaf .i32 #[]) HostData :=
  { params := ⟨⟨#[3], rfl⟩⟩, consts := ⟨⟨#[times], rfl⟩⟩ }

/-- `3 ^ n` and its derivative `n * 3 ^ (n - 1)`, where `n` is 2 to the iterations that ran. -/
private def squareLossSolution (times : Int32) : Option (Array Int32 × Array Int32) :=
  (evalCpu (solve squareLoss) (squareLossArgs times)).map fun out => (out.loss, out.grads.leaf)

#guard squareLossSolution 0 == some (#[3], #[1])
#guard squareLossSolution 2 == some (#[81], #[108])
#guard squareLossSolution 5 == some (#[6561], #[17496])

--
-- Training loops
--

private def momentumTrain
    {d : DType}
    (rate : Scalar .f32)
    (decay : Float)
    (inputs : TrainInputs (Quadratic d) (Quadratic d) (MomentumState (Quadratic d)) Tensor)
  : (StepOutputs d (Quadratic d) (MomentumState (Quadratic d)) Tensor) :=
  (momentum rate decay).train quadraticLoss inputs

private def momentumTrainInputs
    {d : DType}
    [OfScientific d.Host]
    [Neg d.Host]
    (steps : Int32)
  : TrainInputs (Quadratic d) (Quadratic d) (MomentumState (Quadratic d)) HostData :=
  let start := quadraticInputs { velocity := ⟨⟨#[2.0, 0.0], rfl⟩⟩ }
  { params := start.params, state := start.state, batch := start.batch, steps := ⟨#[steps], rfl⟩ }

private abbrev Trained := Array Float32 × Array Float32 × Array Float32

private def trained
    (out : StepOutputs .f32 (Quadratic .f32) (MomentumState (Quadratic .f32)) HostData)
  : Trained :=
  (out.loss.toArray, out.params.weight.toArray, out.state.velocity.weight.toArray)

/-- `steps` momentum steps, each a run of the one-step program on the outputs of the last. -/
private def trainedByRuns (steps : Nat) : Option Trained :=
  let result : Except String Trained := do
    let program ← Program.stage (momentumStep (d := .f32) 0.25 0.5)
    let start := momentumTrainInputs (d := .f32) 0
    let first : StepOutputs .f32 (Quadratic .f32) (MomentumState (Quadratic .f32)) HostData :=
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
    (inputs : TrainInputs (Mlp .i32) (Leaf .i32 #[2, 1]) NoState Tensor)
  : StepOutputs .i32 (Mlp .i32) NoState Tensor :=
  (sgd 1).train mlpLoss inputs

private def mlpTrainInputs (steps : Int32) :
    TrainInputs (Mlp .i32) (Leaf .i32 #[2, 1]) NoState HostData :=
  { params := mlpInputs.params, state := {}, batch := mlpInputs.consts, steps := ⟨#[steps], rfl⟩ }

--
-- WebGPU differential tests against `Interp`
--

/-- The bytes of each leaf of `tree`, which tell apart `-0` and each NaN. -/
private def leafBytes
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (tree : P HostData)
  : List (Array UInt8) :=
  PyTree.toList (fun d _ values => (encodeData d values.toArray).data) tree

private def leafValues
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (tree : P HostData)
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

/--
Whether a device computes what the interpreter does, from inputs on the host and from the same on
the device, which the first run on them must leave as they are for the second.
-/
private def checkGpuMatchesCpu
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (device : Device)
    (label : String)
    (f : I Tensor → O Tensor)
    (batches : List (I HostData))
  : IO Unit := do
  let program ← IO.ofExcept (Program.stage f)
  checkWellFormed label program
  let exec ← compile device program
  for (inputs, idx) in batches.zipIdx do
    let cpuOut ← IO.ofExcept (Interp.run program inputs)
    let put ← (Backend.webgpu device).put inputs
    for given in [↑inputs, put, put] do
      let gpuOut ← PyTree.read (← exec.run given)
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
    fun (args : Args (Mlp .i32) (Leaf .i32 #[2, 1]) Tensor) =>
      let bEnc : Tensor Int32 #[2, 2] := args.params.bEnc.broadcast #[2]
      ⟨(matmul args.params.x args.params.wEnc + bEnc).relu⟩)
  unless (kernelSteps prog).size == 1 do
    throw (.userError s!"expected matmul+bias+relu in 1 kernel, got {(kernelSteps prog).size}")
  let mlpProg ← IO.ofExcept (Program.stage (solve mlpLoss))
  IO.println s!"Fusion: matmul+bias+relu in 1 kernel, mlpGrad in {(kernelSteps mlpProg).size}"
  -- Two values over one space come from one kernel that writes both.
  let pair ← IO.ofExcept (Program.stage (O := Pair .i32 #[2, 2] #[2, 2])
    fun (args : Pair .i32 #[2, 2] #[2, 2] Tensor) =>
      let sum := args.first + args.second
      ⟨sum, sum * sum⟩)
  let kernels := kernelSteps pair
  unless kernels.size == 1 && (kernels.flatMap (·.made)).size == 2 do
    throw (.userError s!"expected one kernel to write a sum and its square")
  -- Two values over one space that read the same buffers come from one kernel too, though
  -- neither reads the other.
  let siblings ← IO.ofExcept (Program.stage (O := Pair .i32 #[2, 2] #[2, 2])
    fun (args : Pair .i32 #[2, 2] #[2, 2] Tensor) =>
      ⟨args.first + args.second, args.first - args.second⟩)
  unless (kernelSteps siblings).size == 1 do
    throw (.userError s!"expected a sum and a difference in 1 kernel")
  -- A matmul reads its operand through a view that broadcasts it, so the operand's kernel does not
  -- go into the matmul's, which would compute each element of it once for each output column.
  let layers ← IO.ofExcept (Program.stage (O := Leaf .i32 #[2, 2])
    fun (args : Args (Mlp .i32) (Leaf .i32 #[2, 1]) Tensor) =>
      ⟨matmul (args.params.x + args.params.wEnc).relu args.params.wProj⟩)
  unless (kernelSteps layers).size == 2 do
    throw (.userError
      s!"expected an activation and a matmul in 2 kernels, got {(kernelSteps layers).size}")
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

/-- Literals picked by a mask, whose buffer is the only one the kernel loads. -/
private def pickFloats (mask : Leaf .i32 #[4] Tensor) : Leaf .f32 #[4] Tensor :=
  ⟨Rep.select mask.leaf 1.5 (-2.5)⟩

private def pickUnsigned (mask : Leaf .i32 #[4] Tensor) : Leaf .u32 #[4] Tensor :=
  ⟨Rep.select mask.leaf 3 7⟩

private def maskInputs : Leaf .i32 #[4] HostData :=
  ⟨⟨#[1, 0, 0, -1], rfl⟩⟩

#guard (evalCpu pickFloats maskInputs).map (·.leaf) == some #[1.5, -2.5, -2.5, 1.5]
#guard (evalCpu pickUnsigned maskInputs).map (·.leaf) == some #[3, 7, 7, 3]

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

private def funnelInputs : Funnel HostData where
  x := ⟨#[1, -2], rfl⟩
  toTwo := Vector.replicate _ 1
  toFour := Vector.replicate _ 1
  toEight := Vector.replicate _ 1
  toThree := Vector.replicate _ 1
  toOne := Vector.replicate _ 1

#guard (evalCpu funnel funnelInputs).map (·.leaf) == some #[192, 0]

private structure Flagged (F : DType → Shape → Type) where
  flag : F .i32 #[]
  matrix : F .i32 #[2, 2]
deriving PyTree

/--
An arm whose result is made once its larger input is dead, from a value of the result's size:
the slot it takes is the one the branch's result is read from.
-/
private def armPastItsInput (inputs : Flagged Tensor) : Leaf .i32 #[2] Tensor :=
  let rows {m n : Nat} (t : Tensor .i32 #[m, n]) (operator : ReduceOp) : Tensor .i32 #[m] :=
    (by simp [Shape.eraseAxis_eq] : Shape.eraseAxis #[m, n] 1 = #[m]) ▸ t.reduce operator 1
  branch inputs.flag inputs
    (fun inputs =>
      let repeated : Tensor .i32 #[2, 2] := (rows inputs.matrix .add).broadcast #[2]
      ⟨rows repeated .max⟩)
    (fun inputs =>
      ⟨(by simp [Shape.eraseAxis_eq] : Shape.eraseAxis #[2, 2] 0 = #[2]) ▸
        inputs.matrix.reduce .add 0⟩)

private def flagged (flag : Int32) : Flagged HostData :=
  ⟨⟨#[flag], rfl⟩, ⟨#[1, 2, 3, 4], rfl⟩⟩

#guard (evalCpu armPastItsInput (flagged 1)).map (·.leaf) == some #[7, 7]
#guard (evalCpu armPastItsInput (flagged 0)).map (·.leaf) == some #[4, 6]

/--
What sharing slots across sizes and dtypes gives. A value takes a dead slot of another size, which
grows if it must: the funnel's five values need two buffers besides its six inputs. A kernel
updates a dying operand of another dtype in place: a mask over the float it compares, and a float
or an unsigned integer over the mask that picks it.
-/
private def checkSlotSharing : IO Unit := do
  let buffersOf {I O : (DType → Shape → Type) → Type} [PyTree I] [PyTree O]
      (f : I Tensor → O Tensor) : IO Nat := do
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

private def checkKernelSuite (device : Device) : IO Unit := do
  checkGpuMatchesCpu device "rowSumsPlusDiagonal" rowSumsPlusDiagonal [twoByTwo]
  checkGpuMatchesCpu device "sumOfEight" sumOfEight [eights #[4]]
  checkGpuMatchesCpu device "cutByReduction" cutByReduction [eights #[2, 2]]
  checkGpuMatchesCpu device "hub" hub [hubInputs]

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
  let sixWeighted : Args (Leaf .i32 #[6]) (Leaf .i32 #[3]) HostData :=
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
  checkGpuMatchesCpu device "scatterTimesInt32" (scatterTimes (d := .i32))
    [addTimesInputs 5, addTimesInputs 0, addTimesInputs 1]
  checkGpuMatchesCpu device "scatterTimesFloat32" (scatterTimes (d := .f32)) [addTimesInputs 3]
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
  checkGpuMatchesCpu device "countCellsByExits" countCellsByExits
    [cells 3 4, cells 0 4, cells 3 0]
  checkGpuMatchesCpu device "addTimesFromThree" addTimesFromThree
    [addTimesInputs 5, addTimesInputs 2, addTimesInputs 0]
  checkGpuMatchesCpu device "squareOrDouble" (squareOrDouble (d := .i32))
    [addTimesInputs 1, addTimesInputs 0]
  checkGpuMatchesCpu device "squareOrDoubleFloat32" (squareOrDouble (d := .f32))
    [addTimesInputs 1, addTimesInputs 0]
  checkGpuMatchesCpu device "branchLoss" (solve (d := Int32) branchLoss)
    [branchLossArgs 1, branchLossArgs 0]
  checkGpuMatchesCpu device "squareAtMost" (squareAtMost 3)
    [squareAtMostInputs 0, squareAtMostInputs 2, squareAtMostInputs 5]
  checkGpuMatchesCpu device "squareLoss" (solve (d := Int32) squareLoss)
    [squareLossArgs 0, squareLossArgs 2, squareLossArgs 5]
  -- One loaded program takes any number of steps: the count is an input.
  checkGpuMatchesCpu device "momentumTrain" (momentumTrain (d := Float32) 0.25 0.5)
    [momentumTrainInputs 0, momentumTrainInputs 1, momentumTrainInputs 5]
  checkGpuMatchesCpu device "momentumTrainFloat16" (momentumTrain (d := Float16) 0.25 0.5)
    [momentumTrainInputs 2]
  checkGpuMatchesCpu device "mlpTrain" mlpTrain
    [mlpTrainInputs 3, mlpTrainInputs 0]

private def checkGpuFloat32Close
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (device : Device)
    (label : String)
    (tol : Float)
    (f : I Tensor → O Tensor)
    (inputs : I HostData)
  : IO Unit := do
  let program ← IO.ofExcept (Program.stage f)
  let exec ← compile device program
  let cpuOut ← IO.ofExcept (Interp.run program inputs)
  let gpuOut ← PyTree.read (← exec.run inputs)
  for (cpuArr, gpuArr) in (leafValues cpuOut).zip (leafValues gpuOut) do
    if cpuArr.size != gpuArr.size then
      throw (.userError s!"{label}: size mismatch {gpuArr.size} != {cpuArr.size}")
    for i in [0:cpuArr.size] do
      let diff := Float.abs (cpuArr[i]! - gpuArr[i]!)
      if diff > tol then
        throw (.userError
          s!"{label}[{i}]: GPU {gpuArr[i]!} != CPU {cpuArr[i]!} (diff {diff} > {tol})")

private def matmulBiasReluShape
    {d : DType}
    {m k n : Nat}
    (inputs : Args (Pair d #[m, k] #[k, n]) (Leaf d #[n]) Tensor)
  : Leaf d #[m, n] Tensor :=
  let bias : Tensor d #[m, n] := inputs.consts.leaf.broadcast #[m]
  ⟨(matmul inputs.params.first inputs.params.second + bias).relu⟩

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
    {m k n : Nat}
    (inputs : Pair d #[k, m] #[n, k] Tensor)
  : Leaf d #[m, n] Tensor :=
  -- Exercises col-major A^T @ B^T tile loads on both operands.
  let aT : Tensor d #[m, k] := swapAxes2D k m ▸ inputs.first.swapAxes 0 1
  let bT : Tensor d #[k, n] := swapAxes2D n k ▸ inputs.second.swapAxes 0 1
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
  let swapped : Tensor Int32 #[7, 11, 5] :=
    (by decide : Shape.swapAxes #[5, 11, 7] 0 2 = #[7, 11, 5]) ▸ x.leaf.swapAxes 0 2
  ⟨swapped.reduce .add 1⟩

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

private def checkMathSuite (device : Device) : IO Unit := do
  checkGpuFloat32Close device "expAndSqrt" 1e-4 expAndSqrt expAndSqrtInputs
  checkGpuMatchesCpu device "expAndSqrtInt32" expAndSqrt [expAndSqrtInts]
  -- Large integers, none with a root next to a whole number.
  checkGpuMatchesCpu device "rootsOfLargeInts" roots
    [⟨⟨#[16793700, 123456789, 1073800000, 2147483647], rfl⟩⟩]
  checkGpuMatchesCpu device "converted" converted [convertedInputs]
  checkGpuMatchesCpu device "convertedInts" convertedInts [convertedIntsInputs]
  checkGpuMatchesCpu device "halves" halves [halvesInputs]
  checkGpuMatchesCpu device "arithmetic" arithmetic [arithmeticInputs]
  checkGpuMatchesCpu device "unsignedRemainders" unsignedRemainders [unsignedRemaindersInputs]
  checkGpuFloat32Close device "sigmoids" 1e-6 sigmoids ⟨⟨#[0, 2, -20], rfl⟩⟩
  checkGpuFloat32Close device "expSqrtLoss" 1e-5 (solve expSqrtLoss) expSqrtInputs
  checkGpuMatchesCpu device "castLoss" (solve castLoss) [castInputs]
  checkGpuFloat32Close device "adamStep" 1e-5 adamStep adamInputs

private def checkIndexSuite (device : Device) : IO Unit := do
  checkGpuMatchesCpu device "transposedByGather" transposedByGather [twoByThree]
  checkGpuMatchesCpu device "gathers" gathers [gathersInputs]
  for (name, d) in [("Int32", DType.i32), ("UInt32", .u32), ("Float32", .f32), ("Float16", .f16)] do
    checkGpuMatchesCpu device s!"scatteredAt{name}" (scatteredAt (d := d) #[2, 2])
      [scatteredAtInputs]
  -- Thousands of elements to each of a few sums, which a device adds in no set order. The floats
  -- are whole numbers of eighths, so that every order gives one sum.
  checkGpuMatchesCpu device "manyToEachInt32" (scatteredAt #[4, 4])
    [{ params := ⟨detInt32 #[40000] 5⟩, consts := ⟨detInt32 #[40000] 3⟩ }]
  checkGpuMatchesCpu device "manyToEachFloat32" (scatteredAt #[4, 4])
    [{ params := ⟨detFloat32 #[40000] 5⟩, consts := ⟨detInt32 #[40000] 3⟩ }]
  checkGpuMatchesCpu device "gatherLoss" (solve gatherLoss) [gatherLossInputs]
  checkGpuMatchesCpu device "scatterAtLoss" (solve scatterAtLoss) [scatterAtLossInputs]

private def checkScanSuite (device : Device) : IO Unit := do
  checkGpuMatchesCpu device "shifted" shifted [six]
  checkGpuMatchesCpu device "scans" scans [scansInputs]
  for n in [1, 2, 7, 64, 1000] do
    checkGpuMatchesCpu device s!"prefixSums{n}" (prefixSums (n := n)) [⟨detInt32 #[n] n⟩]
  checkGpuMatchesCpu device "sortKeys" sortKeys [sortKeysInputs]
  checkGpuMatchesCpu device "taken" taken [takenInputs]
  checkGpuMatchesCpu device "stacked" stacked [weights3]
  checkGpuMatchesCpu device "nonzeros" nonzeros [nonzerosInputs]
  checkGpuMatchesCpu device "productsLoss" (solve (scanLoss .mul))
    [scanLossInputs ⟨#[1, 2, 3, 4, 5, 6], rfl⟩]
  checkGpuMatchesCpu device "maximaLoss" (solve (scanLoss .max))
    [scanLossInputs ⟨#[3, 1, 5, 2, 4, 0], rfl⟩]
  checkGpuMatchesCpu device "takeLoss" (solve takeLoss) [takeLossInputs]
  checkGpuMatchesCpu device "stackLoss" (solve stackLoss) [stackLossInputs]
  checkGpuMatchesCpu device "convolved" convolved [twoByThree]
  checkGpuMatchesCpu device "convolveLoss" (solve convolveLoss) [convolveLossInputs]
  checkGpuFloat32Close device "similarity" 1e-5 similarity ⟨speckled 0, speckled 50⟩

/-- The order that a stable sort on the host puts `keys` in. -/
private def stableOrder {α : Type} [Inhabited α] (keys : Array α) (le : α → α → Bool)
  : Array Int32 :=
  ((List.range keys.size).mergeSort fun i j => le keys[i]! keys[j]!).toArray.map (·.toInt32)

private def floatOrder {n : Nat} (x : Leaf .f32 #[n] Tensor) : Leaf .i32 #[n] Tensor :=
  ⟨argsort x.leaf.sortKey⟩

private def wordOrder {n : Nat} (keys : Leaf .u32 #[n] Tensor) : Leaf .i32 #[n] Tensor :=
  ⟨argsort keys.leaf⟩

/--
A sort gives the order that a stable sort on the host does, on the interpreter and on a device:
of floats, many of them equal, and of words whose every digit differs.
-/
private def checkSorts (device : Device) : IO Unit := do
  let check {n : Nat} {d : DType} [Inhabited d.Host] (label : String)
      (sort : Leaf d #[n] Tensor → Leaf .i32 #[n] Tensor) (keys : Leaf d #[n] HostData)
      (le : d.Host → d.Host → Bool) : IO Unit := do
    let program ← IO.ofExcept (Program.stage sort)
    let order ← IO.ofExcept (Interp.run program keys)
    unless order.leaf.toArray == stableOrder keys.leaf.toArray le do
      throw (.userError s!"{label}: not the order of a stable sort")
    checkGpuMatchesCpu device label sort [keys]
  for n in [1, 5, 40, 1000] do
    check s!"floatOrder{n}" (floatOrder (n := n)) ⟨detFloat32 #[n] n⟩ (· ≤ ·)
  let words : Leaf .u32 #[300] HostData := ⟨Vector.ofFn fun i => (i.val * 2654435761).toUInt32⟩
  check "wordOrder" wordOrder words (· ≤ ·)

--
-- Gaussian splatting
--

/-- A number between `low` and `high` at each element of each leaf of `P`, the same every run. -/
private def randomTree
    (P : (DType → Shape → Type) → Type)
    [PyTree P]
    (seed : Nat)
    (low high : Float)
  : P HostData :=
  let leaf (d : DType) (shape : Shape) : StateM StdGen (HostData d shape) :=
    Vector.ofFnM fun _ => modifyGet fun random =>
      let (n, random) := randNat random 0 (2 ^ 24)
      (Datatype.ofFloat (low + (high - low) * n.toFloat / (2 ^ 24 : Float)), random)
  Id.run ((PyTree.generateM fun d shape _ => leaf d shape).run' (mkStdGen seed))

/-- The leaves of `P`, numbered in traversal order. -/
private def leafNumbers (P : (DType → Shape → Type) → Type) [PyTree P] : P fun _ _ => Nat :=
  Id.run ((PyTree.generateM (M := StateM Nat) fun _ _ _ =>
    modifyGet fun next => (next, next + 1)).run' 0)

/-- The sum, over every element of every leaf, of the product of that of `a` and that of `b`. -/
private def treeDot {P : (DType → Shape → Type) → Type} [PyTree P] (a b : P HostData) : Float :=
  let products : P fun _ _ => Float := PyTree.zipWith (fun _ _ a b =>
    (a.zipWith (fun x y => Datatype.toFloat x * Datatype.toFloat y) b).foldl (· + ·) 0) a b
  (PyTree.toList (fun _ _ product => product) products).foldl (· + ·) 0

/--
That the gradient `valueAndGrad` gives `loss` at `inputs` is its slope. Along a random direction
in each leaf of its parameters in turn, the slope that the gradient predicts is that between the
losses a `step` either way, as the interpreter computes them: to within `tolerance` of it, and
what rounding each loss to 32 bits can add.
-/
private def checkGradient
    {P C : (DType → Shape → Type) → Type}
    [PyTree P]
    [PyTree C]
    (label : String)
    (loss : P Tensor → C Tensor → Scalar .f32)
    (inputs : Args P C HostData)
    (step tolerance : Float)
  : IO Unit := do
  let solved ← IO.ofExcept (Program.stage (solve loss))
  let valued ← IO.ofExcept (Program.stage fun (args : Args P C Tensor) =>
    (⟨loss args.params args.consts⟩ : Leaf .f32 #[] Tensor))
  let gradient := (← IO.ofExcept (Interp.run solved inputs)).grads
  let directions := randomTree P 11 (-1) 1
  for leaf in [0:(PyTree.tys P).length] do
    let direction : P HostData := PyTree.zipWith (fun _ _ number values =>
      if number == leaf then values else Vector.replicate _ Datatype.zero)
      (leafNumbers P) directions
    let lossAlong (distance : Float) : IO Float := do
      let params : P HostData := PyTree.zipWith (fun _ _ values direction =>
        values.zipWith (fun x v =>
          Datatype.ofFloat (Datatype.toFloat x + distance * Datatype.toFloat v)) direction)
        inputs.params direction
      pure (← IO.ofExcept (Interp.run valued { inputs with params })).leaf.toArray[0]!.toFloat
    let slope := ((← lossAlong step) - (← lossAlong (-step))) / (2 * step)
    let predicted := treeDot gradient direction
    unless (slope - predicted).abs ≤ tolerance * max slope.abs predicted.abs + 1e-7 / step do
      throw (.userError
        s!"{label}: along leaf {leaf} the loss has slope {slope}, not {predicted}")

private def splatFrame : Splat.Frame :=
  { width := 32, height := 32 }

/-- A camera turned about the world's y axis, which sees the origin 4 ahead and off its centre. -/
private def splatCamera : Splat.Camera HostData :=
  { rotation := #v[0.8, 0, -0.6, 0, 1, 0, 0.6, 0, 0.8]
    translation := #v[0.3, 0.2, 4]
    focal := #v[48, 50]
    centre := #v[16, 15] }

/-- Tiles that each have room for every splat, though few splats reach every tile. -/
private def splatTiles : Splat.Tiles :=
  { size := 8, capacity := 6 }

/-- Six Gaussians near the origin, each a few pixels wide to a camera 4 away. -/
private def splatGaussians (seed : Nat) : Splat.Gaussians 6 HostData :=
  let between (low high : Float) := randomTree (Splat.Gaussians 6) seed low high
  { means := (between (-0.6) 0.6).means
    logScales := (between (-1.9) (-0.9)).logScales
    rotations := (between (-1) 1).rotations
    opacities := (between (-1) 1.5).opacities
    colors := (between (-1.5) 1.5).colors }

private abbrev SplatArgs : (DType → Shape → Type) → Type :=
  Args (Splat.Gaussians 6) (Splat.Shot splatFrame)

private def splatImages (args : SplatArgs Tensor)
  : Pair .f32 #[splatFrame.height, splatFrame.width, 3] #[splatFrame.height, splatFrame.width, 3]
      Tensor :=
  let splats := Splat.project splatFrame args.consts.camera args.params
  ⟨Splat.render splatFrame splats, Splat.renderTiles splatFrame splatTiles splats⟩

private def splatArgs
    (gaussians : Splat.Gaussians 6 HostData)
    (photograph : HostData .f32 #[splatFrame.height, splatFrame.width, 3])
  : SplatArgs HostData :=
  { params := gaussians
    consts := { camera := splatCamera, photograph } }

private def greatestDifference (a b : Array Float32) : Float :=
  (a.zipWith (fun x y => (x.toFloat - y.toFloat).abs) b).foldl max 0

/--
Rows for density control to work on: a small Gaussian, a large one and two more small ones, a row
that holds none, and a faint one.
-/
private def crowd : Splat.Gaussians 6 HostData :=
  let rows {width : Nat} (value : Nat → Nat → Float) : HostData .f32 #[6, width] :=
    Vector.ofFn fun i => (value (i.val / width) (i.val % width)).toFloat32
  { means := rows fun row axis => (3 * row + axis).toFloat
    logScales := rows fun row axis => Float.log (if row == 1 then 0.2 / 2 ^ axis.toFloat else 0.005)
    rotations := rows fun row part => if part == 0 || (row == 1 && part == 3) then 1 else 0
    opacities := ⟨#[2, 2, 2, 2, -20, -6], rfl⟩
    colors := rows fun row channel => (row + channel).toFloat }

private def densified {n : Nat} (density : Splat.Density) (now : Splat.TrainingOutputs n Tensor)
  : Splat.TrainingOutputs n Tensor :=
  let (gaussians, state) := density.apply now.gaussians now.state now.pull
  { now with gaussians, state }

/-- `crowd` before density control, with an optimizer's state that is all ones. -/
private def crowdPulled (pulls : Vector Float32 6) : Splat.TrainingOutputs 6 HostData :=
  { loss := Vector.replicate _ 0, gaussians := crowd, state := randomTree _ 0 1 1, pull := pulls }

private def crowdAfter (pulls : Vector Float32 6)
  : Splat.Gaussians 6 HostData × AdamState (Splat.Gaussians 6) HostData :=
  match Program.stage (densified {}) >>= (Interp.run · (crowdPulled pulls)) with
  | .ok after => (after.gaussians, after.state)
  | .error _ => (randomTree _ 0 0 0, randomTree _ 0 0 0)

/-- Row `row` of each leaf of `tree`: a centre, three scales, a quaternion, an opacity, a colour. -/
private def rowOfEach {n : Nat} (tree : Splat.Gaussians n HostData) (row : Nat) : Array Float :=
  (leafValues tree).toArray.flatMap fun values =>
    values.extract (row * (values.size / n)) ((row + 1) * (values.size / n))

-- Three Gaussians that the loss pulls, and two rows to put more in, one of them the faint one's:
-- the first small one is cloned and the large one is split, and the last stays as it is.
private def grown : Splat.Gaussians 6 HostData × AdamState (Splat.Gaussians 6) HostData :=
  crowdAfter #v[1, 1, 0, 1, 0, 0]

#guard [0, 4].all fun row => rowOfEach grown.1 row == rowOfEach crowd 0
#guard [2, 3].all fun row => rowOfEach grown.1 row == rowOfEach crowd row
-- Each half is smaller by a factor of 1.6, and otherwise the whole.
#guard [1, 5].all fun row =>
  let half := rowOfEach grown.1 row
  ((half.extract 3 6).zipWith (· - ·) ((rowOfEach crowd 1).extract 3 6)).all
      (fun smaller => (smaller + Float.log 1.6).abs < 1e-6) &&
    half.extract 6 14 == (rowOfEach crowd 1).extract 6 14
-- The halves are on either side of the whole, which is at 3, 4, 5. It reaches 0.2, 0.1 and 0.05,
-- and a quarter turn takes the first of those to the second axis and the second to minus the first.
#guard [(1, 1), (5, -1)].all fun (row, side) =>
  ((rowOfEach grown.1 row).extract 0 3).zipWith (· - ·)
      #[3 - side * 0.1, 4 + side * 0.2, 5 + side * 0.05] |>.all (·.abs < 1e-6)
-- The optimizer starts afresh on the clone and on both halves.
#guard [grown.2.mean, grown.2.meanSquare].all fun tree =>
  (List.range 6).map (fun row => (rowOfEach tree row).all (· == 0)) ==
    [false, true, false, false, true, true]
-- With one clone to make, it takes the row that held nothing, and the faint Gaussian is dropped,
-- hard as the loss pulls it.
#guard
  let thinned := (crowdAfter #v[1, 0, 0, 0, 0, 1]).1
  rowOfEach thinned 4 == rowOfEach crowd 0 && (rowOfEach thinned 5)[10]! == Splat.unused &&
    (Splat.aliveRows thinned).size == 5

/--
The tutorial's renderers and its training step. The tiled renderer draws what the dense one does,
but for the little that a splat adds past its box. The gradient of the loss through the dense one
is its slope, and that through the tiled one is close to it. A device computes what the
interpreter does, and training on it brings the loss down.
-/
private def checkSplat (device : Device) : IO Unit := do
  let imagesOf ← IO.ofExcept (Program.stage splatImages)
  let noise : Leaf .f32 #[splatFrame.height, splatFrame.width, 3] HostData := randomTree _ 5 0 1
  let args := splatArgs (splatGaussians 1) noise.leaf
  let images ← IO.ofExcept (Interp.run imagesOf args)
  let difference := greatestDifference images.first.toArray images.second.toArray
  unless difference < 0.002 do
    throw (.userError s!"splat: the tiled image is {difference} from the dense one")
  let dense := Splat.shotLoss (Splat.render splatFrame)
  let tiled := Splat.shotLoss (Splat.renderTiles splatFrame splatTiles)
  -- Against noise, so that no pixel is near the kink of the loss, where its slope is not one.
  checkGradient "splatGradient" dense args 0.003 0.03
  let throughDense ← IO.ofExcept (Program.stage (solve dense) >>= (Interp.run · args))
  let throughTiled ← IO.ofExcept (Program.stage (solve tiled) >>= (Interp.run · args))
  let norm (values : Array Float) := (values.foldl (fun sum x => sum + x * x) 0).sqrt
  for (a, b) in (leafValues throughDense.grads).zip (leafValues throughTiled.grads) do
    unless norm (a.zipWith (· - ·) b) < 0.01 * norm a do
      throw (.userError "splat: the gradient through tiles is far from that through none")
  checkGpuFloat32Close device "splatTiledGradient" 1e-4 (solve tiled) args
  -- The pull is the length of the slopes by the centre, times how far ahead the camera sees it.
  let renderer := Splat.renderTiles splatFrame splatTiles
  let stepOf ← IO.ofExcept (Program.stage (Splat.trainingStep renderer))
  let stepped ← IO.ofExcept (Interp.run stepOf
    { gaussians := args.params, state := AdamState.init
      taken := ⟨#[0], rfl⟩, shot := args.consts })
  let rowsOf (leaf : HostData .f32 #[6, 3]) := (leaf.toArray.map (·.toFloat)).toList.toChunks 3
  let pulls := (rowsOf throughTiled.grads.means).zipWith
    (fun slopes centre => norm slopes.toArray * (0.6 * centre[0]! + 0.8 * centre[2]! + 4))
    (rowsOf args.params.means)
  unless greatestDifference stepped.pull.toArray (pulls.toArray.map (·.toFloat32)) < 1e-6 do
    throw (.userError s!"splat: the pulls are {stepped.pull.toArray}, not {pulls}")
  -- A run of three steps is those steps one at a time, each on its own shot.
  let runOf ← IO.ofExcept (Program.stage (Splat.trainingRun (count := 3) renderer))
  let shots : Vector (Splat.Shot splatFrame HostData) 3 := Vector.ofFn fun i =>
    { args.consts with
      photograph := (randomTree (Leaf .f32 #[splatFrame.height, splatFrame.width, 3]) i 0 1).leaf }
  let start : Splat.TrainingOutputs 6 HostData :=
    { loss := Vector.replicate _ 0, gaussians := splatGaussians 1
      state := AdamState.init, pull := Vector.replicate _ 0 }
  let order : Vector (Fin 3) 3 := #v[2, 0, 1]
  let oneAtATime ← (List.finRange 3).foldlM (init := start) fun now i => do
    let after ← IO.ofExcept (Interp.run stepOf
      { gaussians := now.gaussians, state := now.state
        taken := ⟨#[5 + i.val.toInt32], rfl⟩, shot := shots[order[i]] })
    pure { after with pull := now.pull.zipWith (· + ·) after.pull }
  let threeSteps : Splat.RunInputs splatFrame 6 3 #[3] HostData :=
    { gaussians := start.gaussians, state := start.state
      before := ⟨#[5], rfl⟩, shots := Stacked.ofParts shots
      order := order.map (·.val.toInt32) }
  let together ← IO.ofExcept (Interp.run runOf threeSteps)
  unless leafValues together == leafValues oneAtATime do
    throw (.userError "splat: a run of three steps is not those steps one at a time")
  checkGpuFloat32Close device "splatRun" 1e-4 (Splat.trainingRun (count := 3) renderer) threeSteps
  -- Three rounds of two steps are three such runs, with density control after the second alone.
  -- The mean pull on one Gaussian is past the threshold, and the sum of the two on all of them.
  let density : Splat.Density :=
    { pull := 0.043, large := 0, faint := 0.5
      every := 2, first := 12, last := 16 }
  let pairOf ← IO.ofExcept (Program.stage (Splat.trainingRun (count := 2) renderer))
  let densifiedOf ← IO.ofExcept (Program.stage (densified density))
  let runByRun ← (List.range 3).foldlM (init := start) fun now round => do
    let after ← IO.ofExcept (Interp.run pairOf
      { gaussians := now.gaussians, state := now.state
        before := ⟨#[(10 + 2 * round).toInt32], rfl⟩
        shots := Stacked.ofParts shots, order := ⟨#[round.toInt32, 1], rfl⟩ })
    if round != 1 then pure after else
      let controlled ← IO.ofExcept (Interp.run densifiedOf
        { after with pull := after.pull.map (· / 2) })
      if leafValues controlled.gaussians == leafValues after.gaussians then
        throw (.userError "splat: density control changed nothing to compare")
      pure { controlled with pull := after.pull }
  let threeRounds : Splat.RunInputs splatFrame 6 3 #[3, density.every] HostData :=
    { gaussians := start.gaussians, state := start.state, before := ⟨#[10], rfl⟩
      shots := Stacked.ofParts shots, order := ⟨#[0, 1, 1, 1, 2, 1], rfl⟩ }
  let roundsOf ← IO.ofExcept (Program.stage (Splat.trainingRounds density renderer))
  unless leafValues (← IO.ofExcept (Interp.run roundsOf threeRounds)) == leafValues runByRun do
    throw (.userError "splat: three rounds are not those runs one at a time")
  checkGpuFloat32Close device "splatRounds" 1e-3 (Splat.trainingRounds density renderer) threeRounds
  checkGpuFloat32Close device "splatDensity" 1e-6 (densified {}) (crowdPulled #v[1, 1, 0, 1, 0, 0])
  -- A photograph of other Gaussians, so that there are some for training to find.
  let truth ← IO.ofExcept (Interp.run imagesOf (splatArgs (splatGaussians 3) noise.leaf))
  let run ← compile device (← IO.ofExcept (Program.stage
    (Splat.trainingRun (count := 50) renderer)))
  let truths ← (Backend.webgpu device).put
    (Stacked.ofParts #v[{ args.consts with photograph := truth.first }])
  let mut now : Splat.TrainingOutputs 6 Data := start
  let mut losses := #[]
  for round in [0:4] do
    now ← run.run
      { gaussians := now.gaussians, state := now.state
        before := .host ⟨#[(50 * round).toInt32], rfl⟩, shots := truths
        order := .host (Vector.replicate _ 0) }
    losses := losses.push (← now.loss.read).toArray[0]!.toFloat
  unless losses.back! < 0.5 * losses[0]! do
    throw (.userError s!"splat: training took the loss from {losses[0]!} to {losses.back!}")
  IO.println (s!"Splat: tiles within {difference} of none, and a loss of {losses[0]!} after 50 " ++
    s!"steps is {losses.back!} after 200")

/-- Two pairs, stacked: the second of them is that of each leaf. -/
private def stackedPairs : Stacked 2 (Pair .i32 #[2] #[1, 2]) HostData :=
  Stacked.ofParts #v[
    ⟨⟨#[1, 2], rfl⟩, ⟨#[3, 4], rfl⟩⟩,
    ⟨⟨#[5, 6], rfl⟩, ⟨#[7, 8], rfl⟩⟩]

private def stackedAt (args : Args (Stacked 2 (Pair .i32 #[2] #[1, 2])) (Leaf .i32 #[]) Tensor)
  : Pair .i32 #[2] #[1, 2] Tensor :=
  args.params.at args.consts.leaf

#guard
  match Program.stage stackedAt >>=
    (Interp.run · { params := stackedPairs, consts := ⟨⟨#[1], rfl⟩⟩ }) with
  | .ok picked => picked.first.toArray == #[5, 6] && picked.second.toArray == #[7, 8]
  | .error _ => false

/-- A small round Gaussian that `splatCamera` sees 3 to its right and a tenth ahead. -/
private def beside : Splat.Gaussians 1 HostData :=
  { means := ⟨#[-0.18, 0, -4.74], rfl⟩
    logScales := Vector.replicate _ (Float.log 0.01).toFloat32
    rotations := ⟨#[1, 0, 0, 0], rfl⟩
    opacities := ⟨#[0], rfl⟩
    colors := ⟨#[0, 0, 0], rfl⟩ }

private def splatOf (args : Args (Splat.Gaussians 1) Splat.Camera Tensor)
  : Leaf .f32 #[1, Splat.Column.count] Tensor :=
  ⟨Splat.project splatFrame args.consts args.params⟩

-- The perspective's Jacobian is held: left alone, it would stretch that splat over 432 pixels.
#guard
  match Program.stage splatOf >>= (Interp.run · { params := beside, consts := splatCamera }) with
  | .ok splat => (splat.leaf.toArray[Splat.Column.reachX.ctorIdx]!.toFloat - 15.78).abs < 0.01
  | .error _ => false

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
What COLMAP writes of two photographs, each 8 by 4 to it and half that here. `b` is taken from the
world's origin, and `a` from 4 behind it, turned a quarter of the way round the way it looks. Both
show the one point.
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
    natural 4 2, reals [half, 0, 0, half], reals [0, 0, 4], natural 4 1, "a.jpg".toUTF8,
    natural 1 0, natural 8 0])
  IO.FS.writeBinFile (sparse / "points3D.bin") (joined [
    natural 8 1,
    natural 8 1, reals [1, 2, -2], ⟨#[255, 0, 51]⟩, reals [0.5],
    natural 8 2, natural 4 1, natural 4 0, natural 4 2, natural 4 0])
  for (name, first) in [("a", 0), ("b", 100)] do
    IO.FS.writeBinFile (directory / "images" / s!"{name}.ppm")
      ("P6\n4 2\n255\n".toUTF8 ++ ⟨(Array.range 24).map fun i => (first + i).toUInt8⟩)

/--
`Capture.load` reads that as two cameras 1 either side of 0, `a` first, with the focal lengths and
centre of the smaller frame, and moves and scales the point as it does the cameras.
-/
private def checkCapture : IO Unit := IO.FS.withTempDir fun directory => do
  writeCapture directory
  let capture ← Splat.Capture.load { width := 4, height := 2 } directory
  let expect (what : String) (found expected : Array Float32) : IO Unit :=
    unless found.size == expected.size && greatestDifference found expected < 1e-6 do
      throw (.userError s!"capture: {what} is {found}, not {expected}")
  let #[a, b] := capture.photographs
    | throw (.userError s!"capture: {capture.photographs.size} photographs, not 2")
  expect "the rotation of a" a.camera.rotation.toArray #[0, -1, 0, 1, 0, 0, 0, 0, 1]
  expect "the translation of a" a.camera.translation.toArray #[0, 0, 1]
  expect "the rotation of b" b.camera.rotation.toArray #[1, 0, 0, 0, 1, 0, 0, 0, 1]
  expect "the translation of b" b.camera.translation.toArray #[0, 0, -1]
  expect "the focal lengths" a.camera.focal.toArray #[5, 6]
  expect "the centre" a.camera.centre.toArray #[2, 1]
  unless (a.pixels[0]!, b.pixels[23]!) == (0, 123) do
    throw (.userError "capture: the pixels are not those of the files")
  let #[point] := capture.points
    | throw (.userError s!"capture: {capture.points.size} points, not 1")
  expect "the point" ((point.position.toArray ++ point.color.toArray).map (·.toFloat32))
    #[0.5, 1, 0, 1, 0, 0.2]

/--
`writePly` writes the one Gaussian of three rows that is there, under the names that viewers look
for. A color of 0.5 is a harmonic of 0, and one of 1 is half of 1 over the constant harmonic.
-/
private def checkPly : IO Unit := IO.FS.withTempDir fun directory => do
  let rows {width : Nat} (held : Vector Float32 width) : HostData .f32 #[3, width] :=
    Vector.ofFn fun i => if i.val / width == 1 then held.toArray[i.val % width]! else 9
  let gaussians : Splat.Gaussians 3 HostData :=
    { means := rows #v[1, 2, 3], logScales := rows #v[-4, -5, -6], rotations := rows #v[1, 0, 0, 2]
      opacities := ⟨#[Splat.unused.toFloat32, 0.25, Splat.unused.toFloat32], rfl⟩
      colors := rows #v[0, 100, -100] }
  let path := directory / "one.ply"
  Splat.writePly path gaussians
  let names := ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1",
    "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
  let header := "ply\nformat binary_little_endian 1.0\nelement vertex 1\n" ++
    String.join (names.map (s!"property float {·}\n")) ++ "end_header\n"
  let bytes ← IO.FS.readBinFile path
  unless bytes.extract 0 header.utf8ByteSize == header.toUTF8 do
    throw (.userError "ply: the header is not the one that viewers look for")
  let body := bytes.extract header.utf8ByteSize bytes.size
  let found := (Array.range (body.size / 4)).map fun i =>
    Float32.ofBits ((List.range 4).foldr (init := 0) fun byte bits =>
      bits <<< 8 ||| body[4 * i + byte]!.toUInt32)
  let expected := #[1, 2, 3, 0, 1.7724539, -1.7724539, 0.25, -4, -5, -6, 1, 0, 0, 2]
  unless body.size == 4 * expected.size && greatestDifference found expected < 1e-5 do
    throw (.userError s!"ply: the Gaussian is {found}, not {expected}")

/--
Two steps of momentum, the second on what the first made: on the device, where that never comes to
the host, and on the CPU, from where the device left off. The second leaves the first's as it was.
-/
private def checkMomentumSteps (device : Device) : IO Unit := do
  let step := momentumStep (d := .f32) 0.25 0.5
  let onDevice ← (Backend.webgpu device).compile step
  let onCpu ← Backend.cpu.compile step
  let state : MomentumState (Quadratic .f32) HostData := { velocity := ⟨⟨#[2, 0], rfl⟩⟩ }
  let start : StepInputs (Quadratic .f32) (Quadratic .f32) (MomentumState (Quadratic .f32)) Data :=
    quadraticInputs (d := .f32) state
  let next (made : StepOutputs .f32 (Quadratic .f32) (MomentumState (Quadratic .f32)) Data) :=
    { start with params := made.params, state := made.state }
  let first ← onDevice start
  let second ← onDevice (next first)
  let secondOnCpu ← onCpu (next first)
  let firstOnCpu ← onCpu start
  for (made, expected) in [(first, firstOnCpu), (second, secondOnCpu)] do
    unless leafBytes (← PyTree.read made) == leafBytes (← PyTree.read expected) do
      throw (.userError "momentum: a step on the device is not that on the CPU")

def main : IO Unit := do
  let device ← Device.create
  IO.println s!"WebGPU device: {← device.name}"
  checkFusionCounts
  -- Exercise repeated dispatch of the same compiled graph on different inputs.
  let reluBiasInputs2 : Pair .i32 #[2, 2] #[2] HostData :=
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
  checkGpuMatchesCpu device "pickFloats" pickFloats [maskInputs]
  checkGpuMatchesCpu device "pickUnsigned" pickUnsigned [maskInputs]
  checkGpuMatchesCpu device "funnel" funnel [funnelInputs]
  checkGpuMatchesCpu device "armPastItsInput" armPastItsInput [flagged 1, flagged 0]
  checkFloat16Suite device
  checkGpuMatchesCpu device "bmatmulInt32" bmatmulLeaf [bmatmulIntInputs]
  checkGpuMatchesCpu device "mlpGrad" (solve (d := Int32) mlpLoss) [mlpInputs]
  checkGpuMatchesCpu device "sharedGrad" (solve (d := Int32) sharedLoss) [sharedInputs]
  checkGpuMatchesCpu device "matmulGrad" (solve (d := Float32) matmulLoss) [matmulLossInputs]
  checkGpuMatchesCpu device "emptyGrad" (solve (d := Int32) emptyLoss) [emptyInputs]
  checkGpuMatchesCpu device "sgdStep" (sgdStep (d := Float32) 0.25) [quadraticInputs {}]
  checkMomentumSteps device
  checkMatmulSuite device
  checkLoopReuse
  checkSlotSharing
  checkKernelSuite device
  checkViewSuite device
  checkLoopSuite device
  checkMathSuite device
  checkIndexSuite device
  checkScanSuite device
  checkSorts device
  checkCapture
  checkPly
  checkSplat device
  -- More elements than one dispatch dimension of 64-wide workgroups covers.
  checkGpuMatchesCpu device "flatDispatchSpill" (reluLeaf (d := .i32))
    [⟨detInt32 #[65535 * 64 + 1000] 24⟩]
  IO.println "All WebGPU differential tests passed!"

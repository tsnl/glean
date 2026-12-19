import Glean.Std.NN
import Glean.Lower.Fuse
import Glean.Lower.Interp
import Glean.Lower.Program
import Glean.Lower.WebGPU

open Glean Glean.Std Glean.Lower Glean.Lower.WebGPU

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
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (f : {σ : Type} → I (Tensor σ d) → Stage σ (O (Tensor σ d)))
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
    {σ : Type}
    (inputs : Pair #[2, 2] #[2] (Tensor σ Int32))
  : Stage σ (Tensor σ Int32 #[2, 2]) := do
  let b : Tensor σ Int32 #[2, 2] ← inputs.second.broadcast #[2]
  (← inputs.first + b).relu

private def reluBiasInputs : Pair #[2, 2] #[2] (Value Int32) :=
  ⟨⟨#[1, -3, 2, 0], rfl⟩, ⟨#[-1, 2], rfl⟩⟩

private def reluBiasLeaf
    {σ : Type}
    (inputs : Pair #[2, 2] #[2] (Tensor σ Int32))
  : Stage σ (Leaf #[2, 2] (Tensor σ Int32)) := do
  pure ⟨← reluBias inputs⟩

private def reluBiasTransposedLeaf
    {σ : Type}
    (inputs : Pair #[2, 2] #[2] (Tensor σ Int32))
  : Stage σ (Leaf (Shape.swapAxes #[2, 2] 0 1) (Tensor σ Int32)) := do
  pure ⟨← (← reluBias inputs).swapAxes 0 1⟩

#guard (evalCpu reluBiasLeaf reluBiasInputs).map (·.leaf) == some #[0, 0, 1, 2]
#guard (evalCpu reluBiasTransposedLeaf reluBiasInputs).map (·.leaf) == some #[0, 1, 0, 2]

/-- Reducing `max` over an empty axis fails, unless lowering prunes it as undemanded. -/
private def failingMax {σ : Type} : Stage σ (Tensor σ Int32 (Shape.eraseAxis #[0] 0)) := do
  let empty : Tensor σ Int32 #[0] ← literal ⟨#[], rfl⟩
  empty.reduce .max 0

private def unusedFailingMax
    {σ : Type}
    (inputs : Pair #[2, 2] #[2] (Tensor σ Int32))
  : Stage σ (Leaf #[2, 2] (Tensor σ Int32)) := do
  let _ ← failingMax
  pure ⟨← reluBias inputs⟩

#guard (evalCpu (O := Leaf _) (fun _ => do pure ⟨← failingMax⟩) reluBiasInputs).isNone
#guard (evalCpu unusedFailingMax reluBiasInputs).map (·.leaf) == some #[0, 0, 1, 2]

/-- Statements the result does not depend on are pruned before lowering, whatever their dtype. -/
private def unusedMixedDType
    {σ : Type}
    (inputs : Pair #[2, 2] #[2] (Tensor σ Int32))
  : Stage σ (Leaf #[2, 2] (Tensor σ Int32)) := do
  let _ ← Scalar.lit (7 : UInt32)
  pure ⟨← reluBias inputs⟩

#guard (evalCpu unusedMixedDType reluBiasInputs).map (·.leaf) == some #[0, 0, 1, 2]

private def Glean.Term.lets
    {Δ : List (List Ty)}
    {Γ tys : List Ty}
  : Term Δ Γ tys → Nat
  | .results _ => 0
  | .let_ _ _ body => body.lets + 1
  | .branch _ ifNonzero ifZero rest => ifNonzero.lets + ifZero.lets + rest.lets
  | .loop _ body rest => body.lets + rest.lets
  | .jump _ _ => 0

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
    (inputs : Pair #[m, k] #[k, n] (Tensor σ d))
  : Stage σ (Leaf #[m, n] (Tensor σ d)) := do
  pure ⟨← matmul inputs.first inputs.second⟩

private def bmatmulLeaf
    {σ : Type}
    (inputs : Pair (#[2] ++ #[1, 2]) (#[2] ++ #[2, 1]) (Tensor σ Int32))
  : Stage σ (Leaf (#[2] ++ #[1, 1]) (Tensor σ Int32)) := do
  pure ⟨← bmatmul inputs.first inputs.second⟩

private def matmulIntInputs : Pair #[2, 2] #[2, 2] (Value Int32) :=
  ⟨⟨#[1, 2, 3, 4], rfl⟩, ⟨#[5, 6, 7, 8], rfl⟩⟩

private def matmulF32Inputs : Pair #[1, 2] #[2, 2] (Value Float32) :=
  ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩

private def matmulF16Inputs : Pair #[2, 3] #[3, 2] (Value Float16) :=
  ⟨⟨#[1.5, -2.0, 0.25, 0.1, 3.0, -0.5], rfl⟩,
   ⟨#[2.0, 0.5, -1.0, 3.0, 4.0, -0.25], rfl⟩⟩

private def bmatmulIntInputs : Pair (#[2] ++ #[1, 2]) (#[2] ++ #[2, 1]) (Value Int32) :=
  ⟨⟨#[1, 2, 5, 6], rfl⟩, ⟨#[3, 4, 7, 8], rfl⟩⟩

#guard (evalCpu (d := Int32) matmulLeaf matmulIntInputs).map (·.leaf) == some #[19, 22, 43, 50]
#guard (evalCpu (d := Float32) matmulLeaf matmulF32Inputs).map (·.leaf) == some #[4.0, 6.0]
#guard (evalCpu (d := Float16) matmulLeaf matmulF16Inputs).map (·.leaf) ==
  some #[6.0, -5.3125, -4.80078125, 9.171875]
#guard (evalCpu bmatmulLeaf bmatmulIntInputs).map (·.leaf) == some #[11, 83]

private def elemSuite
    {σ : Type}
    {d : DType}
    (inputs : Pair #[4] #[4] (Tensor σ d))
  : Stage σ (Leaf #[4] (Tensor σ d)) := do
  let a := inputs.first
  let b := inputs.second
  let sum ← a + b
  let diff ← a - b
  let prod ← sum * diff
  let quot : Tensor σ d #[4] ← prod / (← (← b.unary .abs) + (← fill (d := d) #[4] Datatype.one))
  let scaled ← (← quot.relu) + (← (← a.neg).unary .sign)
  pure ⟨scaled⟩

private def elemF16Inputs : Pair #[4] #[4] (Value Float16) :=
  ⟨⟨#[0.1, -1.5, 3.25, 0.0], rfl⟩, ⟨#[0.2, 0.3, -2.5, 1.0], rfl⟩⟩

private def lessThan
    {σ : Type}
    {d : DType}
    (inputs : Pair #[4] #[4] (Tensor σ d))
  : Stage σ (Leaf #[4] (Tensor σ d)) := do
  pure ⟨← inputs.first.lt inputs.second⟩

private def lessThanInputs
    {α : Type}
    [OfNat α 0]
    [OfNat α 2]
    [OfNat α 5]
  : Pair #[4] #[4] (Value α) :=
  ⟨⟨#[0, 2, 5, 2], rfl⟩, ⟨#[2, 2, 0, 5], rfl⟩⟩

#guard (evalCpu (d := Int32) lessThan lessThanInputs).map (·.leaf) == some #[1, 0, 0, 1]
-- An unsigned difference wraps, so `lt` is a comparison and not the sign of one.
#guard (evalCpu (d := UInt32) lessThan lessThanInputs).map (·.leaf) == some #[1, 0, 0, 1]
#guard (evalCpu (d := Float16) lessThan elemF16Inputs).map (·.leaf) == some #[1, 1, 0, 1]

private def matmulBiasReluLeaf
    {σ : Type}
    {d : DType}
    (inputs : Args (Pair #[2, 3] #[3, 2]) (Leaf #[2]) (Tensor σ d))
  : Stage σ (Leaf #[2, 2] (Tensor σ d)) := do
  let bias : Tensor σ d #[2, 2] ← inputs.consts.leaf.broadcast #[2]
  pure ⟨← (← (← matmul inputs.params.first inputs.params.second) + bias).relu⟩

private def matmulBiasReluF16Inputs :
    Args (Pair #[2, 3] #[3, 2]) (Leaf #[2]) (Value Float16) :=
  { params := matmulF16Inputs, consts := ⟨⟨#[-1.0, 6.0], rfl⟩⟩ }

private def matmulTransposedLeaf
    {σ : Type}
    {d : DType}
    (inputs : Pair #[2, 3] #[3, 2] (Tensor σ d))
  : Stage σ (Leaf (Shape.swapAxes #[2, 2] 0 1) (Tensor σ d)) := do
  pure ⟨← (← matmul inputs.first inputs.second).swapAxes 0 1⟩

--
-- Gradients
--

private def solve
    {σ : Type}
    {d : DType}
    {P C : (Shape → Type) → Type}
    [PyTree P]
    [PyTree C]
    (f : {σ : Type} → P (Tensor σ d) → C (Tensor σ d) → Stage σ (Scalar σ d))
    (args : Args P C (Tensor σ d))
  : Stage σ (Solution P (Tensor σ d)) := do
  let (loss, grads) ← valueAndGrad f args.params args.consts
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
    {σ : Type}
    (m : Mlp (Tensor σ Int32))
    (y : Leaf #[2, 1] (Tensor σ Int32))
  : Stage σ (Scalar σ Int32) := do
  let bEnc : Tensor σ Int32 #[2, 2] ← m.bEnc.broadcast #[2]
  let enc ← (← (← matmul m.x m.wEnc) + bEnc).relu
  let proj ← matmul enc m.wProj
  let bOut : Tensor σ Int32 #[2, 1] ← m.bOut.broadcast #[2]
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
    {σ : Type}
    (params : Pair #[2] #[2] (Tensor σ Int32))
    (c : Leaf #[2] (Tensor σ Int32))
  : Stage σ (Scalar σ Int32) := do
  let x := params.first
  (← (← x * x) + (← x * c.leaf)).sum

private def sharedInputs : Args (Pair #[2] #[2]) (Leaf #[2]) (Value Int32) :=
  { params := ⟨⟨#[3, -2], rfl⟩, ⟨#[5, 5], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def shared : Option (Solution (Pair #[2] #[2]) fun _ => Array Int32) :=
  evalCpu (solve sharedLoss) sharedInputs

#guard shared.map (·.grads.first) == some #[7, -3]
#guard shared.map (·.grads.second) == some #[0, 0]

private def matmulLoss
    {σ : Type}
    {d : DType}
    (params : Pair #[1, 2] #[2, 2] (Tensor σ d))
    (c : Leaf #[1, 2] (Tensor σ d))
  : Stage σ (Scalar σ d) := do
  (← (← matmul params.first params.second) * c.leaf).sum

private def matmulLossInputs : Args (Pair #[1, 2] #[2, 2]) (Leaf #[1, 2]) (Value Float32) :=
  { params := ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def matmulLossF16Inputs : Args (Pair #[1, 2] #[2, 2]) (Leaf #[1, 2]) (Value Float16) :=
  { params := ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

private def matmulGrads : Option (Solution (Pair #[1, 2] #[2, 2]) fun _ => Array Float32) :=
  evalCpu (solve (d := Float32) matmulLoss) matmulLossInputs

#guard matmulGrads.map (·.grads.first) == some #[2.0, 3.5]
#guard matmulGrads.map (·.grads.second) == some #[1.5, 1.5, 2.0, 2.0]
#guard (evalCpu (solve (d := Float16) matmulLoss) matmulLossF16Inputs).map (·.grads.first) ==
  some #[2.0, 3.5]

private def emptyLoss
    {σ : Type}
    (x : Leaf #[3, 0] (Tensor σ Int32))
    (_ : Leaf #[] (Tensor σ Int32))
  : Stage σ (Scalar σ Int32) :=
  x.leaf.sum

private def emptyInputs : Args (Leaf #[3, 0]) (Leaf #[]) (Value Int32) :=
  { params := ⟨⟨#[], rfl⟩⟩, consts := ⟨⟨#[0], rfl⟩⟩ }

#guard (evalCpu (solve emptyLoss) emptyInputs).map
  (fun s => (s.loss, s.grads.leaf)) == some (#[0], #[])

/-- A comparison is flat wherever it is defined, so it passes no gradient to its operands. -/
private def maskedLoss
    {σ : Type}
    (params : Pair #[2] #[2] (Tensor σ Int32))
    (c : Leaf #[2] (Tensor σ Int32))
  : Stage σ (Scalar σ Int32) := do
  (← params.first * (← params.first.lt c.leaf)).sum

#guard (evalCpu (solve maskedLoss) sharedInputs).map (·.grads.first) == some #[0, 1]

/-- `grad` rejects a view that reads one buffer axis twice, such as a diagonal. -/
private def diagonalGrad :
    Except String
      (Term [] [.tensor .i32 #[2, 2]] [.tensor .i32 #[], .tensor .i32 #[2, 2]]) := do
  let loss ← stageTerm (inputs := [.tensor .i32 #[2, 2]]) (outputs := [.tensor .i32 #[]]) fun
    | .cons (x : Tensor _ Int32 #[2, 2]) .nil => do
      let diagonal : Tensor _ Int32 #[2] ← x.view ⟨⟨#[0, 0], rfl⟩⟩
      pure (.cons (← diagonal.sum) .nil)
  if total : loss.Total then grad loss total else throw "the loss loops"

#guard diagonalGrad.isOk == false

--
-- Optimizers
--

private structure Quadratic (F : Shape → Type) where
  weight : F #[2]
deriving PyTree

private def quadraticLoss
    {σ : Type}
    {d : DType}
    (params target : Quadratic (Tensor σ d))
  : Stage σ (Scalar σ d) :=
  sumSquaredError params.weight target.weight

private def quadraticInputs
    {α : Type}
    [OfScientific α]
    [Neg α]
    {State : (Shape → Type) → Type}
    (state : State (Value α))
  : StepInputs Quadratic Quadratic State (Value α) :=
  { params := ⟨⟨#[3.0, -1.0], rfl⟩⟩, state, batch := ⟨⟨#[1.0, 1.0], rfl⟩⟩ }

private def sgdStep
    {σ : Type}
    {d : DType}
    (rate : d.Host)
    (inputs : StepInputs Quadratic Quadratic NoState (Tensor σ d))
  : Stage σ (StepOutputs Quadratic NoState (Tensor σ d)) :=
  (sgd rate).step quadraticLoss inputs

private def momentumStep
    {σ : Type}
    {d : DType}
    (rate decay : d.Host)
    (inputs : StepInputs Quadratic Quadratic (MomentumState Quadratic) (Tensor σ d))
  : Stage σ (StepOutputs Quadratic (MomentumState Quadratic) (Tensor σ d)) :=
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

/-- `loop` as a while loop: replace the state by `body` of it while `cond` of it is nonzero. -/
private def loopWhile
    {σ : Type}
    {d : DType}
    {S : (Shape → Type) → Type}
    [PyTree S]
    (init : S (Tensor σ d))
    (cond : S (Tensor σ d) → Stage σ (Scalar σ d))
    (body : S (Tensor σ d) → Stage σ (S (Tensor σ d)))
  : Stage σ (S (Tensor σ d)) :=
  loop init fun again state => do branch (← cond state) (do again (← body state)) (pure state)

private structure Countdown (shape : Shape) (F : Shape → Type) where
  left : F #[]
  value : F shape
deriving PyTree

/-- `left` times `value`: zeros, with `value` added once for each unit of `left`. -/
private def addTimes
    {σ : Type}
    {d : DType}
    {shape : Shape}
    (inputs : Countdown shape (Tensor σ d))
  : Stage σ (Countdown shape (Tensor σ d)) := do
  let one ← Scalar.lit (d := d) Datatype.one
  let zeros ← fill (d := d) shape Datatype.zero
  loopWhile (S := Countdown shape) { left := inputs.left, value := zeros }
    (fun state => pure state.left)
    (fun state => do
      pure { left := ← state.left - one, value := ← state.value + inputs.value })

private def addTimesInputs
    {α : Type}
    [OfNat α 1]
    [OfNat α 2]
    [OfNat α 3]
    (left : α)
  : Countdown #[3] (Value α) :=
  ⟨⟨#[left], rfl⟩, ⟨#[1, 2, 3], rfl⟩⟩

#guard (evalCpu (d := Int32) addTimes (addTimesInputs 4)).map (·.value) == some #[4, 8, 12]
#guard (evalCpu (d := Int32) addTimes (addTimesInputs 0)).map (·.value) == some #[0, 0, 0]
#guard (evalCpu (d := Float16) addTimes (addTimesInputs 2)).map (·.value) == some #[2, 4, 6]

/-- `value` doubled once if `left` is nonzero: the one iteration sets `left` to zero. -/
private def doubleIfNonzero
    {σ : Type}
    {d : DType}
    (inputs : Countdown #[3] (Tensor σ d))
  : Stage σ (Countdown #[3] (Tensor σ d)) := do
  let zero ← Scalar.lit (d := d) Datatype.zero
  loopWhile inputs
    (fun state => pure state.left)
    (fun state => do pure { left := zero, value := ← state.value + state.value })

-- A loop goes on while its condition is nonzero, which `-0` is not and a NaN is.
#guard (evalCpu (d := Float32) doubleIfNonzero (addTimesInputs (-0.0))).map (·.value) ==
  some #[1, 2, 3]
#guard (evalCpu (d := Float32) doubleIfNonzero (addTimesInputs (0.0 / 0.0))).map (·.value) ==
  some #[2, 4, 6]
#guard (evalCpu (d := Float16) doubleIfNonzero (addTimesInputs (0.0 / 0.0))).map (·.value) ==
  some #[2, 4, 6]

private structure Tally (F : Shape → Type) where
  left : F #[]
  total : F #[]
deriving PyTree

/-- `first * second`, counted by a loop over `second` inside a loop over `first`. -/
private def countCells
    {σ : Type}
    (inputs : Pair #[] #[] (Tensor σ Int32))
  : Stage σ (Leaf #[] (Tensor σ Int32)) := do
  let one ← Scalar.lit (1 : Int32)
  let rows ← loopWhile (S := Tally) { left := inputs.first, total := ← Scalar.lit (0 : Int32) }
    (fun row => pure row.left)
    (fun row => do
      let cells ← loopWhile (S := Tally) { left := inputs.second, total := row.total }
        (fun cell => pure cell.left)
        (fun cell => do pure { left := ← cell.left - one, total := ← cell.total + one })
      pure { left := ← row.left - one, total := cells.total })
  pure ⟨rows.total⟩

private def cells (first second : Int32) : Pair #[] #[] (Value Int32) :=
  ⟨⟨#[first], rfl⟩, ⟨#[second], rfl⟩⟩

#guard (evalCpu countCells (cells 3 4)).map (·.leaf) == some #[12]
#guard (evalCpu countCells (cells 0 4)).map (·.leaf) == some #[0]
#guard (evalCpu countCells (cells 3 0)).map (·.leaf) == some #[0]

private structure Fibonacci (F : Shape → Type) where
  current : F #[]
  next : F #[]
  left : F #[]
deriving PyTree

/-- The Fibonacci number at `leaf`. Each iteration moves `next` to `current`, so no buffer
keeps its role from one iteration to the next. -/
private def fibonacci
    {σ : Type}
    (inputs : Leaf #[] (Tensor σ Int32))
  : Stage σ (Leaf #[] (Tensor σ Int32)) := do
  let one ← Scalar.lit (1 : Int32)
  let start : Fibonacci (Tensor σ Int32) :=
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
    (inputs : Countdown #[2, 2] (Tensor σ Int32))
  : Stage σ (Leaf #[2, 2] (Tensor σ Int32)) := do
  let one ← Scalar.lit (1 : Int32)
  let last ← loopWhile inputs
    (fun state => pure state.left)
    (fun state => do
      let flipped : Tensor σ Int32 #[2, 2] :=
        (by decide : Shape.swapAxes #[2, 2] 0 1 = #[2, 2]) ▸ (← state.value.swapAxes 0 1)
      pure { left := ← state.left - one, value := flipped })
  pure ⟨last.value⟩

private def transposeInputs (left : Int32) : Countdown #[2, 2] (Value Int32) :=
  ⟨⟨#[left], rfl⟩, ⟨#[1, 2, 3, 4], rfl⟩⟩

#guard (evalCpu transposeTimes (transposeInputs 3)).map (·.leaf) == some #[1, 3, 2, 4]
#guard (evalCpu transposeTimes (transposeInputs 2)).map (·.leaf) == some #[1, 2, 3, 4]

/--
Values from before a loop outlive it or every iteration of it, whatever buffers its own values
reuse: `limit` is read by the condition, `doubled` by the body, and `tripled` only afterwards.
-/
private def loopInvariants
    {σ : Type}
    (inputs : Countdown #[3] (Tensor σ Int32))
  : Stage σ (Leaf #[3] (Tensor σ Int32)) := do
  let one ← Scalar.lit (1 : Int32)
  let doubled ← inputs.value + inputs.value
  let tripled ← doubled + inputs.value
  let limit ← inputs.left + inputs.left
  let start : Countdown #[3] (Tensor σ Int32) :=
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
    (inputs : Countdown #[3] (Tensor σ Int32))
  : Stage σ (Leaf #[3] (Tensor σ Int32)) := do
  let one ← Scalar.lit (1 : Int32)
  let doubled ← inputs.value + inputs.value
  let rows ← loopWhile inputs
    (fun row => pure row.left)
    (fun row => do
      let shifted ← row.value + doubled
      let cells ← loopWhile (S := Countdown #[3]) { left := inputs.left, value := row.value }
        (fun cell => pure cell.left)
        (fun cell => do
          let sum ← cell.value + shifted
          pure { left := ← cell.left - one, value := ← sum + doubled })
      pure { left := ← row.left - one, value := ← cells.value - shifted })
  pure ⟨rows.value⟩

#guard (evalCpu nestedInvariants (addTimesInputs 2)).map (·.leaf) == some #[22, 44, 66]

private structure Twins (F : Shape → Type) where
  left : F #[]
  first : F #[3]
  second : F #[3]
deriving PyTree

/-- One value starts two variables of a loop's state, and one value is the next of both. -/
private def sharedState
    {σ : Type}
    (inputs : Countdown #[3] (Tensor σ Int32))
  : Stage σ (Pair #[3] #[3] (Tensor σ Int32)) := do
  let one ← Scalar.lit (1 : Int32)
  let start ← inputs.value + inputs.value
  let last ← loopWhile (S := Twins) { left := inputs.left, first := start, second := start }
    (fun twins => pure twins.left)
    (fun twins => do
      let sum ← twins.first + twins.second
      pure { left := ← twins.left - one, first := sum, second := sum })
  pure ⟨last.first, last.second⟩

#guard (evalCpu sharedState (addTimesInputs 3)).map (fun out => (out.first, out.second)) ==
  some (#[16, 32, 48], #[16, 32, 48])

private def twins (left : Int32) : Twins (Value Int32) :=
  ⟨⟨#[left], rfl⟩, ⟨#[1, 2, 3], rfl⟩, ⟨#[10, 20, 30], rfl⟩⟩

/-- Two loops in a row: the second starts from the first's state, and `sum` outlives both. -/
private def loopsInARow
    {σ : Type}
    (inputs : Twins (Tensor σ Int32))
  : Stage σ (Pair #[3] #[3] (Tensor σ Int32)) := do
  let one ← Scalar.lit (1 : Int32)
  let sum ← inputs.first + inputs.second
  let once ← loopWhile (S := Twins) { inputs with first := sum }
    (fun state => pure state.left)
    (fun state => do
      pure { state with left := ← state.left - one, first := ← state.first + state.second })
  let twice ← loopWhile (S := Twins)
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
    (inputs : Twins (Tensor σ Int32))
  : Stage σ (Twins (Tensor σ Int32)) := do
  let one ← Scalar.lit (1 : Int32)
  let doubled ← inputs.first + inputs.first
  let sevens ← fill (d := Int32) #[3] 7
  loopWhile inputs
    (fun state => pure state.left)
    (fun state => do pure { left := ← state.left - one, first := doubled, second := sevens })

#guard (evalCpu resetState (twins 2)).map (fun out => (out.first, out.second)) ==
  some (#[2, 4, 6], #[7, 7, 7])

private structure Counted (F : Shape → Type) where
  seen : F #[]
  count : F #[]
  value : F #[3]
deriving PyTree

/-- The condition is a comparison of what the body counted, and not a variable of the state. -/
private def countUntil
    {σ : Type}
    (inputs : Countdown #[3] (Tensor σ Int32))
  : Stage σ (Leaf #[3] (Tensor σ Int32)) := do
  let one ← Scalar.lit (1 : Int32)
  let zero ← Scalar.lit (0 : Int32)
  let last ← loopWhile (S := Counted) { seen := zero, count := zero, value := inputs.value }
    (fun state => do (← state.seen + one).lt inputs.left)
    (fun state => do
      let count ← state.count + one
      pure { seen := count, count, value := ← state.value + inputs.value })
  pure ⟨last.value⟩

#guard (evalCpu countUntil (addTimesInputs 3)).map (·.leaf) == some #[3, 6, 9]
#guard (evalCpu countUntil (addTimesInputs 0)).map (·.leaf) == some #[1, 2, 3]

private structure Rows (F : Shape → Type) where
  left : F #[]
  matrix : F #[3, 3]
  sums : F #[3]
deriving PyTree

/-- A reduction's kernel updates a variable of the state, and the next matrix views this one. -/
private def sumRows
    {σ : Type}
    (inputs : Rows (Tensor σ Int32))
  : Stage σ (Pair #[3] #[3, 3] (Tensor σ Int32)) := do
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

private def rows (left : Int32) : Rows (Value Int32) :=
  ⟨⟨#[left], rfl⟩, ⟨#[1, 2, 3, 4, 5, 6, 7, 8, 9], rfl⟩, ⟨#[1, 0, -1], rfl⟩⟩

#guard (evalCpu sumRows (rows 1)).map (fun out => (out.first, out.second)) ==
  some (#[7, 15, 23], #[2, 4, 6, 3, 5, 7, 4, 6, 8])

/-- A loop nothing reads is pruned like any other statement, even one that would never stop. -/
private def unusedEndlessLoop
    {σ : Type}
    (inputs : Pair #[2, 2] #[2] (Tensor σ Int32))
  : Stage σ (Leaf #[2, 2] (Tensor σ Int32)) := do
  let _ ← loopWhile (S := Leaf #[]) ⟨← Scalar.lit (1 : Int32)⟩ (fun state => pure state.leaf) pure
  pure ⟨← reluBias inputs⟩

#guard (evalCpu unusedEndlessLoop reluBiasInputs).map (·.leaf) == some #[0, 0, 1, 2]

/-- How many times `first` doubles before it reaches `second`: the loop leaves with the count. -/
private def doublingsBelow
    {σ : Type}
    (inputs : Pair #[] #[] (Tensor σ Int32))
  : Stage σ (Leaf #[] (Tensor σ Int32)) := do
  let one ← Scalar.lit (1 : Int32)
  let start : Countdown #[] (Tensor σ Int32) :=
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
    (inputs : Pair #[] #[] (Tensor σ Int32))
  : Stage σ (Leaf #[] (Tensor σ Int32)) := do
  let one ← Scalar.lit (1 : Int32)
  let start : Tally (Tensor σ Int32) := { left := inputs.first, total := ← Scalar.lit (0 : Int32) }
  loop start fun nextRow row => do
    branch row.left
      (loop (S := Tally) { left := inputs.second, total := row.total } fun nextCell cell => do
        branch cell.left
          (do nextCell { left := ← cell.left - one, total := ← cell.total + one })
          (do nextRow { left := ← row.left - one, total := cell.total }))
      (pure ⟨row.total⟩)

#guard (evalCpu countCellsByJumps (cells 3 4)).map (·.leaf) == some #[12]
#guard (evalCpu countCellsByJumps (cells 0 4)).map (·.leaf) == some #[0]
#guard (evalCpu countCellsByJumps (cells 3 0)).map (·.leaf) == some #[0]

/--
`value` added once for each unit of `left` from 3 up. Below 3 the body goes on early, from a
branch whose results nothing reads, which stays because it can jump.
-/
private def addTimesFromThree
    {σ : Type}
    (inputs : Countdown #[3] (Tensor σ Int32))
  : Stage σ (Countdown #[3] (Tensor σ Int32)) := do
  let one ← Scalar.lit (1 : Int32)
  let three ← Scalar.lit (3 : Int32)
  let zeros ← fill (d := Int32) #[3] 0
  loop (S := Countdown #[3]) { left := inputs.left, value := zeros } fun again state => do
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

/-- The square of `second` where `first` is nonzero, and its double where it is zero. -/
private def squareOrDouble
    {σ : Type}
    {d : DType}
    (inputs : Pair #[] #[3] (Tensor σ d))
  : Stage σ (Leaf #[3] (Tensor σ d)) :=
  branch inputs.first
    (do pure ⟨← inputs.second * inputs.second⟩)
    (do pure ⟨← inputs.second + inputs.second⟩)

private def flagged (flag : Int32) : Pair #[] #[3] (Value Int32) :=
  ⟨⟨#[flag], rfl⟩, ⟨#[1, 2, 3], rfl⟩⟩

#guard (evalCpu squareOrDouble (flagged 1)).map (·.leaf) == some #[1, 4, 9]
#guard (evalCpu squareOrDouble (flagged 0)).map (·.leaf) == some #[2, 4, 6]
-- A branch is total: it runs one arm once.
#guard match stageFn (d := Int32) (O := Leaf #[3]) squareOrDouble with
  | .ok term => decide term.Total
  | .error _ => false

/--
`c` times the sum of squares of `w` where `flag` is nonzero, and `c * (c + c)` where it is zero:
only the first arm reads `w`, so its gradient is zero after the second.
-/
private def branchLoss
    {σ : Type}
    (params : Leaf #[3] (Tensor σ Int32))
    (consts : Pair #[] #[] (Tensor σ Int32))
  : Stage σ (Scalar σ Int32) := do
  let c := consts.second
  let out : Leaf #[] (Tensor σ Int32) ← branch consts.first
    (do pure ⟨← (← params.leaf * params.leaf).sum⟩)
    (do pure ⟨← c + c⟩)
  out.leaf * c

private def branchLossArgs (flag : Int32) : Args (Leaf #[3]) (Pair #[] #[]) (Value Int32) :=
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
    (x times : Leaf #[] (Tensor σ Int32))
  : Stage σ (Scalar σ Int32) := do
  let one ← Scalar.lit (1 : Int32)
  let last ← loopWhile (S := Countdown #[]) { left := times.leaf, value := x.leaf }
    (fun state => pure state.left)
    (fun state => do
      pure { left := ← state.left - one, value := ← state.value + state.value })
  pure last.value

/-- A function that loops stages, and its term is not total. -/
private def doubleTimesTerm
  : Except String (Term [] [.tensor .i32 #[], .tensor .i32 #[]] [.tensor .i32 #[]]) :=
  stageTerm fun
    | .cons x (.cons times .nil) => do pure (.cons (← doubleTimes ⟨x⟩ ⟨times⟩) .nil)

#guard match doubleTimesTerm with
  | .ok term => !decide term.Total
  | .error _ => false

private def mentions (message part : String) : Bool :=
  (message.splitOn part).length > 1

/-- `grad` takes a total term, so a loss that depends on a loop fails, and says why. -/
private def loopedLossError : Option String :=
  match Program.stage (d := Int32) (solve doubleTimes) with
  | .ok _ => none
  | .error message => some message

#guard loopedLossError.any fun message => mentions message "grad" && mentions message "loop"

/-- A loop the loss does not depend on is pruned before the loss has to be total. -/
private def unusedLoopLoss
    {σ : Type}
    (x times : Leaf #[] (Tensor σ Int32))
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
    (rate decay : d.Host)
    (inputs : TrainInputs Quadratic Quadratic (MomentumState Quadratic) (Tensor σ d))
  : Stage σ (StepOutputs Quadratic (MomentumState Quadratic) (Tensor σ d)) :=
  (momentum rate decay).train quadraticLoss inputs

private def momentumTrainInputs
    {α : Type}
    [OfScientific α]
    [Neg α]
    (steps : α)
  : TrainInputs Quadratic Quadratic (MomentumState Quadratic) (Value α) :=
  let start := quadraticInputs { velocity := ⟨⟨#[2.0, 0.0], rfl⟩⟩ }
  { params := start.params, state := start.state, batch := start.batch, steps := ⟨#[steps], rfl⟩ }

private abbrev Trained := Array Float32 × Array Float32 × Array Float32

private def trained
    (out : StepOutputs Quadratic (MomentumState Quadratic) (Value Float32))
  : Trained :=
  (out.loss.toArray, out.params.weight.toArray, out.state.velocity.weight.toArray)

/-- `steps` momentum steps, each a run of the one-step program on the outputs of the last. -/
private def trainedByRuns (steps : Nat) : Option Trained :=
  let result : Except String Trained := do
    let program ← Program.stage (momentumStep (0.25 : Float32) 0.5)
    let start := momentumTrainInputs (0 : Float32)
    let first : StepOutputs Quadratic (MomentumState Quadratic) (Value Float32) :=
      { loss := ⟨#[0], rfl⟩, params := start.params, state := start.state }
    let last ← (List.range steps).foldlM (init := first) fun now _ =>
      Interp.run program { params := now.params, state := now.state, batch := start.batch }
    pure (trained last)
  result.toOption

/-- `steps` momentum steps as one run of the program that loops. -/
private def trainedByLoop (steps : Float32) : Option Trained :=
  let result : Except String Trained := do
    let program ← Program.stage (momentumTrain (0.25 : Float32) 0.5)
    pure (trained (← Interp.run program.fuse (momentumTrainInputs steps)))
  result.toOption

#guard trainedByLoop 0 == trainedByRuns 0
#guard trainedByLoop 1 == trainedByRuns 1
#guard trainedByLoop 5 == trainedByRuns 5
#guard (trainedByLoop 1).map (·.2.1) == some #[1.75, 0.0]

private def mlpTrain
    {σ : Type}
    (inputs : TrainInputs Mlp (Leaf #[2, 1]) NoState (Tensor σ Int32))
  : Stage σ (StepOutputs Mlp NoState (Tensor σ Int32)) :=
  (sgd (1 : Int32)).train mlpLoss inputs

private def mlpTrainInputs (steps : Int32) : TrainInputs Mlp (Leaf #[2, 1]) NoState (Value Int32) :=
  { params := mlpInputs.params, state := {}, batch := mlpInputs.consts, steps := ⟨#[steps], rfl⟩ }

--
-- WebGPU differential tests against `Interp`
--

/-- The buffers an op of `plan` writes although the host fills them: there should be none. -/
private def hostFilledWrites (plan : Plan) : Array BufferId :=
  let hostFilled := plan.inputs ++ plan.buffers.zipIdx.filterMap fun (buffer, id) =>
    buffer.init.map fun _ => id
  let written := plan.ops.filterMap fun
    | .dispatch _ bindings _ => bindings[0]?
    | .copy _ dst => some dst
    | _ => none
  written.filter hostFilled.contains

private def checkGpuMatchesCpu
    {d : DType}
    [WgslScalar d.Host]
    [BEq d.Host]
    [ToString d.Host]
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (device : Device)
    (label : String)
    (f : {σ : Type} → I (Tensor σ d) → Stage σ (O (Tensor σ d)))
    (batches : List (I (Value d.Host)))
  : IO Unit := do
  let program ← IO.ofExcept (Program.stage f)
  let fused := program.fuse
  for staged in [program, fused] do
    let overwritten := hostFilledWrites (← IO.ofExcept (Plan.ofProgram staged))
    unless overwritten.isEmpty do
      throw (.userError s!"{label}: ops write buffers {overwritten}, which the host filled")
  let execUnfused ← compile device program
  let execFused ← compile device fused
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

private def checkFusionCounts : IO Unit := do
  -- matmul + bias + relu: 3 inputs + 1 fused matmul-bias-relu step = 4 steps total.
  let prog ← IO.ofExcept (Program.stage (d := Int32) (O := Leaf #[2, 2])
    fun (args : Args Mlp (Leaf #[2, 1]) (Tensor _ Int32)) => do
      let bEnc : Tensor _ Int32 #[2, 2] ← args.params.bEnc.broadcast #[2]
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

/--
What static reuse gives a training loop: an iteration copies no buffer, and the plan has fewer
buffers than the program has steps.
-/
private def checkLoopReuse : IO Unit := do
  let staged ← IO.ofExcept (Program.stage (momentumTrain (0.25 : Float32) 0.5))
  for (label, program) in [("staged", staged), ("fused", staged.fuse)] do
    let plan ← IO.ofExcept (Plan.ofProgram program)
    let some test := plan.ops.findIdx? (· matches .jumpIfZero ..)
      | throw (.userError s!"{label} training loop: no condition")
    let some back := plan.ops.findIdx? fun
        | .jump target => target ≤ test
        | _ => false
      | throw (.userError s!"{label} training loop: no jump back")
    let iteration := plan.ops.extract test back
    if iteration.any (· matches .copy ..) then
      throw (.userError s!"{label} training loop: an iteration copies a buffer")
    unless plan.buffers.size < program.steps.size do
      throw (.userError
        s!"{label} training loop: {plan.buffers.size} buffers for {program.steps.size} steps")
    IO.println (s!"Reuse: {label} training loop has {plan.buffers.size} buffers for " ++
      s!"{program.steps.size} steps, and {iteration.size - 1} dispatches and no copy an iteration")

private def checkLoopSuite (device : Device) : IO Unit := do
  checkGpuMatchesCpu (d := Int32) device "addTimesInt32" addTimes
    [addTimesInputs 4, addTimesInputs 0, addTimesInputs 1]
  checkGpuMatchesCpu (d := UInt32) device "addTimesUInt32" addTimes
    [addTimesInputs 3, addTimesInputs 0]
  checkGpuMatchesCpu (d := Float32) device "addTimesFloat32" addTimes [addTimesInputs 3]
  checkGpuMatchesCpu (d := Float16) device "addTimesFloat16" addTimes [addTimesInputs 3]
  checkGpuMatchesCpu (d := Float32) device "nonzeroFloat32" doubleIfNonzero
    [addTimesInputs (-0.0), addTimesInputs (0.0 / 0.0), addTimesInputs 0.5]
  checkGpuMatchesCpu (d := Float16) device "nonzeroFloat16" doubleIfNonzero
    [addTimesInputs (-0.0), addTimesInputs (0.0 / 0.0), addTimesInputs 0.5]
  checkGpuMatchesCpu (d := Int32) device "nestedLoops" countCells
    [cells 3 4, cells 0 4, cells 3 0, cells 5 5]
  checkGpuMatchesCpu (d := Int32) device "fibonacci" fibonacci
    [⟨⟨#[10], rfl⟩⟩, ⟨⟨#[0], rfl⟩⟩, ⟨⟨#[1], rfl⟩⟩]
  checkGpuMatchesCpu (d := Int32) device "transposeTimes" transposeTimes
    [transposeInputs 3, transposeInputs 2, transposeInputs 0]
  checkGpuMatchesCpu (d := Int32) device "loopInvariants" loopInvariants
    [addTimesInputs 2, addTimesInputs 0, addTimesInputs 5]
  checkGpuMatchesCpu (d := Int32) device "nestedInvariants" nestedInvariants
    [addTimesInputs 2, addTimesInputs 0, addTimesInputs 4]
  checkGpuMatchesCpu (d := Int32) device "sharedState" sharedState
    [addTimesInputs 3, addTimesInputs 0]
  checkGpuMatchesCpu (d := Int32) device "loopsInARow" loopsInARow [twins 1, twins 0, twins 4]
  checkGpuMatchesCpu (d := Int32) device "resetState" resetState [twins 2, twins 0]
  checkGpuMatchesCpu (d := Int32) device "countUntil" countUntil
    [addTimesInputs 3, addTimesInputs 0, addTimesInputs 1]
  checkGpuMatchesCpu (d := Int32) device "sumRows" sumRows [rows 1, rows 0, rows 4]
  checkGpuMatchesCpu (d := Int32) device "unusedEndlessLoop" unusedEndlessLoop [reluBiasInputs]
  checkGpuMatchesCpu (d := Int32) device "doublingsBelow" doublingsBelow
    [cells 1 10, cells 10 10, cells 3 1000]
  checkGpuMatchesCpu (d := Int32) device "countCellsByJumps" countCellsByJumps
    [cells 3 4, cells 0 4, cells 3 0]
  checkGpuMatchesCpu (d := Int32) device "addTimesFromThree" addTimesFromThree
    [addTimesInputs 5, addTimesInputs 2, addTimesInputs 0]
  checkGpuMatchesCpu (d := Int32) device "squareOrDouble" squareOrDouble [flagged 1, flagged 0]
  checkGpuMatchesCpu (d := Float32) device "squareOrDoubleFloat32" squareOrDouble
    [⟨⟨#[-0.0], rfl⟩, ⟨#[1, 2, 3], rfl⟩⟩, ⟨⟨#[0.0 / 0.0], rfl⟩, ⟨#[1, 2, 3], rfl⟩⟩]
  checkGpuMatchesCpu (d := Int32) device "branchLoss" (solve branchLoss)
    [branchLossArgs 1, branchLossArgs 0]
  -- One loaded program takes any number of steps: the count is an input.
  checkGpuMatchesCpu (d := Float32) device "momentumTrain" (momentumTrain 0.25 0.5)
    [momentumTrainInputs 0, momentumTrainInputs 1, momentumTrainInputs 5]
  checkGpuMatchesCpu (d := Float16) device "momentumTrainFloat16" (momentumTrain 0.25 0.5)
    [momentumTrainInputs 2]
  checkGpuMatchesCpu (d := Int32) device "mlpTrain" mlpTrain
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
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (device : Device)
    (label : String)
    (tol : Float)
    (f : {σ : Type} → I (Tensor σ Float32) → Stage σ (O (Tensor σ Float32)))
    (inputs : I (Value Float32))
  : IO Unit := do
  let program ← IO.ofExcept (Program.stage f)
  let fused := program.fuse
  let execFused ← compile device fused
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
    {σ : Type}
    {d : DType}
    {m k n : Nat}
    (inputs : Args (Pair #[m, k] #[k, n]) (Leaf #[n]) (Tensor σ d))
  : Stage σ (Leaf #[m, n] (Tensor σ d)) := do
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
    (inputs : Pair #[k, m] #[n, k] (Tensor σ d))
  : Stage σ (Leaf #[m, n] (Tensor σ d)) := do
  -- Exercises col-major A^T @ B^T tile loads on both operands.
  let aT : Tensor σ d #[m, k] := swapAxes2D k m ▸ (← inputs.first.swapAxes 0 1)
  let bT : Tensor σ d #[k, n] := swapAxes2D n k ▸ (← inputs.second.swapAxes 0 1)
  pure ⟨← matmul aT bT⟩

private def bmatmul4D
    {σ : Type}
    {d : DType}
    {b0 b1 m k n : Nat}
    (inputs : Pair (#[b0, b1] ++ #[m, k]) (#[b0, b1] ++ #[k, n]) (Tensor σ d))
  : Stage σ (Leaf (#[b0, b1] ++ #[m, n]) (Tensor σ d)) := do
  pure ⟨← bmatmul (batch := #[b0, b1]) inputs.first inputs.second⟩

private def broadcastBatchMatmul
    {σ : Type}
    {d : DType}
    {b m k n : Nat}
    (inputs : Pair (#[b] ++ #[m, k]) #[k, n] (Tensor σ d))
  : Stage σ (Leaf (#[b] ++ #[m, n]) (Tensor σ d)) := do
  let wBcast : Tensor σ d (#[b] ++ #[k, n]) ← inputs.second.broadcast #[b]
  pure ⟨← bmatmul (batch := #[b]) inputs.first wBcast⟩

private def aliasedMatmul
    {σ : Type}
    {d : DType}
    {n : Nat}
    (x : Leaf #[n, n] (Tensor σ d))
  : Stage σ (Leaf #[n, n] (Tensor σ d)) := do
  pure ⟨← matmul x.leaf x.leaf⟩

private def mediumMatmulLoss
    {σ : Type}
    (params : Pair #[19, 23] #[23, 17] (Tensor σ Int32))
    (c : Leaf #[19, 17] (Tensor σ Int32))
  : Stage σ (Scalar σ Int32) := do
  (← (← matmul params.first params.second) * c.leaf).sum

private def middleAxisReduce
    {σ : Type}
    (x : Leaf #[5, 11, 7] (Tensor σ Int32))
  : Stage σ (Leaf (Shape.eraseAxis #[7, 11, 5] 1) (Tensor σ Int32)) := do
  let swapped : Tensor σ Int32 #[7, 11, 5] :=
    (by decide : Shape.swapAxes #[5, 11, 7] 0 2 = #[7, 11, 5]) ▸ (← x.leaf.swapAxes 0 2)
  pure ⟨← swapped.reduce .add 1⟩

private def reluLeaf
    {σ : Type}
    {shape : Shape}
    (x : Leaf shape (Tensor σ Int32))
  : Stage σ (Leaf shape (Tensor σ Int32)) := do
  pure ⟨← x.leaf.relu⟩

private def checkFloat16Suite (device : Device) : IO Unit := do
  checkGpuMatchesCpu (d := Float16) device "lessThanFloat16" lessThan [elemF16Inputs]
  checkGpuMatchesCpu (d := Float16) device "matmulFloat16" matmulLeaf [matmulF16Inputs]
  checkGpuMatchesCpu (d := Float16) device "elemFloat16" elemSuite [elemF16Inputs]
  checkGpuMatchesCpu (d := Float16) device "matmulBiasReluFloat16" matmulBiasReluLeaf
    [matmulBiasReluF16Inputs]
  checkGpuMatchesCpu (d := Float16) device "matmulTransposedFloat16" matmulTransposedLeaf
    [matmulF16Inputs]
  checkGpuMatchesCpu (d := Float16) device "matmulGradFloat16" (solve matmulLoss)
    [matmulLossF16Inputs]
  checkGpuMatchesCpu (d := Float16) device "sgdStepFloat16" (sgdStep 0.25) [quadraticInputs {}]
  checkGpuMatchesCpu (d := Float16) device "momentumStepFloat16" (momentumStep 0.25 0.5)
    [quadraticInputs { velocity := ⟨⟨#[2.0, 0.0], rfl⟩⟩ }]

private def checkMatmulSuite (device : Device) : IO Unit := do
  -- Matmuls with odd sizes, transposes, 4D and broadcast batches, aliasing, fused epilogues
  -- and backward passes.
  checkGpuMatchesCpu (d := Int32) device "matmulSmall16x16NonMult"
    (matmulLeaf (m := 13) (k := 19) (n := 11))
    [⟨detInt32 #[13, 19] 1, detInt32 #[19, 11] 2⟩]
  checkGpuMatchesCpu (d := Int32) device "matmulMnistOutBiasRelu"
    (matmulBiasReluShape (m := 32) (k := 64) (n := 10))
    [{ params := ⟨detInt32 #[32, 64] 3, detInt32 #[64, 10] 4⟩, consts := ⟨detInt32 #[10] 5⟩ }]
  checkGpuMatchesCpu (d := Int32) device "matmulMedium32x32NonMult"
    (matmulLeaf (m := 45) (k := 37) (n := 51))
    [⟨detInt32 #[45, 37] 6, detInt32 #[37, 51] 7⟩]
  checkGpuMatchesCpu (d := Int32) device "matmulLarge64x64NonMultInt32"
    (matmulLeaf (m := 70) (k := 49) (n := 67))
    [⟨detInt32 #[70, 49] 8, detInt32 #[49, 67] 9⟩]
  checkGpuFloat32Close device "matmulLarge64x64NonMultF32" 1e-4
    (matmulLeaf (m := 70) (k := 49) (n := 67))
    ⟨detFloat32 #[70, 49] 8, detFloat32 #[49, 67] 9⟩
  checkGpuFloat32Close device "matmulMnistHiddenF32BiasRelu" 1e-4
    (matmulBiasReluShape (m := 32) (k := 196) (n := 64))
    { params := ⟨detFloat32 #[32, 196] 10, detFloat32 #[196, 64] 11⟩
      consts := ⟨detFloat32 #[64] 12⟩ }
  checkGpuMatchesCpu (d := Int32) device "matmulTransposedATBT"
    (transposedMatmuls (m := 21) (k := 35) (n := 19))
    [⟨detInt32 #[35, 21] 13, detInt32 #[19, 35] 14⟩]
  checkGpuMatchesCpu (d := Int32) device "matmul4DBatched"
    (bmatmul4D (b0 := 2) (b1 := 3) (m := 19) (k := 25) (n := 17))
    [⟨detInt32 (#[2, 3] ++ #[19, 25]) 15, detInt32 (#[2, 3] ++ #[25, 17]) 16⟩]
  checkGpuMatchesCpu (d := Int32) device "matmulBroadcastBatch"
    (broadcastBatchMatmul (b := 3) (m := 17) (k := 21) (n := 13))
    [⟨detInt32 (#[3] ++ #[17, 21]) 17, detInt32 #[21, 13] 18⟩]
  checkGpuMatchesCpu (d := Int32) device "matmulAliased" (aliasedMatmul (n := 23))
    [⟨detInt32 #[23, 23] 19⟩]
  checkGpuMatchesCpu (d := Int32) device "matmulBackwardGradNonMult" (solve mediumMatmulLoss)
    [{ params := ⟨detInt32 #[19, 23] 20, detInt32 #[23, 17] 21⟩
       consts := ⟨detInt32 #[19, 17] 22⟩ }]
  checkGpuMatchesCpu (d := Int32) device "hoistedMiddleAxisReduce" middleAxisReduce
    [⟨detInt32 #[5, 11, 7] 23⟩]

def main : IO Unit := do
  let device ← Device.create
  IO.println s!"WebGPU device: {← device.name}"
  checkFusionCounts
  -- Exercise repeated dispatch of the same compiled graph on different inputs.
  let reluBiasInputs2 : Pair #[2, 2] #[2] (Value Int32) :=
    ⟨⟨#[-5, 4, 0, -1], rfl⟩, ⟨#[10, -2], rfl⟩⟩
  checkGpuMatchesCpu (d := Int32) device "reluBias" reluBiasLeaf [reluBiasInputs, reluBiasInputs2]
  checkGpuMatchesCpu (d := Int32) device "reluBiasTransposed" reluBiasTransposedLeaf
    [reluBiasInputs, reluBiasInputs2]
  checkGpuMatchesCpu (d := Int32) device "unusedFailingMax" unusedFailingMax [reluBiasInputs]
  checkGpuMatchesCpu (d := Int32) device "unusedMixedDType" unusedMixedDType [reluBiasInputs]
  checkGpuMatchesCpu (d := Int32) device "matmulInt32" matmulLeaf [matmulIntInputs]
  checkGpuMatchesCpu (d := Float32) device "matmulFloat32" matmulLeaf [matmulF32Inputs]
  checkGpuMatchesCpu (d := Int32) device "lessThanInt32" lessThan [lessThanInputs]
  checkGpuMatchesCpu (d := UInt32) device "lessThanUInt32" lessThan [lessThanInputs]
  checkGpuMatchesCpu (d := Float32) device "lessThanFloat32" lessThan [lessThanInputs]
  checkFloat16Suite device
  checkGpuMatchesCpu (d := Int32) device "bmatmulInt32" bmatmulLeaf [bmatmulIntInputs]
  checkGpuMatchesCpu (d := Int32) device "mlpGrad" (solve mlpLoss) [mlpInputs]
  checkGpuMatchesCpu (d := Int32) device "sharedGrad" (solve sharedLoss) [sharedInputs]
  checkGpuMatchesCpu (d := Float32) device "matmulGrad" (solve matmulLoss) [matmulLossInputs]
  checkGpuMatchesCpu (d := Int32) device "emptyGrad" (solve emptyLoss) [emptyInputs]
  checkGpuMatchesCpu (d := Float32) device "sgdStep" (sgdStep 0.25) [quadraticInputs {}]
  -- Two consecutive momentum steps reusing one compiled graph.
  let mProgram ← IO.ofExcept (Program.stage (momentumStep (0.25 : Float32) 0.5))
  let mExec ← compile device mProgram
  let mIn1 : StepInputs Quadratic Quadratic (MomentumState Quadratic) (Value Float32) :=
    quadraticInputs { velocity := ⟨⟨#[2, 0], rfl⟩⟩ }
  let mCpu1 ← IO.ofExcept (Interp.run mProgram mIn1)
  let mGpu1 ← mExec.run mIn1
  let mIn2 : StepInputs Quadratic Quadratic (MomentumState Quadratic) (Value Float32) :=
    { params := mGpu1.params, state := mGpu1.state, batch := mIn1.batch }
  let mCpu2 ← IO.ofExcept (Interp.run mProgram mIn2)
  let mGpu2 ← mExec.run mIn2
  unless mGpu1.params.weight.toArray == mCpu1.params.weight.toArray &&
         mGpu2.params.weight.toArray == mCpu2.params.weight.toArray do
    throw (.userError "multi-step momentum reuse mismatch")
  checkMatmulSuite device
  checkLoopReuse
  checkLoopSuite device
  -- More elements than one dispatch dimension of 64-wide workgroups covers.
  checkGpuMatchesCpu (d := Int32) device "flatDispatchSpill" reluLeaf
    [⟨detInt32 #[65535 * 64 + 1000] 24⟩]
  IO.println "All WebGPU differential tests passed!"

import Glean.Lower.IR
import Glean.Tensor.Stage

namespace Glean.Lower

open Glean.Tensor

--
-- Structural lowering from first-order `Term` to `Program`
--

/-- The view that holds each variable in scope. -/
private abbrev LowerEnv : List Ty → Type :=
  HList fun ty => View ty.shape

private abbrev LowerM (d : DType) (I : (Shape → Type) → Type) [PyTree I] :=
  StateT (Array (Step (PyTree.Pos I) d.Host)) (Except String)

private def emitLowerStep
    {d : DType}
    {I : (Shape → Type) → Type}
    [PyTree I]
    {shape : Shape}
    (op : LowerOp (PyTree.Pos I) d.Host shape)
  : LowerM d I (View shape) :=
  modifyGet fun steps =>
    let bufId := steps.size
    (View.mkOfAxes bufId (.id shape), steps.push (mkStep op))

private def uniformViews
    {ty : Ty}
  : (k : Nat) → LowerEnv (List.replicate k ty) → List (View ty.shape)
  | 0, .nil => []
  | k + 1, .cons view rest => view :: uniformViews k rest

/--
The inputs have the program's dtype and every primitive keeps its operands' dtype, so a literal is
the only place another dtype can enter.
-/
private def lowerPrim
    {d : DType}
    {I : (Shape → Type) → Type}
    [PyTree I]
  : {args : List Ty} → {res : Ty} → Prim args res → LowerEnv args → LowerM d I (View res.shape)
  | _, _, .literal (d := found) value, .nil =>
    if h : found = d then
      emitLowerStep (.literal (h ▸ value))
    else
      throw s!"lowerTerm: mixed dtype literal ({repr found} != {repr d})"
  | _, _, .view axes, .cons view .nil => pure (View.compose axes view)
  | _, _, .op (shape := shape) (k := k) operator, operands =>
    let loads : Array (ScalarOp d.Host shape) := (uniformViews k operands).toArray.map .load
    emitLowerStep (.elementwise (loads.push (.op operator fun i => i.val)))
  | _, _, .reduce (shape := inputShape) operator axis, .cons view .nil =>
    let inputStrides := (Accessor.contiguous inputShape).pitch
    let axisDim := inputShape[axis]
    let innerStride := inputShape.tailNumel (axis.val + 1)
    emitLowerStep
      (.reduce #[.load view] operator axis inputStrides axisDim innerStride #[.reduced])

private def lowerBody
    {d : DType}
    {I : (Shape → Type) → Type}
    [PyTree I]
    {Γ : List Ty}
    {tys : List Ty}
    (env : LowerEnv Γ)
  : Term Γ tys → LowerM d I (LowerEnv tys)
  | .results vars => pure (vars.map (env.get ·))
  | .let_ p operands body => do
    let view ← lowerPrim p (operands.map (env.get ·))
    lowerBody (.cons view env) body

--
-- Unused-input compaction and the lowering entry points
--

private def pruneProgram
    {DType : Type}
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (steps : Array (Step (PyTree.Pos I) DType))
    (outputs : O View)
  : Program DType I O :=
  let roots := PyTree.toList (fun _ v => v.buffer) outputs
  let mark (marked : Array Bool) (b : BufferId) := marked.set! b true
  let demand := steps.zipIdx.foldr (init := roots.foldl mark (Array.replicate steps.size false))
    fun (step, id) marked =>
      if marked[id]! then step.op.loadBuffers.foldl mark marked else marked
  let init : Array (Step (PyTree.Pos I) DType) × Array BufferId := (#[], #[])
  let (compacted, remap) := steps.zipIdx.foldl (init := init) fun (acc, remap) (step, id) =>
    if demand[id]! then
      let remappedOp := step.op.remapBuffers fun b => remap[b]!
      let newStep : Step (PyTree.Pos I) DType := { step with op := remappedOp }
      (acc.push newStep, remap.push acc.size)
    else
      (acc, remap.push 0)
  let newOutputs := PyTree.map (fun _ v => v.remapBuffer fun b => remap[b]!) outputs
  { steps := compacted, outputs := newOutputs }

/-- Lower a closed first-order tensor `Term` into a pruned, densely indexed `Program`. -/
def Program.lowerTerm
    {d : DType}
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (term : Term (PyTree.tys d I) (PyTree.tys d O))
  : Except String (Program d.Host I O) := do
  let build : LowerM d I (O View) := do
    let inputs : I View ← PyTree.generateM fun _ pos => emitLowerStep (.input pos)
    let inputEnv : LowerEnv (PyTree.tys d I) ← MonadExcept.ofExcept (PyTree.toHList inputs)
    let outputs ← lowerBody inputEnv term
    MonadExcept.ofExcept (PyTree.ofHList outputs)
  let (outputs, steps) ← build.run #[]
  pure (pruneProgram steps outputs)

/-- Stage `f` over input pytree `I`, elaborate to `Term`, and lower into a `Program`. -/
def Program.stage
    {d : DType}
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (f : I (Tensor d) → Stage (O (Tensor d)))
  : Except String (Program d.Host I O) := do
  let term ← stageFn f
  Program.lowerTerm term

end Glean.Lower

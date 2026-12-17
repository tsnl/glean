import Glean.Lower.IR
import Glean.Tensor.Stage

namespace Glean.Lower

open Glean.Tensor

--
-- Structural lowering from first-order `Term` to `Program`
--

mutual
  private inductive LowerVal (d : DType) : Ty → Type where
    | tensor {shape : Shape} (view : View shape) : LowerVal d (.tensor d shape)
    | tuple {ts : List Ty} (elems : LowerEnv d ts) : LowerVal d (.tuple ts)

  private inductive LowerEnv (d : DType) : List Ty → Type where
    | nil : LowerEnv d []
    | cons {t : Ty} {ts : List Ty} (head : LowerVal d t) (tail : LowerEnv d ts)
      : LowerEnv d (t :: ts)
end

private def lookupLowerEnv
    {d : DType}
    {Γ : List Ty}
    {ty : Ty}
  : Member ty Γ → LowerEnv d Γ → LowerVal d ty
  | .head, .cons v _ => v
  | .tail m, .cons _ rest => lookupLowerEnv m rest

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
    {d : DType}
    {shape : Shape}
  : (k : Nat) → LowerEnv d (List.replicate k (.tensor d shape)) → Vector (View shape) k
  | 0, .nil => ⟨#[], rfl⟩
  | k + 1, .cons (.tensor v) rest =>
    let tail := uniformViews k rest
    ⟨#[v] ++ tail.toArray, by simp [tail.size_toArray]; omega⟩

private def lowerPrim
    {d : DType}
    {I : (Shape → Type) → Type}
    [PyTree I]
  : {args : List Ty} → {res : Ty} → Prim args res → LowerEnv d args → LowerM d I (LowerVal d res)
  | _, _, .literal (d := d') value, .nil =>
    if h : d' = d then do
      let v ← emitLowerStep (.literal (h ▸ value))
      pure (h ▸ LowerVal.tensor v)
    else
      throw s!"lowerTerm: mixed dtype literal ({repr d'} != {repr d})"
  | _, _, .view (d := d') axes, .cons arg .nil =>
    if h : d' = d then
      match h ▸ arg with
      | .tensor v => pure (h ▸ LowerVal.tensor (View.compose axes v))
    else
      throw s!"lowerTerm: mixed dtype view ({repr d'} != {repr d})"
  | _, _, @Prim.op d' shape k operator, argEnv =>
    if h : d' = d then do
      let views := uniformViews k (h ▸ argEnv)
      let loads : Array (ScalarOp d.Host shape) := Array.ofFn fun i : Fin k => .load views[i]
      let outView ← emitLowerStep (.elementwise (loads.push (.op operator fun i => i.val)))
      pure (h ▸ LowerVal.tensor outView)
    else
      throw s!"lowerTerm: mixed dtype op ({repr d'} != {repr d})"
  | _, _, @Prim.reduce d' inputShape operator axis, .cons arg .nil =>
    if h : d' = d then
      match h ▸ arg with
      | .tensor v => do
        let inputStrides := (Accessor.contiguous inputShape).pitch
        let axisDim := inputShape[axis]
        let innerStride := inputShape.tailNumel (axis.val + 1)
        let outView ← emitLowerStep
          (.reduce #[.load v] operator axis inputStrides axisDim innerStride #[.reduced])
        pure (h ▸ LowerVal.tensor outView)
    else
      throw s!"lowerTerm: mixed dtype reduce ({repr d'} != {repr d})"

mutual
  private def lowerExpr
      {d : DType}
      {I : (Shape → Type) → Type}
      [PyTree I]
      {Γ : List Ty}
      {ty : Ty}
      (env : LowerEnv d Γ)
    : Term Γ ty → LowerM d I (LowerVal d ty)
    | .var idx => pure (lookupLowerEnv idx env)
    | .prim p operands => do lowerPrim p (← lowerExprs env operands)
    | .tuple elems => do pure (.tuple (← lowerExprs env elems))
    | .proj src idx => do
      match ← lowerExpr env src with
      | .tuple elems => pure (lookupLowerEnv idx elems)
    | .let_ rhs body => do
      let v ← lowerExpr env rhs
      lowerExpr (.cons v env) body

  private def lowerExprs
      {d : DType}
      {I : (Shape → Type) → Type}
      [PyTree I]
      {Γ : List Ty}
      {ts : List Ty}
      (env : LowerEnv d Γ)
    : Terms Γ ts → LowerM d I (LowerEnv d ts)
    | .nil => pure .nil
    | .cons head tail => do
      let h ← lowerExpr env head
      let t ← lowerExprs env tail
      pure (.cons h t)
end

--
-- PyTree ⇄ LowerEnv boundary and unused-input compaction
--

private def packInputEnv
    {d : DType}
  : (shapes : List Shape) →
    List ((s : Shape) × View s) →
    Except String (LowerEnv d (shapes.map (.tensor d)))
  | [], [] => .ok .nil
  | s :: ss, ⟨s', v⟩ :: vs =>
    if h : s' = s then do
      let tail ← packInputEnv ss vs
      pure (.cons (.tensor (h ▸ v)) tail)
    else
      .error s!"lowerTerm: input shape mismatch ({s'} != {s})"
  | _, _ => .error "lowerTerm: input leaf count mismatch"

private def unpackOutputViews
    {d : DType}
  : {shapes : List Shape} →
    LowerEnv d (shapes.map (.tensor d)) →
    List ((s : Shape) × View s)
  | [], .nil => []
  | s :: _, .cons (.tensor v) rest => ⟨s, v⟩ :: unpackOutputViews rest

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
    (term : Term [PyTree.ty d I] (PyTree.ty d O))
  : Except String (Program d.Host I O) := do
  let build : LowerM d I (O View) := do
    let inputTree : I View ← PyTree.generateM fun _ pos => emitLowerStep (.input pos)
    let inputList := PyTree.toList (fun shape v => ⟨shape, v⟩) inputTree
    let inputEnv ← MonadExcept.ofExcept (packInputEnv (PyTree.leafShapes I) inputList)
    let outVal ← lowerExpr (.cons (.tuple inputEnv) .nil) term
    let outList : List ((s : Shape) × View s) := match outVal with
      | .tuple outEnv => unpackOutputViews outEnv
    let readOut : StateT (List ((s : Shape) × View s)) (Except String) (O View) :=
      PyTree.generateM fun shape _ => do
        match ← get with
        | ⟨s', v⟩ :: rest =>
          set rest
          if h : s' = shape then pure (h ▸ v)
          else throw s!"lowerTerm: output shape mismatch ({s'} != {shape})"
        | [] => throw "lowerTerm: output leaf count mismatch"
    MonadExcept.ofExcept (readOut.run' outList)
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

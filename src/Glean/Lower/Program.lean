import Glean.Lower.IR
import Glean.Tensor.Stage

namespace Glean.Lower

open Glean.Tensor

--
-- Lowering from `Term` to `Program`
--

mutual
  private inductive LowerVal (d : DType) : Ty → Type where
    | tensor {shape : Shape} (view : View shape) : LowerVal d (.tensor d shape)
    | tuple {ts : List Ty} (elems : LowerEnv d ts) : LowerVal d (.tuple ts)
    | closure {Γ : List Ty} {a b : Ty}
        (env : LowerEnv d Γ)
        (body : Term (a :: Γ) b)
      : LowerVal d (.fn a b)
    | builtinFn {a b : Ty} (b' : Builtin (.fn a b)) : LowerVal d (.fn a b)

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

private def extractUniformViews
    {d : DType}
    {shape : Shape}
  : (k : Nat) →
    LowerEnv d (List.replicate k (.tensor d shape)) →
    Except String (Vector (View shape) k)
  | 0, .nil => .ok ⟨#[], rfl⟩
  | k + 1, .cons (.tensor v) rest => do
    let tail ← extractUniformViews k rest
    pure ⟨#[v] ++ tail.toArray, by simp [tail.size_toArray]; omega⟩

private def lowerBuiltinVal
    {d : DType}
    {I : (Shape → Type) → Type}
    [PyTree I]
    {ty : Ty}
  : Builtin ty → LowerM d I (LowerVal d ty)
  | .literal (d := d') value =>
    if h : d' = d then do
      let v ← emitLowerStep (.literal (h ▸ value))
      pure (h ▸ LowerVal.tensor v)
    else
      throw s!"lowerTerm: mixed dtype literal ({repr d'} != {repr d})"
  | .op operator => pure (.builtinFn (.op operator))
  | .cmp operator => pure (.builtinFn (.cmp operator))
  | .boolOp operator => pure (.builtinFn (.boolOp operator))
  | .reduce operator axis => pure (.builtinFn (.reduce operator axis))
  | .view axes => pure (.builtinFn (.view axes))
  | .inl => pure (.builtinFn .inl)
  | .inr => pure (.builtinFn .inr)
  | .branch => pure (.builtinFn .branch)
  | .case => pure (.builtinFn .case)

private def lowerBuiltinApp
    {d : DType}
    {I : (Shape → Type) → Type}
    [PyTree I]
  : {a b : Ty} → Builtin (.fn a b) → LowerVal d a → LowerM d I (LowerVal d b)
  | _, _, .view (d := d') axes, arg =>
    if h : d' = d then
      match h ▸ arg with
      | .tensor v => pure (h ▸ LowerVal.tensor (View.compose axes v))
    else
      throw s!"lowerTerm: mixed dtype view ({repr d'} != {repr d})"
  | _, _, .op (d := d') (shape := shape) (k := k) operator, .tuple argEnv =>
    if h : d' = d then do
      let views ← MonadExcept.ofExcept (extractUniformViews k (h ▸ argEnv))
      let loads : Array (ScalarOp d.Host shape) := Array.ofFn fun i : Fin k => .load views[i]
      let outView ← emitLowerStep (.elementwise (loads.push (.op operator fun i => i.val)))
      pure (h ▸ LowerVal.tensor outView)
    else
      throw s!"lowerTerm: mixed dtype op ({repr d'} != {repr d})"
  | _, _, .reduce (d := d') (shape := inputShape) operator axis, arg =>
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
  | _, _, _, _ =>
    throw "lowerTerm: control-flow / mixed-dtype builtin requires Term.evalClosed or TermVulkan"

mutual
  private def lowerExpr
      {d : DType}
      {I : (Shape → Type) → Type}
      [PyTree I]
      {Γ : List Ty}
      {ty : Ty}
      (fuel : Nat)
      (env : LowerEnv d Γ)
      (t : Term Γ ty)
    : LowerM d I (LowerVal d ty) :=
    match fuel with
    | 0 => throw "lowerTerm: exceeded beta-reduction fuel"
    | fuel' + 1 =>
      match t with
      | .var idx => pure (lookupLowerEnv idx env)
      | .builtin b => lowerBuiltinVal b
      | .tuple elems => do pure (.tuple (← lowerExprs fuel' env elems))
      | .proj src idx => do
        match ← lowerExpr fuel' env src with
        | .tuple elems => pure (lookupLowerEnv idx elems)
      | .lam body => pure (.closure env body)
      | .iter _ =>
        throw "lowerTerm: iter is not supported by Program; use Term.evalClosed or TermVulkan"
      | .let_ rhs body => do
        let v ← lowerExpr fuel' env rhs
        lowerExpr fuel' (.cons v env) body
      | .app fn arg => do
        let fnVal ← lowerExpr fuel' env fn
        let argVal ← lowerExpr fuel' env arg
        match fnVal with
        | .closure cloEnv body => lowerExpr fuel' (.cons argVal cloEnv) body
        | .builtinFn b => lowerBuiltinApp b argVal

  private def lowerExprs
      {d : DType}
      {I : (Shape → Type) → Type}
      [PyTree I]
      {Γ : List Ty}
      {ts : List Ty}
      (fuel : Nat)
      (env : LowerEnv d Γ)
      (tsTerm : Terms Γ ts)
    : LowerM d I (LowerEnv d ts) :=
    match fuel with
    | 0 => throw "lowerTerm: exceeded beta-reduction fuel"
    | fuel' + 1 =>
      match tsTerm with
      | .nil => pure .nil
      | .cons head tail => do
        let h ← lowerExpr fuel' env head
        let t ← lowerExprs fuel' env tail
        pure (.cons h t)
end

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
    (term : Term [] (.fn (PyTree.ty d I) (PyTree.ty d O)))
  : Except String (Program d.Host I O) := do
  let build : LowerM d I (O View) := do
    let inputTree : I View ← PyTree.generateM fun _ pos => emitLowerStep (.input pos)
    let inputList := PyTree.toList (fun shape v => ⟨shape, v⟩) inputTree
    let inputEnv ← MonadExcept.ofExcept (packInputEnv (PyTree.leafShapes I) inputList)
    let fnVal ← lowerExpr 1000000 .nil term
    let outVal ← match fnVal with
      | .closure cloEnv body => lowerExpr 1000000 (.cons (.tuple inputEnv) cloEnv) body
      | .builtinFn b => lowerBuiltinApp b (.tuple inputEnv)
    let outList : List ((s : Shape) × View s) := match outVal with
      | .tuple outEnv => unpackOutputViews outEnv
    let outArr : Array ((s : Shape) × View s) := outList.toArray
    let readOut : StateT Nat (Except String) (O View) :=
      PyTree.generateM fun shape _ => do
        let idx ← modifyGet fun i => (i, i + 1)
        match outArr[idx]? with
        | some ⟨s', v⟩ =>
          if h : s' = shape then pure (h ▸ v)
          else throw s!"lowerTerm: output shape mismatch ({s'} != {shape})"
        | none => throw "lowerTerm: output leaf count mismatch"
    MonadExcept.ofExcept (readOut.run' 0)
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

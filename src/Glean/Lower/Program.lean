import Glean.Lower.IR
import Glean.Tensor.Stage

namespace Glean.Lower

open Glean.Tensor

--
-- Demand analysis on `Term` (skips unused `let_` bindings before lowering)
--

private inductive Demand where
  | leaf
  | seq (items : List Demand)
  | letSkip (body : Demand)
  | letKeep (rhs body : Demand)

private def markMember
    {α : Type}
    {x : α}
  : {xs : List α} → Member x xs → Vector Bool xs.length → Vector Bool xs.length
  | _ :: _, .head, v => v.set 0 true
  | _ :: _, .tail m, v =>
    let rest : Vector Bool _ := Vector.ofFn fun i => v[i.val + 1]
    let marked := markMember m rest
    Vector.ofFn fun i =>
      if h : i.val = 0 then v[0]
      else marked[i.val - 1]'(by have := i.isLt; simp at this; omega)

private def orMask {n : Nat} (a b : Vector Bool n) : Vector Bool n :=
  Vector.ofFn fun i => a[i] || b[i]

mutual
  private def analyzeDemand
      {Γ : List Ty}
      {ty : Ty}
    : Term Γ ty → Demand × Vector Bool Γ.length
    | .var idx => (.leaf, markMember idx (Vector.replicate Γ.length false))
    | .prim _ operands => analyzeDemandTerms operands
    | .tuple elems => analyzeDemandTerms elems
    | .proj src _ => analyzeDemand src
    | .let_ rhs body =>
      let (bodyDem, bodyUsed) := analyzeDemand body
      let tailUsed : Vector Bool Γ.length := Vector.ofFn fun i => bodyUsed[i.val + 1]
      if bodyUsed[0] then
        let (rhsDem, rhsUsed) := analyzeDemand rhs
        (.letKeep rhsDem bodyDem, orMask rhsUsed tailUsed)
      else
        (.letSkip bodyDem, tailUsed)

  private def analyzeDemandTerms
      {Γ : List Ty}
      {ts : List Ty}
    : Terms Γ ts → Demand × Vector Bool Γ.length
    | .nil => (.seq [], Vector.replicate Γ.length false)
    | .cons head tail =>
      let (hDem, hUsed) := analyzeDemand head
      let (tDem, tUsed) := analyzeDemandTerms tail
      let items := match tDem with
        | .seq ds => hDem :: ds
        | d => [hDem, d]
      (.seq items, orMask hUsed tUsed)
end

--
-- Structural lowering from first-order `Term` to `Program`
--

mutual
  private inductive LowerVal (d : DType) : Ty → Type where
    | tensor {shape : Shape} (view : View shape) : LowerVal d (.tensor d shape)
    | tuple {ts : List Ty} (elems : LowerEnv d ts) : LowerVal d (.tuple ts)
    | dead {ty : Ty} : LowerVal d ty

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
  | _ + 1, .cons .dead _ => .error "lowerTerm: internal error (read dead value)"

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
      | .dead => throw "lowerTerm: internal error (read dead view operand)"
    else
      throw s!"lowerTerm: mixed dtype view ({repr d'} != {repr d})"
  | _, _, @Prim.op d' _ shape k operator, argEnv =>
    if h : d' = d then do
      let views ← MonadExcept.ofExcept (extractUniformViews k (h ▸ argEnv))
      let loads : Array (ScalarOp d.Host shape) := Array.ofFn fun i : Fin k => .load views[i]
      let outView ← emitLowerStep (.elementwise (loads.push (.op operator fun i => i.val)))
      pure (h ▸ LowerVal.tensor outView)
    else
      throw s!"lowerTerm: mixed dtype op ({repr d'} != {repr d})"
  | _, _, @Prim.reduce d' _ inputShape operator axis, .cons arg .nil =>
    if h : d' = d then
      match h ▸ arg with
      | .tensor v => do
        let inputStrides := (Accessor.contiguous inputShape).pitch
        let axisDim := inputShape[axis]
        let innerStride := inputShape.tailNumel (axis.val + 1)
        let outView ← emitLowerStep
          (.reduce #[.load v] operator axis inputStrides axisDim innerStride #[.reduced])
        pure (h ▸ LowerVal.tensor outView)
      | .dead => throw "lowerTerm: internal error (read dead reduce operand)"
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
      (dem : Demand)
    : Term Γ ty → LowerM d I (LowerVal d ty)
    | .var idx => pure (lookupLowerEnv idx env)
    | .prim p operands => do
      let dems := match dem with | .seq ds => ds | _ => []
      let argVals ← lowerExprs env dems operands
      lowerPrim p argVals
    | .tuple elems => do
      let dems := match dem with | .seq ds => ds | _ => []
      pure (.tuple (← lowerExprs env dems elems))
    | .proj src idx => do
      match ← lowerExpr env dem src with
      | .tuple elems => pure (lookupLowerEnv idx elems)
      | .dead => throw "lowerTerm: internal error (projected dead tuple)"
    | .let_ rhs body =>
      match dem with
      | .letSkip bodyDem => lowerExpr (.cons .dead env) bodyDem body
      | .letKeep rhsDem bodyDem => do
        let v ← lowerExpr env rhsDem rhs
        lowerExpr (.cons v env) bodyDem body
      | _ => do
        let v ← lowerExpr env .leaf rhs
        lowerExpr (.cons v env) .leaf body

  private def lowerExprs
      {d : DType}
      {I : (Shape → Type) → Type}
      [PyTree I]
      {Γ : List Ty}
      {ts : List Ty}
      (env : LowerEnv d Γ)
      (dems : List Demand)
    : Terms Γ ts → LowerM d I (LowerEnv d ts)
    | .nil => pure .nil
    | .cons head tail => do
      let (hDem, tDems) := match dems with
        | d :: ds => (d, ds)
        | [] => (.leaf, [])
      let h ← lowerExpr env hDem head
      let t ← lowerExprs env tDems tail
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
    Except String (List ((s : Shape) × View s))
  | [], .nil => .ok []
  | s :: _, .cons (.tensor v) rest => do
    pure (⟨s, v⟩ :: (← unpackOutputViews rest))
  | _ :: _, .cons .dead _ => .error "lowerTerm: internal error (dead output leaf)"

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
  let (dem, _) := analyzeDemand term
  let build : LowerM d I (O View) := do
    let inputTree : I View ← PyTree.generateM fun _ pos => emitLowerStep (.input pos)
    let inputList := PyTree.toList (fun shape v => ⟨shape, v⟩) inputTree
    let inputEnv ← MonadExcept.ofExcept (packInputEnv (PyTree.leafShapes I) inputList)
    let outVal ← lowerExpr (.cons (.tuple inputEnv) .nil) dem term
    let outList : List ((s : Shape) × View s) ←
      match outVal with
      | .tuple outEnv => MonadExcept.ofExcept (unpackOutputViews outEnv)
      | .dead => throw "lowerTerm: internal error (dead output tuple)"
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

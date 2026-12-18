import Glean.Lower.IR
import Glean.Basic

namespace Glean.Lower

--
-- Structural lowering from first-order `Term` to `Program`
--

/-- The view that holds each variable in scope. -/
private abbrev LowerEnv : List Ty → Type :=
  HList fun ty => View ty.shape

/-- The steps and blocks lowered so far: a step emitted now joins the block not yet ended. -/
private structure Lowered (d : DType) (I : (Shape → Type) → Type) [PyTree I] where
  steps : Array (Step (PyTree.Pos I) d.Host) := #[]
  blocks : Array Block := #[]

private abbrev LowerM (d : DType) (I : (Shape → Type) → Type) [PyTree I] :=
  StateT (Lowered d I) (Except String)

private def emitLowerStep
    {d : DType}
    {I : (Shape → Type) → Type}
    [PyTree I]
    {shape : Shape}
    (op : LowerOp (PyTree.Pos I) d.Host shape)
  : LowerM d I (View shape) :=
  modifyGet fun lowered =>
    let bufId := lowered.steps.size
    (View.mkOfAxes bufId (.id shape), { lowered with steps := lowered.steps.push (mkStep op) })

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

--
-- Loops as blocks
--

/-- End the block being lowered with `exit`, and return its index. -/
private def endBlock
    {d : DType}
    {I : (Shape → Type) → Type}
    [PyTree I]
    (exit : Exit)
  : LowerM d I Nat :=
  modifyGet fun lowered =>
    let block := { stop := lowered.steps.size, exit }
    (lowered.blocks.size, { lowered with blocks := lowered.blocks.push block })

private def setExit
    {d : DType}
    {I : (Shape → Type) → Type}
    [PyTree I]
    (block : Nat)
    (exit : Exit)
  : LowerM d I Unit :=
  modify fun lowered =>
    { lowered with blocks := lowered.blocks.modify block fun found => { found with exit } }

/-- A parameter for each entry of `tys`, in order, at the start of the block being lowered. -/
private def emitParams
    {d : DType}
    {I : (Shape → Type) → Type}
    [PyTree I]
  : (tys : List Ty) → LowerM d I (LowerEnv tys)
  | [] => pure .nil
  | ty :: rest => do
    let param ← emitLowerStep (.param (shape := ty.shape))
    pure (.cons param (← emitParams rest))

/--
A whole buffer for each view, to assign to a block's parameters: what a view broadcasts or reads
out of order is copied into a buffer first.
-/
private def jumpArgs
    {d : DType}
    {I : (Shape → Type) → Type}
    [PyTree I]
    {tys : List Ty}
    (views : LowerEnv tys)
  : LowerM d I (Array BufferId) := do
  let whole ← views.mapM (G := fun _ => BufferId) fun view =>
    if view.contiguous then pure view.buffer
    else do pure (← emitLowerStep (.elementwise (DType := d.Host) #[.load view])).buffer
  pure (whole.toList fun buffer => buffer).toArray

/--
A loop is three blocks after the one that enters it. The first is only its parameters, the flag
and the state, and leaves for the third once the flag is zero. The second is `body`, which jumps
back to the first with the next of both. The third is `rest`.
-/
private def lowerBody
    {d : DType}
    {I : (Shape → Type) → Type}
    [PyTree I]
    {t : Totality}
    {Γ : List Ty}
    {tys : List Ty}
    (env : LowerEnv Γ)
  : Term t Γ tys → LowerM d I (LowerEnv tys)
  | .results vars => pure (vars.map (env.get ·))
  | .let_ p operands body => do
    let view ← lowerPrim p (operands.map (env.get ·))
    lowerBody (.cons view env) body
  | .loop (state := state) (d := flagDType) init body rest => do
    let args ← jumpArgs (init.map (env.get ·))
    let header := (← get).blocks.size + 1
    let _ ← endBlock (.jump header args)
    let .cons flag params ← emitParams (.tensor flagDType #[] :: state)
    let inner := params.append env
    -- Where `rest` starts is known once `body` is lowered.
    let test ← endBlock (.jumpIfZero flag.buffer 0)
    let next ← jumpArgs (← lowerBody inner body)
    let back ← endBlock (.jump header next)
    setExit test (.jumpIfZero flag.buffer (back + 1))
    lowerBody inner rest

--
-- The lowering entry points
--

/-- Lower a closed first-order tensor `Term` into a pruned, densely indexed `Program`. -/
def Program.lowerTerm
    {t : Totality}
    {d : DType}
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (term : Term t (PyTree.tys d I) (PyTree.tys d O))
  : Except String (Program d.Host I O) := do
  let build : LowerM d I (O View) := do
    let inputs : I View ← PyTree.generateM fun _ pos => emitLowerStep (.input pos)
    let inputEnv : LowerEnv (PyTree.tys d I) ← MonadExcept.ofExcept (PyTree.toHList inputs)
    let outputs ← lowerBody inputEnv term
    let _ ← endBlock .done
    MonadExcept.ofExcept (PyTree.ofHList outputs)
  let (outputs, lowered) ← build.run {}
  let program : Program d.Host I O := { steps := lowered.steps, blocks := lowered.blocks, outputs }
  -- An input the term never reads still has a step.
  pure program.compact

/-- Stage `f` over input pytree `I`, elaborate to `Term`, and lower into a `Program`. -/
def Program.stage
    {d : DType}
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (f : {σ : Type} → I (Tensor σ d) → Stage σ (O (Tensor σ d)))
  : Except String (Program d.Host I O) := do
  let term ← stageFn (t := .unbounded) f
  Program.lowerTerm term

end Glean.Lower

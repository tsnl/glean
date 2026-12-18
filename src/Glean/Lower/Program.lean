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
-- Control flow as blocks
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

/-- End the block being lowered with a jump to `target` that passes `views` on. -/
private def jumpTo
    {d : DType}
    {I : (Shape → Type) → Type}
    [PyTree I]
    {tys : List Ty}
    (target : Nat)
    (views : LowerEnv tys)
  : LowerM d I Nat := do
  endBlock (.jump target (← jumpArgs views))

/-- Point the exit of `block` at `target`, which was not known when it ended. -/
private def retarget
    {d : DType}
    {I : (Shape → Type) → Type}
    [PyTree I]
    (block target : Nat)
  : LowerM d I Unit :=
  modify fun lowered =>
    { lowered with
      blocks := lowered.blocks.modify block fun found =>
        { found with
          exit := match found.exit with
            | .jump _ args => .jump target args
            | .jumpIfZero cond _ => .jumpIfZero cond target
            | .done => .done } }

/-- End the block being lowered by jumping to the next one with `views`, and return its index. -/
private def enter
    {d : DType}
    {I : (Shape → Type) → Type}
    [PyTree I]
    {tys : List Ty}
    (views : LowerEnv tys)
  : LowerM d I Nat := do
  let header := (← get).blocks.size + 1
  let _ ← jumpTo header views
  pure header

/--
End the block being lowered with a jump, whose target is set by `join`, that passes `results` on;
a term that ended in a jump of its own has no results and passes nothing on.
-/
private def leave
    {d : DType}
    {I : (Shape → Type) → Type}
    [PyTree I]
    {tys : List Ty}
  : Option (LowerEnv tys) → LowerM d I (List Nat)
  | none => pure []
  | some results => do pure [← jumpTo 0 results]

/--
Start a block with a parameter for each of `tys`, and point each jump `leave` made at it. Without
such a jump, nothing reaches it, and there is no block.
-/
private def join
    {d : DType}
    {I : (Shape → Type) → Type}
    [PyTree I]
    (tys : List Ty)
    (jumps : List Nat)
  : LowerM d I (Option (LowerEnv tys)) := do
  if jumps.isEmpty then
    pure none
  else
    let target := (← get).blocks.size
    for block in jumps do
      retarget block target
    pure (some (← emitParams tys))

/--
Lower `term`, inside the loops whose first blocks are `headers`, and return the views of its
results, or none if it ends in a jump or never gets past a loop. A branch tests its flag at the
end of the block being lowered; the arm for a nonzero flag follows, then the arm for a zero flag,
and each arm that does not jump ends by jumping to the block where `rest` starts, whose
parameters are the results. A loop's first block starts with its state, which a jump back to it
assigns, and the results of its body go to the block where `rest` starts in the same way.
-/
private def lowerBody
    {d : DType}
    {I : (Shape → Type) → Type}
    [PyTree I]
    {t : Totality}
    {Δ : List (List Ty)}
    {Γ : List Ty}
    {tys : List Ty}
    (headers : HList (fun _ => Nat) Δ)
    (env : LowerEnv Γ)
  : Term t Δ Γ tys → LowerM d I (Option (LowerEnv tys))
  | .results vars => pure (some (vars.map (env.get ·)))
  | .let_ p operands body => do
    let view ← lowerPrim p (operands.map (env.get ·))
    lowerBody headers (.cons view env) body
  | .branch (outs := outs) cond ifNonzero ifZero rest => do
    let flag := (env.get cond).buffer
    -- Where the arm for a zero flag starts is known once the other is lowered.
    let test ← endBlock (.jumpIfZero flag 0)
    let fromNonzero ← leave (← lowerBody headers env ifNonzero)
    retarget test (← get).blocks.size
    let fromZero ← leave (← lowerBody headers env ifZero)
    let some results ← join outs (fromNonzero ++ fromZero) | pure none
    lowerBody headers (results.append env) rest
  | .loop (state := state) (outs := outs) init body rest => do
    let header ← enter (init.map (env.get ·))
    let params ← emitParams state
    let fromBody ← leave (← lowerBody (.cons header headers) (params.append env) body)
    let some results ← join outs fromBody | pure none
    lowerBody headers (results.append env) rest
  | .jump header args => do
    let _ ← jumpTo (headers.get header) (args.map (env.get ·))
    pure none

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
    (term : Term t [] (PyTree.tys d I) (PyTree.tys d O))
  : Except String (Program d.Host I O) := do
  let build : LowerM d I (O View) := do
    let inputs : I View ← PyTree.generateM fun _ pos => emitLowerStep (.input pos)
    let inputEnv : LowerEnv (PyTree.tys d I) ← MonadExcept.ofExcept (PyTree.toHList inputs)
    let some outputs ← lowerBody .nil inputEnv term
      | throw "lowerTerm: the program never ends"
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

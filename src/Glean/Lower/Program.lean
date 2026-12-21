import Glean.Lower.Fuse
import Glean.Basic

namespace Glean.Lower

--
-- Structural lowering from first-order `Term` to `Program`
--

/-- The view that holds each variable in scope. -/
private abbrev LowerEnv : List Ty → Type :=
  HList fun ty => View ty.shape

/--
The buffers, steps and blocks lowered so far: a step emitted now joins the block not yet ended,
whose parameters are `params`, and whose `kernels` later steps may still join. `uses` counts the
reads to come of each buffer a kernel makes, which is what the kernel writes as it closes. What
ends a block leaves its reads counted, since the block's kernels close with it.
-/
private structure Lowered (I : (DType → Shape → Type) → Type) [PyTree I] where
  buffers : Array Ty := #[]
  steps : Array (Step (PyTree.Pos I)) := #[]
  blocks : Array Block := #[]
  params : Array BufferId := #[]
  kernels : Array (Step (PyTree.Pos I)) := #[]
  uses : Array Nat := #[]

private abbrev LowerM (I : (DType → Shape → Type) → Type) [PyTree I] :=
  StateT (Lowered I) (Except String)

/-- A new buffer of `ty`, made by the step `make` builds from its id, or else a parameter. -/
private def emitBuffer
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (ty : Ty)
    (make : Option (BufferId → Step (PyTree.Pos I)))
  : LowerM I (View ty.shape) :=
  modifyGet fun lowered =>
    let buffer := lowered.buffers.size
    let steps := match make with
      | some make => lowered.steps.push (make buffer)
      | none => lowered.steps
    let lowered :=
      { lowered with buffers := lowered.buffers.push ty, steps, uses := lowered.uses.push 0 }
    (View.mkOfAxes buffer (.id ty.shape), lowered)

/-- The steps with the kernels `closed`, each writing only its buffers that are yet to be read. -/
private def Lowered.close
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (lowered : Lowered I)
    (closed : Array (Step (PyTree.Pos I)))
  : Array (Step (PyTree.Pos I)) :=
  let read (write : Write) := lowered.uses.getD write.buffer 0 > 0
  lowered.steps ++ closed.map fun
    | .elementwise expr writes => .elementwise expr (writes.filter read)
    | .reduce body folded operator axis epilogue writes =>
      .reduce body folded operator axis epilogue (writes.filter read)
    | step => step

/-- Count `count` more reads of `buffer` to come. -/
private def addUses
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (buffer : BufferId)
    (count : Nat)
  : LowerM I Unit :=
  modify fun lowered => { lowered with uses := lowered.uses.modify buffer (· + count) }

/-- Count a read of each of `views` as done. -/
private def readAll
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    {tys : List Ty}
    (views : LowerEnv tys)
  : LowerM I Unit :=
  modify fun lowered =>
    { lowered with
      uses := (views.toList (·.buffer)).foldl (fun uses buffer => uses.modify buffer (· - 1))
        lowered.uses }

/--
A new buffer of `d` over `shape`, which the open kernels `join` gives compute, with the kernels it
closes joining the steps.
-/
private def emitKernel
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (d : DType)
    (shape : Shape)
    (join : Array (Step (PyTree.Pos I)) → BufferId →
      Array (Step (PyTree.Pos I)) × Array (Step (PyTree.Pos I)))
  : LowerM I (View shape) :=
  modifyGet fun lowered =>
    let buffer := lowered.buffers.size
    let (kernels, closed) := join lowered.kernels buffer
    let lowered :=
      { lowered with
        buffers := lowered.buffers.push (.tensor d shape)
        steps := lowered.close closed
        kernels
        uses := lowered.uses.push 0 }
    (View.mkOfAxes buffer (.id shape), lowered)

/-- A buffer holding the last local of `expr` at each element of `shape`. -/
private def emitElementwise
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (d : DType)
    {shape : Shape}
    (expr : Expr shape)
  : LowerM I (View shape) :=
  emitKernel d shape (joinElementwise · expr)

/-- A load of `view`, or the value of the one-element literal it reads, which a kernel inlines. -/
private def emitLoad
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (d : DType)
    {shape : Shape}
    (view : View shape)
  : LowerM I (ScalarOp shape) := do
  let scalar := (← get).steps.findSome? fun
    | .literal (d := d) (shape := over) value buffer =>
      if h : over = #[] then
        if buffer == view.buffer then
          let scalar : Data d #[] := h ▸ value
          some (ScalarOp.const (shape := shape) scalar[0])
        else none
      else none
    | _ => none
  pure (scalar.getD (.load d view))

private def uniformViews
    {ty : Ty}
  : (k : Nat) → LowerEnv (List.replicate k ty) → List (View ty.shape)
  | 0, .nil => []
  | k + 1, .cons view rest => view :: uniformViews k rest

private def lowerPrim
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
  : {args : List Ty} → {res : Ty} → Prim args res → LowerEnv args → LowerM I (View res.shape)
  | _, _, .literal (d := d) (shape := shape) value, .nil =>
    emitBuffer (.tensor d shape) (some (.literal value))
  | _, _, .view axes, .cons view .nil => pure (View.compose axes view)
  | _, _, .op (d := d) (shape := shape) (k := k) operator, operands => do
    let loads ← (uniformViews k operands).toArray.mapM (emitLoad (shape := shape) d)
    emitElementwise d (loads.push (.op operator (Vector.ofFn (·.val))))
  | _, _, .lt (d := d), .cons a (.cons b .nil) => do
    emitElementwise .i32 #[← emitLoad d a, ← emitLoad d b, .lt 0 1]
  | _, _, .select (d := d), .cons mask (.cons a (.cons b .nil)) => do
    emitElementwise d #[← emitLoad .i32 mask, ← emitLoad d a, ← emitLoad d b, .select 0 1 2]
  | _, _, .reduce (d := d) (shape := inputShape) operator axis, .cons view .nil => do
    let outShape := inputShape.eraseAxis axis
    if inputShape[axis] == 0 then
      -- A reduction over an empty axis is its operator's identity.
      let identity : d.Host ← match operator with
        | .add => pure Datatype.zero
        | .mul => pure Datatype.one
        | .max | .min => throw "cannot reduce max or min over a size-0 axis"
      emitElementwise d #[(.const identity : ScalarOp outShape)]
    else
      let operand ← emitLoad d view
      let pending := (← get).uses
      emitKernel d outShape (joinReduce · d operand operator axis (pending.getD · 0))

--
-- Control flow as blocks
--

/-- End the block being lowered with `exit`, closing its open kernels, and return its index. -/
private def endBlock
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (exit : Exit)
  : LowerM I Nat :=
  modifyGet fun lowered =>
    let steps := lowered.close lowered.kernels
    let block := { params := lowered.params, stop := steps.size, exit }
    let blocks := lowered.blocks.push block
    (lowered.blocks.size, { lowered with steps, blocks, params := #[], kernels := #[] })

/-- A parameter for each entry of `tys`, in order, at the start of the block being lowered. -/
private def emitParams
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
  : (tys : List Ty) → LowerM I (LowerEnv tys)
  | [] => pure .nil
  | ty :: rest => do
    let param ← emitBuffer ty none
    modify fun lowered => { lowered with params := lowered.params.push param.buffer }
    pure (.cons param (← emitParams rest))

/--
A whole buffer for each view, to assign to a block's parameters: what a view broadcasts or reads
out of order is copied into a buffer first.
-/
private def jumpArgs
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    {tys : List Ty}
    (views : LowerEnv tys)
  : LowerM I (Array BufferId) := do
  let whole ← views.mapM (G := fun _ => BufferId) fun {ty} view =>
    if view.contiguous then pure view.buffer
    else do
      let whole ← emitElementwise ty.dtype #[← emitLoad ty.dtype view]
      -- The jump reads the copy.
      addUses whole.buffer 1
      pure whole.buffer
  pure (whole.toList fun buffer => buffer).toArray

/-- End the block being lowered with a jump to `target` that passes `views` on. -/
private def jumpTo
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    {tys : List Ty}
    (target : Nat)
    (views : LowerEnv tys)
  : LowerM I Nat := do
  endBlock (.jump target (← jumpArgs views))

/-- Point the exit of `block` at `target`, which was not known when it ended. -/
private def retarget
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (block target : Nat)
  : LowerM I Unit :=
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
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    {tys : List Ty}
    (views : LowerEnv tys)
  : LowerM I Nat := do
  let header := (← get).blocks.size + 1
  let _ ← jumpTo header views
  pure header

/-- How a lowered term ends. -/
private inductive Exits (tys : List Ty) where
  /-- In the block being lowered, which goes on with `results`. -/
  | through (results : LowerEnv tys)
  /-- In `blocks`, each ending in a jump that `join` points at the block its results start. -/
  | jumps (blocks : List Nat)

/-- End the block being lowered with a jump, whose target is set by `join`, unless it ended. -/
private def leave
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    {tys : List Ty}
  : Exits tys → LowerM I (List Nat)
  | .through results => do pure [← jumpTo 0 results]
  | .jumps blocks => pure blocks

/--
Start a block with a parameter for each of `tys`, and point each jump `leave` made at it. Without
such a jump, nothing reaches it, and there is no block.
-/
private def join
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (tys : List Ty)
    (jumps : List Nat)
  : LowerM I (Option (LowerEnv tys)) := do
  if jumps.isEmpty then
    pure none
  else
    let target := (← get).blocks.size
    for block in jumps do
      retarget block target
    pure (some (← emitParams tys))

private def position {α : Type} {x : α} {xs : List α} : Member x xs → Nat
  | .head => 0
  | .tail rest => position rest + 1

/-- Whether `term` recurs to the loop `depth` loops out from it. -/
private def recursTo {c : Context} {tys : List Ty} (depth : Nat) : Term c tys → Bool
  | .exit _ => false
  | .let_ _ _ body => recursTo depth body
  | .branch _ ifNonzero ifZero => recursTo depth ifNonzero || recursTo depth ifZero
  | .loop _ body rest => recursTo (depth + 1) body || recursTo depth rest
  | .recur label _ => position label == depth

/-- How often `term` names the variable at `index` of its context's values. -/
private def usesOf {c : Context} {tys : List Ty} (index : Nat) : Term c tys → Nat
  | .exit vars => named vars
  | .let_ _ operands body => named operands + usesOf (index + 1) body
  | .branch cond ifNonzero ifZero =>
    (if position cond == index then 1 else 0) + usesOf index ifNonzero + usesOf index ifZero
  | .loop (state := state) (outs := outs) init body rest =>
    named init + usesOf (index + state.length) body + usesOf (index + outs.length) rest
  | .recur _ args => named args
where
  named {vars : List Ty} {values : List Ty} (members : Vars values vars) : Nat :=
    (members.toList position).count index

/-- Count the reads to come of `views`, which `term` names first in its context. -/
private def countReads
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    {tys : List Ty}
    {c : Context}
    {results : List Ty}
    (views : LowerEnv tys)
    (term : Term c results)
  : LowerM I Unit :=
  for (buffer, index) in (views.toList (·.buffer)).zipIdx do
    addUses buffer (usesOf index term)

/-- Count `views` as read here, and as `term` reads them again under the first names it has. -/
private def rename
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    {tys : List Ty}
    {c : Context}
    {results : List Ty}
    (views : LowerEnv tys)
    (term : Term c results)
  : LowerM I Unit := do
  readAll views
  countReads views term

/--
Lower `term`, inside the loops whose first blocks are `headers`, and return how it ends. A branch
tests its flag at the end of the block being lowered; the arm for a nonzero flag follows, then the
arm for a zero flag. A loop that its body recurs to starts a block with its state, which a jump
back to it assigns; one that never recurs goes on in the block being lowered. Where its body ends
in several blocks, each jumps to the block where `rest` starts, whose parameters are the results.
-/
private def lowerBody
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    {c : Context}
    {tys : List Ty}
  : Term c tys → HList (fun _ => Nat) c.labels → LowerEnv c.values → LowerM I (Exits tys)
  | .exit vars, _, env => pure (.through (vars.map (env.get ·)))
  | .let_ p operands body, headers, env => do
    let operands := operands.map (env.get ·)
    let view ← lowerPrim p operands
    readAll operands
    countReads (.cons view .nil) body
    lowerBody body headers (.cons view env)
  | .branch cond ifNonzero ifZero, headers, env => do
    let flag := (env.get cond).buffer
    -- Where the arm for a zero flag starts is known once the other is lowered.
    let test ← endBlock (.jumpIfZero flag 0)
    let fromNonzero ← leave (← lowerBody ifNonzero headers env)
    retarget test (← get).blocks.size
    let fromZero ← leave (← lowerBody ifZero headers env)
    pure (.jumps (fromNonzero ++ fromZero))
  | .loop (state := state) (outs := outs) init body rest, headers, env => do
    let initial := init.map (env.get ·)
    let (header, start) ← if recursTo 0 body then do
        let header ← enter initial
        pure (header, ← emitParams state)
      else do
        rename initial body
        pure (0, initial)
    match ← lowerBody body (.cons header headers) (start.append env) with
    | .through results =>
      rename results rest
      lowerBody rest headers (results.append env)
    | .jumps blocks =>
      let some results ← join outs blocks | pure (.jumps [])
      lowerBody rest headers (results.append env)
  | .recur label args, headers, env => do
    let _ ← jumpTo (headers.get label) (args.map (env.get ·))
    pure (.jumps [])

--
-- The lowering entry points
--

/-- Lower a closed first-order tensor `Term` into a pruned `Program`. -/
def Program.lowerTerm
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (term : Term ⟨PyTree.tys I, []⟩ (PyTree.tys O))
  : Except String (Program I O) := do
  let build : LowerM I (O fun _ shape => View shape) := do
    let inputs : I (fun _ shape => View shape) ←
      PyTree.generateM fun d shape pos => emitBuffer (.tensor d shape) (some (.input pos))
    let inputEnv : LowerEnv (PyTree.tys I) ← MonadExcept.ofExcept (PyTree.toHList inputs)
    let outputs ← match ← lowerBody term .nil inputEnv with
      | .through results => pure results
      | .jumps blocks => do
        let some results ← join (PyTree.tys O) blocks | throw "lowerTerm: the program never ends"
        pure results
    let _ ← endBlock .done
    MonadExcept.ofExcept (PyTree.ofHList outputs)
  let (outputs, lowered) ← build.run {}
  let program : Program I O :=
    { buffers := lowered.buffers, steps := lowered.steps, blocks := lowered.blocks, outputs }
  -- An input the term never reads still has a step, as does a kernel only a constant replaced.
  pure program.compact

/-- Stage `f` over input pytree `I`, elaborate to `Term`, and lower into a `Program`. -/
def Program.stage
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (f : {σ : Type} → I (Tensor σ) → Stage σ (O (Tensor σ)))
  : Except String (Program I O) := do
  let term ← stageFn f
  Program.lowerTerm term

end Glean.Lower

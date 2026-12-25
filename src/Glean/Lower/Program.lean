import Glean.Lower.Fuse
import Glean.Basic

namespace Glean.Lower

--
-- Structural lowering from first-order `Term` to `Program`
--

/-- The view that holds each variable in scope. -/
private abbrev LowerEnv : List Ty → Type :=
  HList fun ty => BufferView ty.shape

/--
The buffers, steps and blocks lowered so far: a step emitted now joins the block not yet ended,
whose parameters are `params`.
-/
private structure Lowered (I : (DType → Shape → Type) → Type) [PyTree I] where
  buffers : Array Ty := #[]
  steps : Array (Step (PyTree.Pos I)) := #[]
  blocks : Array Block := #[]
  params : Array BufferId := #[]

private abbrev LowerM (I : (DType → Shape → Type) → Type) [PyTree I] :=
  StateT (Lowered I) (Except String)

/-- A new buffer of `ty`, made by the step `make` builds from its id, or else a parameter. -/
private def emitBuffer
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (ty : Ty)
    (make : Option (BufferId → Step (PyTree.Pos I)))
  : LowerM I (BufferView ty.shape) :=
  modifyGet fun lowered =>
    let buffer := lowered.buffers.size
    let steps := match make with
      | some make => lowered.steps.push (make buffer)
      | none => lowered.steps
    (BufferView.whole buffer ty.shape,
      { lowered with buffers := lowered.buffers.push ty, steps })

/-- A buffer holding the last local of `expr` at each element of `shape`. -/
private def emitElementwise
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (d : DType)
    {shape : Shape}
    (expr : Expr shape)
  : LowerM I (BufferView shape) :=
  emitBuffer (.tensor d shape) (some fun buffer => .elementwise expr #[⟨buffer, expr.size - 1⟩])

/-- A load of `view`, or the value of the one-element literal it reads, which a kernel inlines. -/
private def emitLoad
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (d : DType)
    {shape : Shape}
    (view : BufferView shape)
  : LowerM I (ScalarOp shape) := do
  let scalar := (← get).steps.findSome? fun
    | .literal (d := d) (shape := over) value buffer =>
      if h : over = #[] then
        if buffer == view.buffer then
          let scalar : Value d.Host #[] := h ▸ value
          some (ScalarOp.const (shape := shape) scalar[0])
        else none
      else none
    | _ => none
  pure (scalar.getD (.load d view))

/-- A buffer that holds all of `view`: its own, or one that a kernel copies it into. -/
private def wholeBuffer
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (d : DType)
    {shape : Shape}
    (view : BufferView shape)
  : LowerM I BufferId := do
  if view.contiguous then pure view.buffer
  else pure (← emitElementwise d #[← emitLoad d view]).buffer

private def uniformViews
    {ty : Ty}
  : (k : Nat) → LowerEnv (List.replicate k ty) → List (BufferView ty.shape)
  | 0, .nil => []
  | k + 1, .cons view rest => view :: uniformViews k rest

/-- The fold of `view` by `operator` along `axis`. -/
private def lowerReduce
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (d : DType)
    {inputShape : Shape}
    (view : BufferView inputShape)
    (operator : ReduceOp)
    (axis : Fin inputShape.size)
  : LowerM I (BufferView (inputShape.eraseAxis axis)) := do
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
    emitBuffer (.tensor d outShape) (some fun buffer =>
      .reduce #[operand] 0 operator axis #[.reduced d] #[⟨buffer, 0⟩])

/-- A scatter's operand, summed so far: `origin` names the operand's axis that each axis was. -/
private structure Summed where
  shape : Shape
  view : BufferView shape
  origin : Vector Nat shape.size

/--
Sum `cur` over each of its first `count` axes that a view through `axes` steps no axis of its
buffer along, so reads the same element at every coordinate of: a scatter adds those up.
-/
private def sumUnread
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (d : DType)
    {raw shape : Shape}
    (axes : View raw shape)
  : (count : Nat) → Summed → LowerM I Summed
  | 0, cur => pure cur
  | i + 1, cur =>
    if h : i < cur.shape.size then
      let stepped := axes.axes.any (·.along.map (·.val) == some cur.origin[i])
      if stepped then sumUnread d axes i cur
      else do
        let axis : Fin cur.shape.size := ⟨i, h⟩
        let summed ← lowerReduce d cur.view .add axis
        let origin := (cur.origin.eraseIdx i h).cast (by simp [Shape.eraseAxis_eq])
        sumUnread d axes i ⟨cur.shape.eraseAxis axis, summed, origin⟩
    else sumUnread d axes i cur

/--
The view that undoes a view that reads through `reads`, if that one reads every element of its
buffer once: its axes in another order. A scatter through it is then that view, which costs
nothing.
-/
private def unpermute
    {raw inner : Shape}
    (reads : Vector (AxisRead inner) raw.size)
  : Option (View inner raw) :=
  let readers (axis : Fin inner.size) :=
    (List.finRange raw.size).filter fun j => (reads[j]).source == some axis
  let whole := (List.finRange raw.size).all fun j =>
    let read := reads[j]
    read.offset == 0 && read.step == 1 && read.source.isSome
  let axes : Vector (AxisRead raw) inner.size :=
    Vector.ofFn fun axis => { source := (readers axis).head? }
  if whole && (List.finRange inner.size).all fun axis => (readers axis).length == 1 then
    if inRange : ∀ axis : Fin inner.size, (axes[axis]).InRange inner[axis] then
      some { axes, inRange }
    else none
  else none

/--
For each axis of a scatter's source, the first axis of its space whose read steps along it.
-/
private def scatterSuppliers
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    {shape inner : Shape}
    (reads : Vector (AxisRead inner) shape.size)
  : LowerM I (Vector (Fin shape.size) inner.size) :=
  let supplier (axis : Fin inner.size) :=
    (List.finRange shape.size).find? fun j => (reads[j]).along == some axis
  (Vector.ofFn supplier).mapM fun
    | some j => pure j
    | none => throw "scatter: no axis of the space steps along an axis of the source"

private def lowerPrim
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
  : {args : List Ty} → {res : Ty} → Prim args res → LowerEnv args → LowerM I (BufferView res.shape)
  | _, _, .literal (d := d) (shape := shape) value, .nil =>
    emitBuffer (.tensor d shape) (some (.literal value))
  | _, _, .view axes, .cons view .nil => pure (BufferView.compose axes view)
  | _, _, .op (d := d) (shape := shape) (k := k) operator, operands => do
    let loads ← (uniformViews k operands).toArray.mapM (emitLoad (shape := shape) d)
    emitElementwise d (loads.push (.op operator (Vector.ofFn (·.val))))
  | _, _, .lt (d := d), .cons a (.cons b .nil) => do
    emitElementwise .i32 #[← emitLoad d a, ← emitLoad d b, .lt 0 1]
  | _, _, .select (d := d), .cons mask (.cons a (.cons b .nil)) => do
    emitElementwise d #[← emitLoad .i32 mask, ← emitLoad d a, ← emitLoad d b, .select 0 1 2]
  | _, _, .reduce (d := d) operator axis, .cons view .nil => lowerReduce d view operator axis
  | _, _, .scatterAdd (d := d) (raw := raw) (shape := shape) axes, .cons view .nil => do
    let summed ← sumUnread d axes shape.size ⟨shape, view, Vector.ofFn (·.val)⟩
    -- What is left of the operand has an axis for each one the view steps along.
    let onto : Vector (AxisRead summed.shape) raw.size :=
      axes.axes.map fun read =>
        let source := read.along.bind fun axis =>
          (List.finRange summed.shape.size).find? (summed.origin[·] == axis.val)
        { source, offset := read.offset, step := read.step }
    match unpermute onto with
    | some back => pure (BufferView.compose back summed.view)
    | none =>
      -- A source with no elements lands none, and may view a buffer too empty to bind.
      let landed : ScalarOp raw ←
        if summed.shape.numel == 0 then pure (.const (Datatype.zero : d.Host))
        else .scatter d summed.view onto <$> scatterSuppliers onto
      emitElementwise d #[landed]
  | _, _, .convert (d := d) (d' := dtype) how, .cons view .nil => do
    emitElementwise dtype #[← emitLoad d view, .convert how dtype 0]
  | _, _, .coordinate axis, .nil => emitElementwise .i32 #[.coord axis]
  | _, _, .gather (d := d) (raw := raw), .cons source (.cons indices .nil) => do
    let buffer ← wholeBuffer d source
    emitElementwise d #[← emitLoad .i32 indices, .gather d buffer raw.numel 0]
  | _, _, .scatterAddAt (d := d) (raw := raw), .cons values (.cons indices .nil) => do
    -- A kernel adds to 32-bit words alone, which are all WGSL has atomics for, so it sums 16-bit
    -- floats as `f32`.
    let summed := if d == .f16 then .f32 else d
    let expr := #[← emitLoad d values, .convert .value summed 0, ← emitLoad .i32 indices]
    let sums ← emitBuffer (.tensor summed raw) (some (.scatter expr 1 2 · raw.numel))
    if d == .f16 then emitElementwise d #[← emitLoad summed sums, .convert .value d 0]
    else pure sums

--
-- Control flow as blocks
--

/-- End the block being lowered with `exit`, and return its index. -/
private def endBlock
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (exit : Exit)
  : LowerM I Nat :=
  modifyGet fun lowered =>
    let block := { params := lowered.params, stop := lowered.steps.size, exit }
    (lowered.blocks.size, { lowered with blocks := lowered.blocks.push block, params := #[] })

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
  let whole ← views.mapM (G := fun _ => BufferId) fun {ty} view => wholeBuffer ty.dtype view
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

/-- Whether `term` recurs to the loop `depth` loops out from it. -/
private def recursTo {c : Context} {tys : List Ty} (depth : Nat) : Term c tys → Bool
  | .exit _ => false
  | .let_ _ _ body => recursTo depth body
  | .branch _ ifNonzero ifZero => recursTo depth ifNonzero || recursTo depth ifZero
  | .loop _ body rest => recursTo (depth + 1) body || recursTo depth rest
  | .recur label _ => label.position == depth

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
    let view ← lowerPrim p (operands.map (env.get ·))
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
      else pure (0, initial)
    match ← lowerBody body (.cons header headers) (start.append env) with
    | .through results => lowerBody rest headers (results.append env)
    | .jumps blocks =>
      let some results ← join outs blocks | pure (.jumps [])
      lowerBody rest headers (results.append env)
  | .recur label args, headers, env => do
    let _ ← jumpTo (headers.get label) (args.map (env.get ·))
    pure (.jumps [])

--
-- The lowering entry points
--

/-- Lower a closed first-order tensor `Term` into a pruned `Program` of fused kernels. -/
private def Program.lowerTerm
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (term : Term ⟨PyTree.tys I, []⟩ (PyTree.tys O))
  : Except String (Program I O) := do
  let build : LowerM I (O fun _ shape => BufferView shape) := do
    let inputs : I (fun _ shape => BufferView shape) ←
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
  -- An input the term never reads still has a step, as does a value only a constant replaced.
  let live := program.compact
  pure live.fuse

/-- Trace `f` over input pytree `I` into a `Term`, and lower it into a `Program`. -/
def Program.stage
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (f : I Sym.Tensor → O Sym.Tensor)
  : Except String (Program I O) := do
  let term ← stageFn f
  Program.lowerTerm term

end Glean.Lower

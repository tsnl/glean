import Glean.Graph
import Glean.Lower.Fuse

namespace Glean.Lower

--
-- Structural lowering from a `Block` to a `Program`
--

/-- The buffer that holds each tensor of a list, whole and in row-major order. -/
private abbrev Buffers : List Ty → Type :=
  HList fun _ => BufferId

/-- What a binder makes, by the thunk `thunk` if it is lazy. -/
private structure Made (tys : List Ty) where
  buffers : Buffers tys
  thunk : Option Nat := none

/-- What each binder in scope makes. -/
private abbrev Env (Γ : Context) : Type :=
  HList (fun frame => Made frame.tys) Γ

private abbrev Views : List Ty → Type :=
  HList fun ty => BufferView ty.shape

/--
The buffers, steps and blocks lowered so far: a step emitted now joins the block not yet ended,
whose parameters are `params`. The thunks of `ran` have run whichever way it is come to.
-/
private structure Lowered (I : (DType → Shape → Type) → Type) [PyTree I] where
  buffers : Array Ty := #[]
  steps : Array (Step (PyTree.Pos I)) := #[]
  blocks : Array Block := #[]
  params : Array BufferId := #[]
  ran : List Nat := []

private abbrev LowerM (I : (DType → Shape → Type) → Type) [PyTree I] :=
  StateT (Lowered I) (Except String)

variable {I : (DType → Shape → Type) → Type} [PyTree I]

/-- A new buffer of `ty`, made by the step `make` builds from its id, or else a parameter. -/
private def emitBuffer (ty : Ty) (make : Option (BufferId → Step (PyTree.Pos I)))
  : LowerM I BufferId :=
  modifyGet fun lowered =>
    let buffer := lowered.buffers.size
    let steps := match make with
      | some make => lowered.steps.push (make buffer)
      | none => lowered.steps
    (buffer, { lowered with buffers := lowered.buffers.push ty, steps })

/-- A buffer holding the last local of `expr` at each element of `shape`. -/
private def emitElementwise (d : DType) {shape : Shape} (expr : Expr shape)
  : LowerM I BufferId :=
  emitBuffer (.tensor d shape) (some fun buffer => .elementwise expr #[⟨buffer, expr.size - 1⟩])

/-- The value of the one-element literal that `view` reads, if it reads one. -/
private def constantOf (d : DType) {shape : Shape} (view : BufferView shape)
  : LowerM I (Option d.Host) := do
  pure <| (← get).steps.findSome? fun
    | .literal (d := held) (shape := over) value buffer =>
      if h : held = d ∧ over = #[] then
        if buffer == view.buffer then
          let scalar : Value d.Host #[] := h.1 ▸ h.2 ▸ value
          some scalar[0]
        else none
      else none
    | _ => none

/-- A load of `view`, or the value of the one-element literal it reads, which a kernel inlines. -/
private def emitLoad (d : DType) {shape : Shape} (view : BufferView shape)
  : LowerM I (ScalarOp shape) := do
  pure (((← constantOf d view).map .const).getD (.load d view))

/-- The step that the block being lowered starts at. -/
private def Lowered.start (lowered : Lowered I) : Nat :=
  (lowered.blocks.back?.map (·.stop)).getD 0

/-- The buffer that a kernel of the block being lowered copied `view` into, if one did. -/
private def Lowered.copyOf {shape : Shape} (lowered : Lowered I) (view : BufferView shape)
  : Option BufferId :=
  (lowered.steps.extract lowered.start).findSome? fun
    | .elementwise (shape := over) #[.load _ loaded] #[write] =>
      if h : over = shape then
        if (h ▸ loaded : BufferView shape).same view then some write.buffer else none
      else none
    | _ => none

/-- A buffer that holds all of `view`: its own, or one that a kernel copies it into. -/
private def wholeBuffer (d : DType) {shape : Shape} (view : BufferView shape)
  : LowerM I BufferId := do
  if view.isWhole then pure view.buffer
  else if let some copy := (← get).copyOf view then pure copy
  else emitElementwise d #[← emitLoad d view]

/-- The fold of `view` by `f` along `axis`. -/
private def lowerReduce
    (d : DType)
    {shape : Shape}
    (f : ReduceOp)
    (axis : Fin shape.size)
    (view : BufferView shape)
  : LowerM I BufferId := do
  let outShape := shape.eraseAxis axis
  if shape[axis] == 0 then
    -- A reduction over an empty axis is its operator's identity.
    let identity : d.Host ← match f with
      | .add => pure Datatype.zero
      | .mul => pure Datatype.one
      | .max | .min => throw "cannot reduce max or min over a size-0 axis"
    emitElementwise d #[(.const identity : ScalarOp outShape)]
  else
    let operand ← emitLoad d view
    emitBuffer (.tensor d outShape) (some fun buffer =>
      .reduce #[operand] 0 f axis #[.reduced d] #[⟨buffer, 0⟩])

/--
The axes of more than one element that `into` reads along, from the one that steps furthest, if
each steps further than all after it reach. No two of its elements are then in one place.
-/
private def nestOf {shape : Shape} (into : View shape) : Option (List (Fin shape.size)) :=
  let axes := (List.finRange shape.size).filter (1 < shape[·])
  let step (axis : Fin shape.size) : Nat := into.strides[axis].natAbs
  let nest := axes.mergeSort fun a b => step b ≤ step a
  let (_, nested) := nest.foldr (init := (0, true)) fun axis (reach, nested) =>
    (reach + (shape[axis] - 1) * step axis, nested && reach < step axis)
  if nested then some nest else none

private def lowerScatterAdd
    (d : DType)
    (raw : Shape)
    {shape : Shape}
    (into : View shape)
    (source : BufferView shape)
  : LowerM I BufferId := do
  -- A source with no elements lands none, and may view a buffer too empty to bind.
  if shape.numel == 0 then
    let zero : d.Host := Datatype.zero
    emitElementwise d #[(.const zero : ScalarOp raw)]
  else
    let some nest := nestOf into
      | throw "scatter: the view has an axis that steps no further than the ones inside it reach"
    emitElementwise d (shape := raw) #[.scatter d source into nest]

/--
A kernel adds to 32-bit words alone, which are all WGSL has atomics for, so it sums 16-bit floats
as `f32`.
-/
private def lowerScatterAddAt
    (d : DType)
    (raw : Shape)
    {shape : Shape}
    (values indices : BufferView shape)
  : LowerM I BufferId := do
  let summed := if d == .f16 then .f32 else d
  let expr := #[← emitLoad d values, .convert .value summed 0, ← emitLoad .i32 indices]
  let sums ← emitBuffer (.tensor summed raw) (some (.scatter expr 1 2 · raw.numel))
  if d == .f16 then
    emitElementwise d #[← emitLoad summed (BufferView.whole sums raw), .convert .value d 0]
  else pure sums

--
-- Control flow as blocks
--

/-- End the block being lowered with `exit`, and return its index. -/
private def endBlock (exit : Exit) : LowerM I Nat :=
  modifyGet fun lowered =>
    let block := { params := lowered.params, stop := lowered.steps.size, exit }
    (lowered.blocks.size, { lowered with blocks := lowered.blocks.push block, params := #[] })

/--
Run `thunk` before the block being lowered, if it may not have run. What it reads is made in blocks
before that one, as it was deferred at the end of one.
-/
private def demand (thunk : Nat) : LowerM I Unit :=
  modify fun lowered =>
    if lowered.ran.contains thunk then lowered else
    let block := { params := lowered.params, stop := lowered.start, exit := .demand thunk }
    { lowered with
      blocks := lowered.blocks.push block, params := #[], ran := thunk :: lowered.ran }

/-- Do `lower`, whose blocks may not run before what is lowered next. -/
private def aside {α : Type} (lower : LowerM I α) : LowerM I α := do
  let { ran, .. } ← get
  let result ← lower
  modify ({ · with ran })
  pure result

/-- What `x` reads, once that is made. -/
private def Env.view {Γ : Context} (env : Env Γ) {ty : Ty}
  : Var Γ ty → LowerM I (BufferView ty.shape)
  | .read (raw := raw) binder out view inRange => do
    let { buffers, thunk } := HList.get env binder
    if let some thunk := thunk then demand thunk
    pure { raw, buffer := buffers.get out, view, inRange }

private def Env.views {Γ : Context} (env : Env Γ) {tys : List Ty} (vars : Vars Γ tys)
  : LowerM I (Views tys) :=
  vars.toHList.mapM env.view

/-- A parameter for each entry of `tys`, in order, at the start of the block being lowered. -/
private def emitParams : (tys : List Ty) → LowerM I (Buffers tys)
  | [] => pure .nil
  | ty :: rest => do
    let param ← emitBuffer ty none
    modify fun lowered => { lowered with params := lowered.params.push param }
    pure (.cons param (← emitParams rest))

/--
A whole buffer for each view, for another block to read: what a view broadcasts or reads out of
order is copied into a buffer first.
-/
private def wholeBuffers {tys : List Ty} (views : Views tys) : LowerM I (Buffers tys) :=
  views.mapM fun {ty} view => wholeBuffer ty.dtype view

/-- End the block being lowered with a jump to `target` that passes `views` on. -/
private def jumpTo {tys : List Ty} (target : Nat) (views : Views tys) : LowerM I Nat := do
  endBlock (.jump target ((← wholeBuffers views).toList id).toArray)

/-- Point the exit of `block` at `target`, which was not known when it ended. -/
private def retarget (block target : Nat) : LowerM I Unit :=
  modify fun lowered =>
    { lowered with
      blocks := lowered.blocks.modify block fun found =>
        { found with
          exit := match found.exit with
            | .jump _ args => .jump target args
            | .jumpIfZero cond _ => .jumpIfZero cond target
            | .defer _ => .defer target
            | exit => exit } }

/--
Blocks that end in a jump whose target is not known yet: to the block that goes on with what they
pass. None if nothing gets there, as after a loop that never stops.
-/
private abbrev Jumps := List Nat

/-- Start a block with a parameter for each of `tys`, and point `jumps` at it, if there are any. -/
private def join (tys : List Ty) (jumps : Jumps) : LowerM I (Option (Buffers tys)) := do
  if jumps.isEmpty then
    pure none
  else
    let target := (← get).blocks.size
    for block in jumps do
      retarget block target
    pure (some (← emitParams tys))

/-- Test `flag` at the end of the block being lowered, and go on in `ifNonzero` or in `ifZero`. -/
private def test (flag : BufferView #[]) (ifNonzero ifZero : LowerM I Jumps)
  : LowerM I Jumps := do
  let test ← endBlock (.jumpIfZero (← wholeBuffer .i32 flag) 0)
  let fromNonzero ← aside ifNonzero
  -- Where the arm for a zero flag starts is known once the other is lowered.
  retarget test (← get).blocks.size
  pure (fromNonzero ++ (← aside ifZero))

/--
What a loop's body does last: goes back to its first block, `header`, with the next state, or on
with the last one. A flag that is known is not computed.
-/
private def goRound
    (header : Nat)
    {state : List Ty}
  : Views (.tensor .i32 #[] :: state) → LowerM I Jumps
  | .cons flag next => do
    let again : LowerM I Jumps := do
      let _ ← jumpTo header next
      pure []
    let stop : LowerM I Jumps := do pure [← jumpTo 0 next]
    match ← constantOf .i32 flag with
    | some known => if known != 0 then again else stop
    | none => test flag again stop

/-- Whether `results` are what the innermost binder made, from the one at `place` on. -/
private def areInnermost {Γ : Context} {frame : Frame}
  : {tys : List Ty} → Vars (frame :: Γ) tys → (place : Nat) → Bool
  | _, .nil, place => place == frame.tys.length
  | _, .cons (.read .head out view _) rest, place =>
    out.position == place && view.dense && areInnermost rest (place + 1)
  | _, .cons _ _, _ => false

/-- Whether all that `block` does is return what the innermost binder made. -/
private def returnsAll {Γ : Context} {made outs : List Ty}
  : Glean.Block ({ tys := made } :: Γ) outs → Option (PLift (made = outs))
  | .return results =>
    if same : made = outs then if areInnermost results 0 then some ⟨same⟩ else none else none
  | .let_ .. | .lazy .. => none

mutual
  /-- Lower `op`, and return the buffers of what it makes, unless nothing goes on from it. -/
  private partial def lowerOp {Γ : Context} (env : Env Γ)
    : {made : List Ty} → Op Var Glean.Block Γ made → LowerM I (Option (Buffers made))
    | _, .literal (d := d) (shape := shape) value =>
      one (emitBuffer (.tensor d shape) (some (.literal value)))
    | _, .coordinate axis => one (emitElementwise .i32 #[.coord axis])
    | _, .copy (d := d) x => one do emitElementwise d #[← load x]
    | _, .unary (d := d) f x => one do emitElementwise d #[← load x, .unary f 0]
    | _, .binary (d := d) f x y => one do emitElementwise d #[← load x, ← load y, .binary f 0 1]
    | _, .lt x y => one do emitElementwise .i32 #[← load x, ← load y, .lt 0 1]
    | _, .select (d := d) mask x y =>
      one do emitElementwise d #[← load mask, ← load x, ← load y, .select 0 1 2]
    | _, .convert how d x => one do emitElementwise d #[← load x, .convert how d 0]
    | _, .reduce (d := d) f axis x => one do lowerReduce d f axis (← env.view x)
    | _, .gather (d := d) (raw := raw) x indices => one do
      let buffer ← wholeBuffer d (← env.view x)
      emitElementwise d #[← load indices, .gather d buffer raw.numel 0]
    | _, .scatterAdd (d := d) (raw := raw) into _ x => one do
      lowerScatterAdd d raw into (← env.view x)
    | _, .scatterAddAt (d := d) (raw := raw) x indices => one do
      let indices ← env.view indices
      lowerScatterAddAt d raw (← env.view x) indices
    | made, .branch flag ifNonzero ifZero => do
      let leave (views : Views made) : LowerM I Jumps := do pure [← jumpTo 0 views]
      join made (← test (← env.view flag) (lowerBlock env leave ifNonzero)
        (lowerBlock env leave ifZero))
    | state, .loop _ init body => do
      let entry ← jumpTo 0 (← env.views init)
      let header := entry + 1
      retarget entry header
      let start ← emitParams state
      join state (← lowerBlock (.cons { buffers := start } env) (goRound header) body)
  where
    load {ty : Ty} (x : Var Γ ty) : LowerM I (ScalarOp ty.shape) := do
      emitLoad ty.dtype (← env.view x)
    one {ty : Ty} (buffer : LowerM I BufferId) : LowerM I (Option (Buffers [ty])) := do
      pure (some (.cons (← buffer) .nil))

  /-- Lower `block`, and `leave` with its results. A branch that it ends in leaves from each arm. -/
  private partial def lowerBlock
      {Γ : Context}
      {outs : List Ty}
      (env : Env Γ)
      (leave : Views outs → LowerM I Jumps)
    : Glean.Block Γ outs → LowerM I Jumps
    | .return results => do leave (← env.views results)
    | .let_ (.branch flag ifNonzero ifZero) rest => do
      match returnsAll rest with
      | some ⟨same⟩ =>
        test (← env.view flag) (lowerBlock env leave (same ▸ ifNonzero))
          (lowerBlock env leave (same ▸ ifZero))
      | none => goOn env leave (.branch flag ifNonzero ifZero) rest
    | .let_ op rest => goOn env leave op rest
    | .lazy value rest => do lowerBlock (.cons (← lowerLazy env value) env) leave rest

  private partial def goOn
      {Γ : Context}
      {made outs : List Ty}
      (env : Env Γ)
      (leave : Views outs → LowerM I Jumps)
      (op : Op Var Glean.Block Γ made)
      (rest : Glean.Block ({ tys := made } :: Γ) outs)
    : LowerM I Jumps := do
    let some buffers ← lowerOp env op | pure []
    lowerBlock (.cons { buffers } env) leave rest

  /-- Lower `value` as a thunk, and return what that makes. -/
  private partial def lowerLazy {Γ : Context} {made : List Ty} (env : Env Γ)
      (value : Glean.Block Γ made)
    : LowerM I (Made made) := do
    let defer ← endBlock (.defer 0)
    let buffers ← aside do
      let some views ← lowerThrough env value | throw "lower: a value takes a loop with no end"
      let buffers ← wholeBuffers views
      let _ ← endBlock (.resume (buffers.toList id).toArray)
      pure buffers
    retarget defer (← get).blocks.size
    pure { buffers, thunk := some (defer + 1) }

  /-- Lower `block` in the block being lowered, and return the views of its results. -/
  private partial def lowerThrough {Γ : Context} {outs : List Ty} (env : Env Γ)
    : Glean.Block Γ outs → LowerM I (Option (Views outs))
    | .return results => do pure (some (← env.views results))
    | .let_ op rest => do
      let some buffers ← lowerOp env op | pure none
      lowerThrough (.cons { buffers } env) rest
    | .lazy value rest => do lowerThrough (.cons (← lowerLazy env value) env) rest
end

--
-- The lowering entry points
--

/-- Lower the graph of a program into a pruned `Program` of fused kernels. -/
private def Program.lower
    {O : (DType → Shape → Type) → Type}
    [PyTree O]
    (block : Glean.Block (ProgramScope I) (PyTree.tys O))
  : Except String (Program I O) := do
  let build : LowerM I (O fun _ shape => BufferView shape) := do
    let inputs : I (fun _ _ => BufferId) ←
      PyTree.generateM fun d shape pos => emitBuffer (.tensor d shape) (some (.input pos))
    let some outputs ← lowerThrough (.cons { buffers := PyTree.leaves inputs } .nil) block
      | throw "lower: the program never ends"
    let _ ← endBlock .done
    pure (PyTree.ofLeaves outputs)
  let (outputs, lowered) ← build.run {}
  let program : Program I O :=
    { buffers := lowered.buffers, steps := lowered.steps, blocks := lowered.blocks, outputs }
  -- What nothing reads still has a step: an input, a value that a constant replaced, or a result.
  let live := program.compact
  pure live.fuse

/-- The graph of `f`, a program with inputs `I`, lowered into a `Program`. -/
def Program.stage
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (f : I (Tensor (ProgramScope I)) → O (Tensor (ProgramScope I)))
  : Except String (Program I O) := do
  let some block := graphOf f | throw "graph: an op is bound nowhere"
  Program.lower block

end Glean.Lower

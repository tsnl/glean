import Glean.Lower.IR
import Glean.Basic

namespace Glean.Lower

--
-- Structural lowering from first-order `Term` to `Program`
--

/-- The view that holds each variable in scope. -/
private abbrev LowerEnv : List Ty → Type :=
  HList fun ty => View ty.shape

/--
A kernel of the block being lowered, which later steps may still join: it writes every buffer it
computes until the block ends. `after` names the kernels of the block that must run before it,
which are those whose buffers it loads, and theirs. `last` is the newest buffer it computes.
-/
private structure Open (In : DType → Shape → Type) where
  step : Step In
  after : List Nat
  last : BufferId

/--
The buffers, steps and blocks lowered so far: a step emitted now joins the block not yet ended,
whose parameters are `params`. `kernels` holds that block's kernels, each named by its index, and
nothing where one has joined another. `uses` counts the reads of each buffer that the term has yet
to lower. What ends a block leaves its reads counted, so as the block ends a count says whether
anything after it reads the buffer.
-/
private structure Lowered (I : (DType → Shape → Type) → Type) [PyTree I] where
  buffers : Array Ty := #[]
  steps : Array (Step (PyTree.Pos I)) := #[]
  blocks : Array Block := #[]
  params : Array BufferId := #[]
  kernels : Array (Option (Open (PyTree.Pos I))) := #[]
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

--
-- Kernels
--

/-!
Lowering partitions a block's steps into kernels as it emits them, then sequences the kernels as
the block ends. A kernel computes its steps over one space, each reading another only at the
element it is at, as a local, so it computes no element twice. What a step reads through any other
view is a buffer, which the kernel that makes it must write first. So a step may join a kernel
only if no path from that kernel to the step leaves the kernel: a kernel never runs both before and
after another.
-/

/-- How many buffers a kernel may bind: WebGPU's default limit for one shader stage. -/
private def maxBindings : Nat := 8

/--
The instructions of `expr` added to `into`, a kernel's, and the local of `into` that each local of
`expr` became. `made` gives the local of each buffer the kernel computes, so a load of one of them
at the element it is at becomes that local, which is what fuses a step into the kernel. A load of
a view that `into` loads already becomes that load. Any other instruction is added, with its
operands renumbered.
-/
private def appendExpr
    {shape : Shape}
    (into : Expr shape)
    (made : Array Write)
    (expr : Expr shape)
  : Expr shape × Array LocalId :=
  expr.foldl (init := (into, #[])) fun (into, map) inst =>
    match inst with
    | .load _ view =>
      let computed := if view.contiguous then made.find? (·.buffer == view.buffer) else none
      let same : ScalarOp shape → Bool
        | .load _ loaded => loaded.buffer == view.buffer && AxisMap.beq loaded.axes view.axes
        | _ => false
      match computed, into.findIdx? same with
      | some computed, _ => (into, map.push computed.value)
      | none, some loaded => (into, map.push loaded)
      | none, none => (into.push inst, map.push into.size)
    | inst => (into.push (inst.remapLocals (map.getD · 0)), map.push into.size)

/-- What a kernel computes in `shape`, the space it writes in, and the kernel it is part of. -/
private structure Final (In : DType → Shape → Type) (shape : Shape) where
  expr : Expr shape
  writes : Array Write
  rebuild : Expr shape → Array Write → Step In

/-- `final` computing `expr` too, and writing `writes` of its locals. -/
private def Final.append
    {In : DType → Shape → Type}
    {shape : Shape}
    (final : Final In shape)
    (expr : Expr shape)
    (writes : Array Write)
  : Final In shape :=
  let (into, map) := appendExpr final.expr final.writes expr
  { final with expr := into, writes := final.writes ++ writes.map (·.remap map) }

/-- What `kernel` computes where it writes, if that is `shape`: its own, or its epilogue's. -/
private def Step.final {In : DType → Shape → Type} (shape : Shape)
  : Step In → Option (Final In shape)
  | .elementwise (shape := over) expr writes =>
    if h : over = shape then some ⟨h ▸ expr, writes, fun expr writes => .elementwise expr writes⟩
    else none
  | .reduce (inputShape := inputShape) body folded operator axis epilogue writes =>
    if h : inputShape.eraseAxis axis = shape then
      some ⟨h ▸ epilogue, writes, fun epilogue => .reduce body folded operator axis (h ▸ epilogue)⟩
    else none
  | _ => none

/-- The block's kernels, each with its name. -/
private def named {In : DType → Shape → Type} (kernels : Array (Option (Open In)))
  : List (Nat × Open In) :=
  kernels.zipIdx.toList.filterMap fun (kernel, id) => kernel.map (id, ·)

/--
How many buffers `step` binds at most: those it loads, and those of its own that `read` says
something outside it reads.
-/
private def bindings {In : DType → Shape → Type} (read : BufferId → Bool) (step : Step In) : Nat :=
  step.loadBuffers.size + (step.made.filter read).size

/--
`lowered` once a step computing `expr` over `shape` into `buffer` joins the block's kernels. In
order of preference it joins, as one kernel, those it reads only at the element it is at, with one
reduction at most; a kernel over its space that it does not read; or none. A kernel that another
it reads must run after is not one it can join.
-/
private def Lowered.joinElementwise
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    {shape : Shape}
    (lowered : Lowered I)
    (expr : Expr shape)
    (buffer : BufferId)
  : Lowered I :=
  let kernels := named lowered.kernels
  let read := kernels.filter fun (_, kernel) => kernel.step.made.any expr.loadBuffers.contains
  let free (id : Nat) := read.all fun (other, kernel) => other == id || !kernel.after.contains id
  let fuse (joined : List (Nat × Final (PyTree.Pos I) shape)) : Step (PyTree.Pos I) :=
    let start : Final (PyTree.Pos I) shape := match joined with
      | (_, first) :: _ => first
      | [] => ⟨#[], #[], fun expr writes => .elementwise expr writes⟩
    let fused := (joined.drop 1).foldl (fun fused (_, final) =>
      fused.append final.expr final.writes) start
    let fused := fused.append expr #[⟨buffer, expr.size - 1⟩]
    fused.rebuild fused.expr fused.writes
  let fits (joined : List (Nat × Final (PyTree.Pos I) shape)) :=
    let outside (made : BufferId) := lowered.uses.getD made 0 > 0 ||
      kernels.any fun (id, kernel) =>
        !joined.any (·.1 == id) && kernel.step.loadBuffers.contains made
    bindings outside (fuse joined) ≤ maxBindings
  let candidate (reads : Bool) : Nat × Open (PyTree.Pos I) → Option (Nat × Bool × Final _ shape)
    | (id, kernel) =>
      if read.any (·.1 == id) == reads && free id &&
          kernel.step.made.all expr.loadsInPlace then
        (kernel.step.final shape).map (id, kernel.step matches .reduce .., ·)
      else none
  let joinable := kernels.filterMap (candidate true)
  let ordered := ((joinable.filter (·.2.1)).take 1 ++ joinable.filter (!·.2.1)).map
    fun (id, _, final) => (id, final)
  let joined := ordered.foldl (init := []) fun joined kernel =>
    if fits (joined ++ [kernel]) then joined ++ [kernel] else joined
  -- A kernel it does not read is worth joining if both read one buffer, and costs nothing if both
  -- wait on the same kernels: otherwise each would wait on what only the other needs.
  let waitsOn := (read.flatMap fun (id, kernel) => id :: kernel.after).eraseDups
  let sibling := (kernels.filterMap (candidate false)).findSome? fun (id, _, final) =>
    let kernel := kernels.lookup id
    let shares := kernel.any (·.step.loadBuffers.any expr.loadBuffers.contains)
    let together := kernel.any fun kernel =>
      waitsOn.all kernel.after.contains && kernel.after.all waitsOn.contains
    if shares && together && fits [(id, final)] then some [(id, final)] else none
  let joined := if joined.isEmpty then sibling.getD [] else joined
  let isJoined (id : Nat) := joined.any (·.1 == id)
  let name := (joined.head?.map (·.1)).getD lowered.kernels.size
  let before := (read.filter (!isJoined ·.1)).flatMap fun (id, kernel) => id :: kernel.after
  let after := ((kernels.filter (isJoined ·.1)).flatMap (·.2.after) ++ before).eraseDups
  let fused : Open (PyTree.Pos I) := { step := fuse joined, after, last := buffer }
  let renamed := lowered.kernels.mapIdx fun id kernel =>
    if isJoined id then none else kernel.map fun kernel =>
      if kernel.after.any isJoined then
        let renamed := kernel.after.map fun id => if isJoined id then name else id
        { kernel with after := (renamed ++ after).eraseDups }
      else kernel
  let kernels := if name < renamed.size then renamed.set! name (some fused)
    else renamed.push (some fused)
  { lowered with kernels }

/--
`lowered` with a kernel that folds `operand` by `operator` along `axis` into `buffer`. What it
folds moves into its body as the block ends, if nothing else reads it.
-/
private def Lowered.startReduce
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    {inputShape : Shape}
    (lowered : Lowered I)
    (d : DType)
    (operand : ScalarOp inputShape)
    (operator : ReduceOp)
    (axis : Fin inputShape.size)
    (buffer : BufferId)
  : Lowered I :=
  let body : Expr inputShape := #[operand]
  let after := (named lowered.kernels).flatMap fun (id, kernel) =>
    if kernel.step.made.any body.loadBuffers.contains then id :: kernel.after else []
  let step := .reduce body 0 operator axis #[.reduced d] #[⟨buffer, 0⟩]
  let kernel := { step, after := after.eraseDups, last := buffer }
  { lowered with kernels := lowered.kernels.push (some kernel) }

private def ScalarOp.operands {shape : Shape} : ScalarOp shape → List LocalId
  | .op _ args => args.toList
  | .lt a b => [a, b]
  | .select mask ifNonzero ifZero => [mask, ifNonzero, ifZero]
  | _ => []

/-- `expr` with only the locals `roots` need, and where each local went. -/
private def Expr.prune {shape : Shape} (expr : Expr shape) (roots : Array LocalId)
  : Expr shape × Array LocalId :=
  let mark (needed : Array Bool) (local_ : LocalId) := needed.setIfInBounds local_ true
  let needed := expr.zipIdx.foldr (init := roots.foldl mark (Array.replicate expr.size false))
    fun (inst, index) needed =>
      if needed[index]! then inst.operands.foldl mark needed else needed
  expr.zipIdx.foldl (init := (#[], #[])) fun (kept, map) (inst, index) =>
    if needed[index]! then (kept.push (inst.remapLocals (map.getD · 0)), map.push kept.size)
    else (kept, map.push 0)

/--
`kernels` once reduction `id` has taken into its body what it can of the element-wise kernel that
makes what it folds: each value that only the body reads, with the loads and constants those
need. A value the body needs that something else reads too stays where it is, and the body loads
its buffer.
-/
private def absorb
    {In : DType → Shape → Type}
    (uses : Array Nat)
    (kernels : Array (Option (Open In)))
    (id : Nat)
  : Array (Option (Open In)) := Id.run do
  let some reduction := kernels[id]?.join | return kernels
  let .reduce (inputShape := inputShape) body _ operator axis epilogue writes := reduction.step
    | return kernels
  let some (ScalarOp.load _ view) := body[0]? | return kernels
  unless body.size == 1 && view.contiguous do return kernels
  let some source := kernels.findIdx? (·.any (·.step.made.contains view.buffer)) | return kernels
  let some maker := kernels[source]?.join | return kernels
  let .elementwise (shape := over) expr made := maker.step | return kernels
  if h : over = inputShape then
    let bufferOf (value : LocalId) := (made.find? (·.value == value)).map (·.buffer)
    let some root := (made.find? (·.buffer == view.buffer)).map (·.value) | return kernels
    let readOutside (buffer : BufferId) := uses.getD buffer 0 > 0 ||
      kernels.zipIdx.any fun (kernel, other) =>
        other != source && !(other == id && buffer == view.buffer) &&
          kernel.any (·.step.loadBuffers.contains buffer)
    let users (value : LocalId) := (List.range expr.size).filter fun user =>
      (expr[user]?.map (·.operands.contains value)).getD false
    -- From what is folded back to the loads: a value moves if all that read it have moved.
    let start := (Array.replicate expr.size false, (Array.replicate expr.size false).set! root true)
    let (moved, needed) := (List.range (root + 1)).reverse.foldl (init := start)
      fun (moved, needed) value =>
        match needed[value]!, bufferOf value, expr[value]? with
        | true, some buffer, some inst =>
          if (users value).all (moved[·]!) && !readOutside buffer then
            (moved.set! value true, inst.operands.foldl (·.set! · true) needed)
          else (moved, needed)
        | _, _, _ => (moved, needed)
    unless moved[root]! do return kernels
    let dtypes := expr.dtypes
    let (taken, map) := (List.range (root + 1)).foldl
      (init := ((#[] : Expr inputShape), Array.replicate expr.size 0)) fun (taken, map) value =>
        match needed[value]!, expr[value]?, bufferOf value with
        | true, some inst, some buffer =>
          let inst : ScalarOp inputShape :=
            if moved[value]! then (h ▸ inst).remapLocals (map.getD · 0)
            else .load (dtypes.getD value .f32) (View.mkOfAxes buffer (.id inputShape))
          (taken.push inst, map.set! value taken.size)
        | true, some inst, none => (taken.push (h ▸ inst), map.set! value taken.size)
        | _, _, _ => (taken, map)
    let step : Step In := .reduce taken (map.getD root 0) operator axis epilogue writes
    let others (buffer : BufferId) := uses.getD buffer 0 > 0 ||
      kernels.zipIdx.any fun (kernel, other) =>
        other != id && kernel.any (·.step.loadBuffers.contains buffer)
    unless bindings others step ≤ maxBindings do return kernels
    let left := made.filter (!moved[·.value]!)
    let (kept, keptMap) := expr.prune (left.map (·.value))
    let rest : Option (Open In) :=
      if left.isEmpty then none
      else some { maker with step := .elementwise kept (left.map (·.remap keptMap)) }
    return (kernels.set! source rest).set! id (some { reduction with step })
  else return kernels

/-- `kernel` writing only its buffers that `read` says something reads, if any. -/
private def Step.writing {In : DType → Shape → Type} (read : BufferId → Bool)
  : Step In → Option (Step In)
  | .elementwise expr writes =>
    let writes := writes.filter (read ·.buffer)
    if writes.isEmpty then none else some (.elementwise expr writes)
  | .reduce body folded operator axis epilogue writes =>
    let writes := writes.filter (read ·.buffer)
    if writes.isEmpty then none else some (.reduce body folded operator axis epilogue writes)
  | step => some step

/-- `steps` in an order where each comes after those that make what it loads. -/
private def sequence {In : DType → Shape → Type} (steps : List (Step In)) : Array (Step In) :=
  let ready (waiting : List (Step In)) (step : Step In) :=
    waiting.all fun other => !other.made.any step.loadBuffers.contains
  (List.range steps.length).foldl (init := (steps, #[])) (fun (waiting, placed) _ =>
    match waiting.find? (ready waiting) with
    | some step => (waiting.filter (!·.made == step.made), placed.push step)
    | none => (waiting, placed)) |>.2

/--
The block's kernels as steps, in the order they run: that in which the term completes them,
where what each loads allows. Each reduction first takes into its body what only it reads, and
each kernel writes the buffers that another kernel loads or that something after the block reads.
-/
private def Lowered.sequenced
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (lowered : Lowered I)
  : Array (Step (PyTree.Pos I)) :=
  let kernels := (List.range lowered.kernels.size).foldl (absorb lowered.uses) lowered.kernels
  let steps := ((named kernels).map (·.2)).mergeSort (·.last ≤ ·.last) |>.map (·.step)
  let read (buffer : BufferId) := lowered.uses.getD buffer 0 > 0 ||
    steps.any (·.loadBuffers.contains buffer)
  let steps := steps.filterMap (·.writing read)
  -- How long a chain of kernels waits on each one: the longest waits least.
  let waiting := (List.range steps.length).foldl (init := steps.map fun _ => 0) fun waiting _ =>
    steps.map fun step =>
      ((steps.zip waiting).filterMap fun (other, chain) =>
        if step.made.any other.loadBuffers.contains then some (chain + 1) else none).foldl max 0
  sequence (((steps.zip waiting).mergeSort (·.2 ≥ ·.2)).map (·.1))

/-- A new buffer of `ty`, which the kernels `join` gives compute. -/
private def emitKernel
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (ty : Ty)
    (join : Lowered I → BufferId → Lowered I)
  : LowerM I (View ty.shape) :=
  modifyGet fun lowered =>
    let buffer := lowered.buffers.size
    let lowered :=
      { lowered with buffers := lowered.buffers.push ty, uses := lowered.uses.push 0 }
    (View.mkOfAxes buffer (.id ty.shape), join lowered buffer)

/-- A buffer holding the last local of `expr` at each element of `shape`. -/
private def emitElementwise
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (d : DType)
    {shape : Shape}
    (expr : Expr shape)
  : LowerM I (View shape) :=
  emitKernel (.tensor d shape) (·.joinElementwise expr)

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
      emitKernel (.tensor d outShape) (·.startReduce d operand operator axis)

--
-- Control flow as blocks
--

/-- End the block being lowered with `exit`, after its kernels, and return its index. -/
private def endBlock
    {I : (DType → Shape → Type) → Type}
    [PyTree I]
    (exit : Exit)
  : LowerM I Nat :=
  modifyGet fun lowered =>
    let steps := lowered.steps ++ lowered.sequenced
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
    readAll operands
    let view ← lowerPrim p operands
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

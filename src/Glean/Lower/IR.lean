import Glean.Basic

namespace Glean.Lower

--
-- Memory layout
--

/-- A valid multi-dimensional coordinate into `shape`. -/
abbrev Index (shape : Shape) :=
  (i : Fin shape.size) → Fin shape[i]

/-- Strided memory layout reading a `shape`-shaped logical view from a flat buffer. -/
structure Accessor (shape : Shape) where
  offset : Nat
  pitch : Vector Nat shape.size

def Accessor.linearIndex
    {shape : Shape}
    (acc : Accessor shape)
    (idx : Index shape)
  : Nat :=
  Fin.foldl shape.size (fun sum i => sum + (idx i).val * acc.pitch[i]) acc.offset

def Accessor.contiguous (shape : Shape) : Accessor shape where
  offset := 0
  pitch := Vector.ofFn fun i => shape.tailNumel (i.val + 1)

def Accessor.ofAxes {raw shape : Shape} (m : AxisMap raw shape) : Accessor shape where
  offset := 0
  pitch := Vector.ofFn fun i =>
    Fin.foldl raw.size
      (fun sum j => if m.axes[j] == i then sum + raw.tailNumel (j.val + 1) else sum) 0

--
-- Lowered program IR
--

abbrev BufferId := Nat
abbrev LocalId := Nat

/-- A strided view into lowered buffer `buffer`, carrying its exact axis map for fusion. -/
structure View (shape : Shape) where
  raw : Shape
  buffer : BufferId
  axes : AxisMap raw shape
  accessor : Accessor shape
  contiguous : Bool

def View.mkOfAxes
    {raw shape : Shape}
    (buffer : BufferId)
    (axes : AxisMap raw shape)
  : View shape :=
  { raw
    buffer
    axes
    accessor := Accessor.ofAxes axes
    contiguous := axes.isIdentity }

def View.compose
    {mid out : Shape}
    (outer : AxisMap mid out)
    (inner : View mid)
  : View out :=
  View.mkOfAxes inner.buffer (outer.compose inner.axes)

/--
One SSA instruction inside a kernel, evaluated at the current coordinate of `shape`. Each has a
dtype: a load, a constant and the reduced value say theirs, an operator has that of its operands,
`lt` makes an `i32` mask, and `select` has the dtype of the values it picks between.
-/
inductive ScalarOp (shape : Shape) where
  | load (dtype : DType) (view : View shape)
  | const {dtype : DType} (value : dtype.Host)
  | reduced (dtype : DType)
  | op {k : Nat} (operator : Op k) (args : Fin k → LocalId)
  | lt (a b : LocalId)
  | select (mask ifNonzero ifZero : LocalId)

/-- A flat SSA sequence of scalar ops, each a local named by its index. -/
abbrev Expr (shape : Shape) := Array (ScalarOp shape)

/-- The dtype of each local of `expr`. -/
def Expr.dtypes {shape : Shape} (expr : Expr shape) : Array DType :=
  expr.foldl (init := #[]) fun dtypes inst =>
    dtypes.push <| match inst with
      | .load dtype _ | .const (dtype := dtype) _ | .reduced dtype => dtype
      | .op (k := k) _ args => if h : 0 < k then dtypes[args ⟨0, h⟩]?.getD .f32 else .f32
      | .lt _ _ => .i32
      | .select _ ifNonzero _ => dtypes[ifNonzero]?.getD .f32

def ScalarOp.remapLocals
    {shape : Shape}
    (f : LocalId → LocalId)
  : ScalarOp shape → ScalarOp shape
  | .op operator args => .op operator (fun i => f (args i))
  | .lt a b => .lt (f a) (f b)
  | .select mask ifNonzero ifZero => .select (f mask) (f ifNonzero) (f ifZero)
  | inst => inst

def ScalarOp.operands {shape : Shape} : ScalarOp shape → List LocalId
  | .op (k := k) _ args => List.ofFn (n := k) args
  | .lt a b => [a, b]
  | .select mask ifNonzero ifZero => [mask, ifNonzero, ifZero]
  | _ => []

/-- `expr` with only the locals `roots` need, and where each local went. -/
def Expr.prune {shape : Shape} (expr : Expr shape) (roots : Array LocalId)
  : Expr shape × Array LocalId :=
  let mark (needed : Array Bool) (local_ : LocalId) := needed.setIfInBounds local_ true
  let needed := expr.zipIdx.foldr (init := roots.foldl mark (Array.replicate expr.size false))
    fun (inst, index) needed =>
      if needed[index]! then inst.operands.foldl mark needed else needed
  expr.zipIdx.foldl (init := (#[], #[])) fun (kept, map) (inst, index) =>
    if needed[index]! then (kept.push (inst.remapLocals (map.getD · 0)), map.push kept.size)
    else (kept, map.push 0)

/-- The buffers `expr` loads, each with its dtype. -/
def Expr.loads {shape : Shape} (expr : Expr shape) : Array (BufferId × DType) :=
  expr.foldl (init := #[]) fun acc inst =>
    match inst with
    | .load dtype view =>
      if acc.any (·.1 == view.buffer) then acc else acc.push (view.buffer, dtype)
    | _ => acc

def Expr.loadBuffers {shape : Shape} (expr : Expr shape) : Array BufferId :=
  expr.loads.map (·.1)

def Expr.allContiguous {shape : Shape} (expr : Expr shape) : Bool :=
  expr.all fun
    | .load _ view => view.contiguous
    | _ => true

/-- Whether every load of `buffer` reads the element of it that `expr` is evaluated at. -/
def Expr.loadsInPlace
    {shape : Shape}
    (expr : Expr shape)
    (buffer : BufferId)
  : Bool :=
  expr.all fun
    | .load _ view => view.buffer != buffer || view.contiguous
    | _ => true

/-- A buffer that a kernel step writes: at each element of the step's space, its local `value`. -/
structure Write where
  buffer : BufferId
  value : LocalId

/--
One step of a program, which makes the buffers it names. The host writes an `input` before each
run, and a `literal` is a constant. A kernel step computes each of its `writes` over one space:
`elementwise` at each element of `shape`, and `reduce` at each element of `inputShape` without
`axis`, where `epilogue` reads as `.reduced` the fold by `operator` of `body`'s local `folded`
along `axis`. Each buffer a kernel step writes has the shape of its space.
-/
inductive Step (In : DType → Shape → Type) where
  | input {d : DType} {shape : Shape} (name : In d shape) (buffer : BufferId)
  | literal {d : DType} {shape : Shape} (value : Data d shape) (buffer : BufferId)
  | elementwise {shape : Shape} (expr : Expr shape) (writes : Array Write)
  | reduce
      {inputShape : Shape}
      (body : Expr inputShape)
      (folded : LocalId)
      (operator : ReduceOp)
      (axis : Fin inputShape.size)
      (epilogue : Expr (inputShape.eraseAxis axis))
      (writes : Array Write)

/-- The buffers `step` makes. -/
def Step.made {In : DType → Shape → Type} : Step In → Array BufferId
  | .input _ buffer | .literal _ buffer => #[buffer]
  | .elementwise _ writes | .reduce _ _ _ _ _ writes => writes.map (·.buffer)

/-- The buffers `step` loads, each with its dtype. -/
def Step.loads {In : DType → Shape → Type} : Step In → Array (BufferId × DType)
  | .input .. | .literal .. => #[]
  | .elementwise expr _ => expr.loads
  | .reduce (inputShape := inputShape) body _ _ axis epilogue _ =>
    -- A reduction over an empty axis never runs its body.
    let bodyLoads := if inputShape[axis] == 0 then #[] else body.loads
    epilogue.loads.foldl (init := bodyLoads) fun acc load =>
      if acc.any (·.1 == load.1) then acc else acc.push load

def Step.loadBuffers {In : DType → Shape → Type} (step : Step In) : Array BufferId :=
  step.loads.map (·.1)

def remapWrites (map : Array LocalId) (writes : Array Write) : Array Write :=
  writes.map fun write => { write with value := map.getD write.value 0 }

/-- `step` making only the buffers `demanded` says, and computing only what they need, if any. -/
def Step.prune {In : DType → Shape → Type} (demanded : BufferId → Bool)
  : Step In → Option (Step In)
  | .elementwise expr writes => do
    let writes := writes.filter (demanded ·.buffer)
    if writes.isEmpty then none
    let (expr, map) := expr.prune (writes.map (·.value))
    pure (.elementwise expr (remapWrites map writes))
  | .reduce body folded operator axis epilogue writes => do
    let writes := writes.filter (demanded ·.buffer)
    if writes.isEmpty then none
    let (epilogue, map) := epilogue.prune (writes.map (·.value))
    let (body, bodyMap) := body.prune #[folded]
    pure (.reduce body (bodyMap.getD folded 0) operator axis epilogue (remapWrites map writes))
  | step => if step.made.any demanded then some step else none

/--
Whether `step` reads `buffer` only at the element it is writing, so that a buffer it writes can
replace `buffer` in place if both have one dtype.
-/
def Step.updatesInPlace {In : DType → Shape → Type} (buffer : BufferId) : Step In → Bool
  | .elementwise expr _ => expr.loadsInPlace buffer
  | .reduce body _ _ _ epilogue _ =>
    !body.loadBuffers.contains buffer && epilogue.loadsInPlace buffer
  | _ => false

def _root_.Glean.DType.elemBytes : DType → Nat
  | .f16 => 2
  | _ => 4

/-- The bytes of a buffer of `numel` elements of `d`: a positive multiple of 4, as WebGPU binds. -/
def _root_.Glean.DType.bufferBytes (d : DType) (numel : Nat) : Nat :=
  max 4 ((numel * d.elemBytes + 3) / 4 * 4)

--
-- Blocks
--

/--
How a block ends. A `jump` goes to block `target`, assigning `args` to its parameters in order. A
`jumpIfZero` goes to block `target` if the one element of `cond` is zero, and on to the next
block if not. `done` ends the program, whose outputs are then read.
-/
inductive Exit where
  | jump (target : Nat) (args : Array BufferId)
  | jumpIfZero (cond : BufferId) (target : Nat)
  | done

/-- The blocks that `exit` can lead to from `block`. -/
def Exit.targets (block : Nat) : Exit → List Nat
  | .jump target _ => [target]
  | .jumpIfZero _ target => [block + 1, target]
  | .done => []

/--
A block's parameters, which a jump to it assigns, then its steps, from where the block before it
stops up to `stop`, and how it ends.
-/
structure Block where
  params : Array BufferId
  stop : Nat
  exit : Exit

/--
A staged tensor computation baked into a pruned sequence of steps over buffers of known types, ready
for fusion, interpretation, or GPU compilation.

`blocks` cuts the steps into basic blocks in static single assignment form, the only control flow
being a jump to a block known when the program is lowered. A program without branches or loops is
one block. Each buffer is made by one step or is a parameter of one block. A step reads buffers made
earlier only, and the first jump to a block with parameters is from an earlier block, so each block
comes after all that its steps can read.
-/
structure Program (I O : (DType → Shape → Type) → Type) [PyTree I] where
  buffers : Array Ty
  steps : Array (Step (PyTree.Pos I))
  blocks : Array Block
  outputs : O fun _ shape => View shape

/-- The step `block` starts at. -/
def blockStart (blocks : Array Block) : Nat → Nat
  | 0 => 0
  | block + 1 => (blocks[block]?.map (·.stop)).getD 0

/-- The parameters of block `target`. -/
def paramsOf (blocks : Array Block) (target : Nat) : Array BufferId :=
  (blocks[target]?.map (·.params)).getD #[]

def Program.blockSteps
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    (program : Program I O)
    (block : Nat)
  : Array (Step (PyTree.Pos I)) :=
  program.steps.extract (blockStart program.blocks block) (blockStart program.blocks (block + 1))

/-- The buffers `exit` reads. -/
def Program.exitBuffers
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
  : Exit → List BufferId
  | .jump _ args => args.toList
  | .jumpIfZero cond _ => [cond]
  | .done => PyTree.toList (fun _ _ view => view.buffer) program.outputs

--
-- Compaction
--

/-- Which buffers the exit of some block reads, and no step has to. -/
def Program.readByExits
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
  : Array Bool :=
  program.blocks.foldl (init := Array.replicate program.buffers.size false) fun read block =>
    (program.exitBuffers block.exit).foldl (·.setIfInBounds · true) read

/--
`program` without the steps and writes nothing reads, nor the locals of a kernel that no write it
keeps needs.
-/
def Program.compact
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
  : Program I O :=
  let (_, pruned) := program.steps.foldr (init := (program.readByExits, []))
    fun step (read, pruned) =>
      match step.prune (read.getD · false) with
      | some step => (step.loadBuffers.foldl (·.setIfInBounds · true) read, some step :: pruned)
      | none => (read, none :: pruned)
  -- How many steps before each one stay.
  let before := pruned.foldl (init := #[0]) fun before step =>
    before.push (before.back! + if step.isSome then 1 else 0)
  { program with
    steps := pruned.toArray.filterMap id
    blocks := program.blocks.map fun block => { block with stop := before[block.stop]! } }

end Glean.Lower

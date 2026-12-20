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

def View.remapBuffer {shape : Shape} (f : BufferId → BufferId) (v : View shape) : View shape :=
  { v with buffer := f v.buffer }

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

/-- A flat SSA sequence of scalar ops; the last instruction is the expression's value. -/
abbrev Expr (shape : Shape) := Array (ScalarOp shape)

/-- The dtype of each local of `expr`. -/
def Expr.dtypes {shape : Shape} (expr : Expr shape) : Array DType :=
  expr.foldl (init := #[]) fun dtypes inst =>
    dtypes.push <| match inst with
      | .load dtype _ | .const (dtype := dtype) _ | .reduced dtype => dtype
      | .op (k := k) _ args => if h : 0 < k then dtypes[args ⟨0, h⟩]?.getD .f32 else .f32
      | .lt _ _ => .i32
      | .select _ ifNonzero _ => dtypes[ifNonzero]?.getD .f32

def ScalarOp.reindex
    {mid out : Shape}
    (outer : AxisMap mid out)
  : ScalarOp mid → ScalarOp out
  | .load dtype view => .load dtype (view.compose outer)
  | .const value => .const value
  | .reduced dtype => .reduced dtype
  | .op operator args => .op operator args
  | .lt a b => .lt a b
  | .select mask ifNonzero ifZero => .select mask ifNonzero ifZero

def ScalarOp.remapBuffer
    {shape : Shape}
    (f : BufferId → BufferId)
  : ScalarOp shape → ScalarOp shape
  | .load dtype view => .load dtype (view.remapBuffer f)
  | inst => inst

def ScalarOp.remapLocals
    {shape : Shape}
    (f : LocalId → LocalId)
  : ScalarOp shape → ScalarOp shape
  | .op operator args => .op operator (fun i => f (args i))
  | .lt a b => .lt (f a) (f b)
  | .select mask ifNonzero ifZero => .select (f mask) (f ifNonzero) (f ifZero)
  | inst => inst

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

/--
One lowered operation of dtype `d` whose operands refer to earlier buffer ids. A `param` computes
nothing: it is a parameter of the block it starts, and holds what the last jump to that block
assigned it.
-/
inductive LowerOp (In : DType → Shape → Type) (d : DType) : Shape → Type where
  | input {shape : Shape} (name : In d shape) : LowerOp In d shape
  | literal {shape : Shape} (value : Data d shape) : LowerOp In d shape
  | param {shape : Shape} : LowerOp In d shape
  | elementwise {shape : Shape} (expr : Expr shape) : LowerOp In d shape
  | reduce
      {inputShape : Shape}
      (body : Expr inputShape)
      (operator : ReduceOp)
      (axis : Fin inputShape.size)
      (inputStrides : Vector Nat inputShape.size)
      (axisDim : Nat)
      (innerStride : Nat)
      (epilogue : Expr (inputShape.eraseAxis axis))
    : LowerOp In d (inputShape.eraseAxis axis)

/-- The buffers `op` loads, each with its dtype. -/
def LowerOp.loads
    {In : DType → Shape → Type}
    {d : DType}
    {shape : Shape}
  : LowerOp In d shape → Array (BufferId × DType)
  | .input _ => #[]
  | .literal _ => #[]
  | .param => #[]
  | .elementwise expr => expr.loads
  | .reduce body _ _ _ _ _ epilogue =>
    epilogue.loads.foldl (init := body.loads) fun acc load =>
      if acc.any (·.1 == load.1) then acc else acc.push load

def LowerOp.loadBuffers
    {In : DType → Shape → Type}
    {d : DType}
    {shape : Shape}
    (op : LowerOp In d shape)
  : Array BufferId :=
  op.loads.map (·.1)

/--
Whether `op` reads `buffer` only at the element it is writing, so that its output can replace
`buffer` in place if both have one dtype.
-/
def LowerOp.updatesInPlace
    {In : DType → Shape → Type}
    {d : DType}
    {shape : Shape}
    (buffer : BufferId)
  : LowerOp In d shape → Bool
  | .elementwise expr => expr.loadsInPlace buffer
  | .reduce body _ _ _ _ _ epilogue =>
    !body.loadBuffers.contains buffer && epilogue.loadsInPlace buffer
  | _ => false

def LowerOp.remapBuffers
    {In : DType → Shape → Type}
    {d : DType}
    {shape : Shape}
    (f : BufferId → BufferId)
  : LowerOp In d shape → LowerOp In d shape
  | .input name => .input name
  | .literal value => .literal value
  | .param => .param
  | .elementwise expr => .elementwise (expr.map (·.remapBuffer f))
  | .reduce body operator axis inputStrides axisDim innerStride epilogue =>
    .reduce (body.map (·.remapBuffer f)) operator axis inputStrides axisDim innerStride
      (epilogue.map (·.remapBuffer f))

/-- One lowered step producing a contiguous buffer with precomputed size and strides. -/
structure Step (In : DType → Shape → Type) where
  dtype : DType
  shape : Shape
  numel : Nat
  numel_eq : numel = shape.numel
  strides : Vector Nat shape.size
  op : LowerOp In dtype shape

def mkStep
    {In : DType → Shape → Type}
    {d : DType}
    {shape : Shape}
    (op : LowerOp In d shape)
  : Step In where
  dtype := d
  shape := shape
  numel := shape.numel
  numel_eq := rfl
  strides := (Accessor.contiguous shape).pitch
  op := op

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

private def Exit.remapBuffers (f : BufferId → BufferId) : Exit → Exit
  | .jump target args => .jump target (args.map f)
  | .jumpIfZero cond target => .jumpIfZero (f cond) target
  | .done => .done

/-- A run of steps, from where the block before it stops up to `stop`, and how it ends. -/
structure Block where
  stop : Nat
  exit : Exit

/--
A staged tensor computation baked into a pruned sequence of buffer-producing steps with precomputed
sizes and strides, ready for fusion, interpretation, or GPU compilation.

`blocks` cuts the steps into basic blocks in static single assignment form, the only control flow
being a jump to a block known when the program is lowered. A program without branches or loops is
one block. A block's parameters are its first steps. A step reads buffers of earlier steps only,
and the first jump to a block with parameters is from an earlier block, so each block comes after
all that its steps can read.
-/
structure Program (I O : (DType → Shape → Type) → Type) [PyTree I] where
  steps : Array (Step (PyTree.Pos I))
  blocks : Array Block
  outputs : O fun _ shape => View shape

/-- The step `block` starts at, where its parameters are. -/
def blockStart (blocks : Array Block) : Nat → Nat
  | 0 => 0
  | block + 1 => (blocks[block]?.map (·.stop)).getD 0

/-- The block each step is in. -/
def blockOfStep (blocks : Array Block) (numSteps : Nat) : Array Nat :=
  Array.ofFn fun id : Fin numSteps => blocks.countP (·.stop ≤ id.val)

/-- The steps of `block`, each with the id of its buffer. -/
def Program.blockSteps
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    (program : Program I O)
    (block : Nat)
  : Array (Step (PyTree.Pos I) × BufferId) :=
  let start := blockStart program.blocks block
  (program.steps.extract start (blockStart program.blocks (block + 1))).zipIdx start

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

private def isParam {In : DType → Shape → Type} (step : Step In) : Bool :=
  match step.op with
  | .param => true
  | _ => false

/-- Which buffers the exit of some block reads, and no step has to. -/
def Program.readByExits
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
  : Array Bool :=
  program.blocks.foldl (init := Array.replicate program.steps.size false) fun read block =>
    (program.exitBuffers block.exit).foldl (·.setIfInBounds · true) read

/-- Which steps stay: a block's parameter, and a step whose buffer an exit or a step that stays
reads. -/
private def Program.demanded
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
  : Array Bool :=
  let roots := program.steps.zipWith (fun step read => read || isParam step) program.readByExits
  program.steps.zipIdx.foldr (init := roots) fun (step, id) marked =>
    if marked[id]! then step.op.loadBuffers.foldl (·.setIfInBounds · true) marked else marked

/-- `program` without the steps nothing reads, renumbered to stay dense. -/
def Program.compact
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
  : Program I O :=
  let demanded := program.demanded
  -- How many steps before each one stay: the new id of a step that stays itself.
  let before := (demanded.foldl (init := (#[], 0)) fun (before, kept) stays =>
    (before.push kept, if stays then kept + 1 else kept)).1
  let renumber (b : BufferId) := before[b]!
  let steps := program.steps.zipIdx.filterMap fun (step, id) =>
    if demanded[id]! then some { step with op := step.op.remapBuffers renumber } else none
  { steps
    blocks := program.blocks.map fun block =>
      { stop := before.getD block.stop steps.size, exit := block.exit.remapBuffers renumber }
    outputs := PyTree.map (fun _ _ view => view.remapBuffer renumber) program.outputs }

end Glean.Lower

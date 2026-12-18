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

/-- One SSA instruction inside a kernel, evaluated at the current coordinate of `shape`. -/
inductive ScalarOp (DType : Type) (shape : Shape) where
  | load (view : View shape) : ScalarOp DType shape
  | const (value : DType) : ScalarOp DType shape
  | reduced : ScalarOp DType shape
  | op {k : Nat} (operator : Op k) (args : Fin k → LocalId) : ScalarOp DType shape

/-- A flat SSA sequence of scalar ops; the last instruction is the expression's value. -/
abbrev Expr (DType : Type) (shape : Shape) := Array (ScalarOp DType shape)

def ScalarOp.reindex
    {DType : Type}
    {mid out : Shape}
    (outer : AxisMap mid out)
  : ScalarOp DType mid → ScalarOp DType out
  | .load view => .load (view.compose outer)
  | .const value => .const value
  | .reduced => .reduced
  | .op operator args => .op operator args

def ScalarOp.remapBuffer
    {DType : Type}
    {shape : Shape}
    (f : BufferId → BufferId)
  : ScalarOp DType shape → ScalarOp DType shape
  | .load view => .load (view.remapBuffer f)
  | .const value => .const value
  | .reduced => .reduced
  | .op operator args => .op operator args

def ScalarOp.remapLocals
    {DType : Type}
    {shape : Shape}
    (f : LocalId → LocalId)
  : ScalarOp DType shape → ScalarOp DType shape
  | .load view => .load view
  | .const value => .const value
  | .reduced => .reduced
  | .op operator args => .op operator (fun i => f (args i))

def Expr.loadBuffers {DType : Type} {shape : Shape} (expr : Expr DType shape) : Array BufferId :=
  expr.foldl (init := #[]) fun acc inst =>
    match inst with
    | .load view => if acc.contains view.buffer then acc else acc.push view.buffer
    | _ => acc

def Expr.allContiguous {DType : Type} {shape : Shape} (expr : Expr DType shape) : Bool :=
  expr.all fun
    | .load view => view.contiguous
    | _ => true

/-- Whether every load of `buffer` reads the element of it that `expr` is evaluated at. -/
def Expr.loadsInPlace
    {DType : Type}
    {shape : Shape}
    (expr : Expr DType shape)
    (buffer : BufferId)
  : Bool :=
  expr.all fun
    | .load view => view.buffer != buffer || view.contiguous
    | _ => true

/--
One lowered operation whose operands refer to earlier buffer ids. A `param` computes nothing: it
is a parameter of the block it starts, and holds what the last jump to that block assigned it.
-/
inductive LowerOp (In : Shape → Type) (DType : Type) : Shape → Type where
  | input {shape : Shape} (name : In shape) : LowerOp In DType shape
  | literal {shape : Shape} (value : Value DType shape) : LowerOp In DType shape
  | param {shape : Shape} : LowerOp In DType shape
  | elementwise {shape : Shape} (expr : Expr DType shape) : LowerOp In DType shape
  | reduce
      {inputShape : Shape}
      (body : Expr DType inputShape)
      (operator : ReduceOp)
      (axis : Fin inputShape.size)
      (inputStrides : Vector Nat inputShape.size)
      (axisDim : Nat)
      (innerStride : Nat)
      (epilogue : Expr DType (inputShape.eraseAxis axis))
    : LowerOp In DType (inputShape.eraseAxis axis)

def LowerOp.loadBuffers
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
  : LowerOp In DType shape → Array BufferId
  | .input _ => #[]
  | .literal _ => #[]
  | .param => #[]
  | .elementwise expr => expr.loadBuffers
  | .reduce body _ _ _ _ _ epilogue =>
    epilogue.loadBuffers.foldl (init := body.loadBuffers) fun acc b =>
      if acc.contains b then acc else acc.push b

/--
Whether `op` reads `buffer` only at the element it is writing, so that its output can replace
`buffer` in place.
-/
def LowerOp.updatesInPlace
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (buffer : BufferId)
  : LowerOp In DType shape → Bool
  | .elementwise expr => expr.loadsInPlace buffer
  | .reduce body _ _ _ _ _ epilogue =>
    !body.loadBuffers.contains buffer && epilogue.loadsInPlace buffer
  | _ => false

def LowerOp.remapBuffers
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (f : BufferId → BufferId)
  : LowerOp In DType shape → LowerOp In DType shape
  | .input name => .input name
  | .literal value => .literal value
  | .param => .param
  | .elementwise expr => .elementwise (expr.map (·.remapBuffer f))
  | .reduce body operator axis inputStrides axisDim innerStride epilogue =>
    .reduce (body.map (·.remapBuffer f)) operator axis inputStrides axisDim innerStride
      (epilogue.map (·.remapBuffer f))

/-- One lowered step producing a contiguous buffer with precomputed size and strides. -/
structure Step (In : Shape → Type) (DType : Type) where
  shape : Shape
  numel : Nat
  numel_eq : numel = shape.numel
  strides : Vector Nat shape.size
  op : LowerOp In DType shape

def mkStep
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (op : LowerOp In DType shape)
  : Step In DType where
  shape := shape
  numel := shape.numel
  numel_eq := rfl
  strides := (Accessor.contiguous shape).pitch
  op := op

--
-- Blocks
--

/--
How a block ends. A `jump` goes to block `target`, assigning `args` to its parameters in order. A
`jumpIfZero` goes to block `target` if the one element of `cond` is zero, and on to the next
block if not.
-/
inductive Exit where
  | jump (target : Nat) (args : Array BufferId)
  | jumpIfZero (cond : BufferId) (target : Nat)

private def Exit.buffers : Exit → Array BufferId
  | .jump _ args => args
  | .jumpIfZero cond _ => #[cond]

/-- The blocks that `exit` can lead to from `block`. -/
def Exit.targets (block : Nat) : Exit → List Nat
  | .jump target _ => [target]
  | .jumpIfZero _ target => [block + 1, target]

private def Exit.remapBuffers (f : BufferId → BufferId) : Exit → Exit
  | .jump target args => .jump target (args.map f)
  | .jumpIfZero cond target => .jumpIfZero (f cond) target

/-- A run of steps, from where the block before it stops up to `stop`, and how it ends. -/
structure Block where
  stop : Nat
  exit : Exit

/--
A staged tensor computation baked into a pruned sequence of buffer-producing steps with precomputed
sizes and strides, ready for fusion, interpretation, or GPU compilation.

`blocks` cuts the steps into basic blocks in static single assignment form, the only control flow
being a jump to a block known when the program is lowered. The steps after the last of `blocks`
form one more block, which returns `outputs`; a program without loops is that block alone.
-/
structure Program (DType : Type) (I O : (Shape → Type) → Type) [PyTree I] where
  steps : Array (Step (PyTree.Pos I) DType)
  blocks : Array Block := #[]
  outputs : O View

/-- The step `block` starts at, where its parameters are. -/
def blockStart (blocks : Array Block) : Nat → Nat
  | 0 => 0
  | block + 1 => (blocks[block]?.map (·.stop)).getD 0

/-- The block each step is in. -/
def blockOfStep (blocks : Array Block) (numSteps : Nat) : Array Nat :=
  Array.ofFn fun id : Fin numSteps => blocks.countP (·.stop ≤ id.val)

/-- The steps of `block`, each with the id of its buffer. -/
def Program.blockSteps
    {DType : Type}
    {I O : (Shape → Type) → Type}
    [PyTree I]
    (program : Program DType I O)
    (block : Nat)
  : Array (Step (PyTree.Pos I) DType × BufferId) :=
  let start := blockStart program.blocks block
  let stop := (program.blocks[block]?.map (·.stop)).getD program.steps.size
  (program.steps.extract start stop).zipIdx start

private def Program.outputBuffers
    {DType : Type}
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program DType I O)
  : List BufferId :=
  PyTree.toList (fun _ view => view.buffer) program.outputs

/-- The buffers `block` reads as it ends: those its exit names, or the program's outputs. -/
def Program.exitBuffers
    {DType : Type}
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program DType I O)
    (block : Nat)
  : List BufferId :=
  match program.blocks[block]? with
  | some found => found.exit.buffers.toList
  | none => program.outputBuffers

--
-- Compaction
--

private def isParam {In : Shape → Type} {DType : Type} (step : Step In DType) : Bool :=
  match step.op with
  | .param => true
  | _ => false

/-- Which buffers something other than a step reads: the exit of a block, or the outputs. -/
def Program.readByExits
    {DType : Type}
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program DType I O)
  : Array Bool :=
  (List.range (program.blocks.size + 1)).foldl (init := Array.replicate program.steps.size false)
    fun read block => (program.exitBuffers block).foldl (·.setIfInBounds · true) read

/-- Which steps stay: a block's parameter, and a step whose buffer an exit or a step that stays
reads. -/
private def Program.demanded
    {DType : Type}
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program DType I O)
  : Array Bool :=
  let roots := program.steps.zipWith (fun step read => read || isParam step) program.readByExits
  program.steps.zipIdx.foldr (init := roots) fun (step, id) marked =>
    if marked[id]! then step.op.loadBuffers.foldl (·.setIfInBounds · true) marked else marked

/-- `program` without the steps nothing reads, renumbered to stay dense. -/
def Program.compact
    {DType : Type}
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program DType I O)
  : Program DType I O :=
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
    outputs := PyTree.map (fun _ view => view.remapBuffer renumber) program.outputs }

end Glean.Lower

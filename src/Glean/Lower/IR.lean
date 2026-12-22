import Glean.Basic

namespace Glean.Lower

--
-- Memory layout
--

/-- A valid multi-dimensional coordinate into `shape`. -/
abbrev Index (shape : Shape) :=
  (i : Fin shape.size) → Fin shape[i]

private def tailNumel (shape : Shape) (k : Nat) : Nat :=
  shape.foldl (· * ·) 1 k

/-- How far apart in a contiguous `shape`-shaped buffer the elements a step along each axis are. -/
def strides (shape : Shape) : Vector Nat shape.size :=
  Vector.ofFn fun i => tailNumel shape (i.val + 1)

--
-- Lowered program IR
--

abbrev BufferId := Nat
abbrev LocalId := Nat

/--
Where a view reads its buffer: at every element, where each coordinate is below a bound, or
nowhere. Elsewhere it is 0.
-/
inductive Reach (shape : Shape) where
  | everywhere
  | below (bounds : Vector Nat shape.size)
  | nowhere
deriving BEq

/--
Where a view through `m` reads what it views, which is itself read where each coordinate is below
`limits`: a buffer's extents, or the bounds of a view of one.
-/
private def reachThrough
    {raw shape : Shape}
    (m : View raw shape)
    (limits : Vector Nat raw.size)
  : Reach shape :=
  let outside := (List.finRange raw.size).any fun j =>
    (m.axes[j]).along.isNone && limits[j] ≤ (m.axes[j]).offset
  let bounds : Vector Nat shape.size := Vector.ofFn fun i =>
    (List.finRange raw.size).foldl (init := shape[i]) fun bound j =>
      let read := m.axes[j]
      if read.along == some i then min bound ((limits[j] - read.offset + read.step - 1) / read.step)
      else bound
  if outside then .nowhere
  else if bounds.toArray == shape then .everywhere
  else if bounds.contains 0 then .nowhere
  else .below bounds

/--
Lowered buffer `buffer` read through the view `axes`. What follows from the view is worked out once
here, since the interpreter asks for it at every element: the view's element at `coord` is the
buffer's element `offset + Σ coord i * pitch[i]` where it is within `reach`, and `contiguous` says
that it reads each element of the buffer where that element is.
-/
structure BufferView (shape : Shape) where
  raw : Shape
  buffer : BufferId
  axes : View raw shape
  offset : Nat
  pitch : Vector Nat shape.size
  reach : Reach shape
  contiguous : Bool

def BufferView.linearIndex {shape : Shape} (view : BufferView shape) (coord : Index shape) : Nat :=
  Fin.foldl shape.size (fun sum i => sum + (coord i).val * view.pitch[i]) view.offset

private def BufferView.make
    {raw shape : Shape}
    (buffer : BufferId)
    (axes : View raw shape)
    (reach : Reach shape)
  : BufferView shape :=
  let rawStrides := strides raw
  { raw
    buffer
    axes
    offset := Fin.foldl raw.size (fun sum j => sum + (axes.axes[j]).offset * rawStrides[j]) 0
    pitch := Vector.ofFn fun i =>
      Fin.foldl raw.size
        (fun sum j =>
          let read := axes.axes[j]
          if read.source == some i then sum + read.step * rawStrides[j] else sum) 0
    reach
    contiguous := axes.isIdentity && reach == .everywhere }

def BufferView.mkOfAxes
    {raw shape : Shape}
    (buffer : BufferId)
    (axes : View raw shape)
  : BufferView shape :=
  BufferView.make buffer axes (reachThrough axes (Vector.ofFn fun j => raw[j]))

/-- The coordinate along axis `i` below which `view` reads its buffer. -/
def BufferView.bound {shape : Shape} (view : BufferView shape) (i : Fin shape.size) : Nat :=
  match view.reach with
  | .everywhere => shape[i]
  | .below bounds => bounds[i]
  | .nowhere => 0

def BufferView.compose
    {mid out : Shape}
    (outer : View mid out)
    (inner : BufferView mid)
  : BufferView out :=
  let reach := if inner.reach == .nowhere then .nowhere
    else reachThrough outer (Vector.ofFn inner.bound)
  BufferView.make inner.buffer (outer.compose inner.axes) reach

/-- Whether `a` and `b` read the same elements of one buffer. -/
def BufferView.same {shape : Shape} (a b : BufferView shape) : Bool :=
  a.buffer == b.buffer && View.beq a.axes b.axes && a.reach == b.reach

/--
The axis of a scatter's space that gives its source's coordinate along `axis`: the first whose
read steps along it. Any other that does must agree with it.
-/
def scatterSupplier
    {shape inner : Shape}
    (axes : View shape inner)
    (axis : Fin inner.size)
  : Option (Fin shape.size) :=
  (List.finRange shape.size).find? fun j => (axes.axes[j]).along == some axis

/--
One SSA instruction inside a kernel, evaluated at the current coordinate of `shape`. Each has a
dtype: a load, a constant and the reduced value say theirs, an operator has that of its operands,
`lt` makes an `i32` mask, and `select` has the dtype of the values it picks between. A `scatter`
is the element of `source` that a view of this space through `axes` reads here, or 0 where it
reads none: each axis of `source` is one that some axis of this space steps along, and `source`
reads its buffer somewhere.
-/
inductive ScalarOp (shape : Shape) where
  | load (dtype : DType) (view : BufferView shape)
  | scatter {inner : Shape} (dtype : DType) (source : BufferView inner) (axes : View shape inner)
  | const {dtype : DType} (value : dtype.Host)
  | reduced (dtype : DType)
  | op {k : Nat} (operator : Op k) (args : Vector LocalId k)
  | lt (a b : LocalId)
  | select (mask ifNonzero ifZero : LocalId)

/-- A flat SSA sequence of scalar ops, each a local named by its index. -/
abbrev Expr (shape : Shape) := Array (ScalarOp shape)

/-- The dtype of each local of `expr`. -/
def Expr.dtypes {shape : Shape} (expr : Expr shape) : Array DType :=
  expr.foldl (init := #[]) fun dtypes inst =>
    dtypes.push <| match inst with
      | .load dtype _ | .scatter dtype _ _ | .const (dtype := dtype) _ | .reduced dtype => dtype
      | .op (k := k) _ args => if h : 0 < k then dtypes[args[0]]?.getD .f32 else .f32
      | .lt _ _ => .i32
      | .select _ ifNonzero _ => dtypes[ifNonzero]?.getD .f32

def ScalarOp.remapLocals
    {shape : Shape}
    (f : LocalId → LocalId)
  : ScalarOp shape → ScalarOp shape
  | .op operator args => .op operator (args.map f)
  | .lt a b => .lt (f a) (f b)
  | .select mask ifNonzero ifZero => .select (f mask) (f ifNonzero) (f ifZero)
  | inst => inst

def ScalarOp.operands {shape : Shape} : ScalarOp shape → List LocalId
  | .op _ args => args.toList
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
private def Expr.loads {shape : Shape} (expr : Expr shape) : Array (BufferId × DType) :=
  expr.foldl (init := #[]) fun acc inst =>
    let add (buffer : BufferId) (dtype : DType) :=
      if acc.any (·.1 == buffer) then acc else acc.push (buffer, dtype)
    match inst with
    | .load dtype view => add view.buffer dtype
    | .scatter dtype source _ => add source.buffer dtype
    | _ => acc

def Expr.loadBuffers {shape : Shape} (expr : Expr shape) : Array BufferId :=
  expr.loads.map (·.1)

def Expr.allContiguous {shape : Shape} (expr : Expr shape) : Bool :=
  expr.all fun
    | .load _ view => view.contiguous
    | .scatter .. => false
    | _ => true

/-- Whether every load of `buffer` reads the element of it that `expr` is evaluated at. -/
def Expr.loadsInPlace
    {shape : Shape}
    (expr : Expr shape)
    (buffer : BufferId)
  : Bool :=
  expr.all fun
    | .load _ view => view.buffer != buffer || view.contiguous
    | .scatter _ source _ => source.buffer != buffer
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
  | .reduce body _ _ _ epilogue _ =>
    epilogue.loads.foldl (init := body.loads) fun acc load =>
      if acc.any (·.1 == load.1) then acc else acc.push load

def Step.loadBuffers {In : DType → Shape → Type} (step : Step In) : Array BufferId :=
  step.loads.map (·.1)

def Write.remap (map : Array LocalId) (write : Write) : Write :=
  { write with value := map.getD write.value 0 }

/-- `step` with `f` of the buffers it writes, if it is a kernel. -/
def Step.mapWrites {In : DType → Shape → Type} (f : Array Write → Array Write)
  : Step In → Step In
  | .elementwise expr writes => .elementwise expr (f writes)
  | .reduce body folded operator axis epilogue writes =>
    .reduce body folded operator axis epilogue (f writes)
  | step => step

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
for interpretation or GPU compilation.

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
  outputs : O fun _ shape => BufferView shape

/-- The step `block` starts at. -/
private def blockStart (blocks : Array Block) : Nat → Nat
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
private def Program.readByExits
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
  : Array Bool :=
  program.blocks.foldl (init := Array.replicate program.buffers.size false) fun read block =>
    (program.exitBuffers block.exit).foldl (·.setIfInBounds · true) read

/-- `program` without the steps whose buffers neither an exit nor a step that stays reads. -/
def Program.compact
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
  : Program I O :=
  let (_, stays) := program.steps.foldr (init := (program.readByExits, []))
    fun step (read, stays) =>
      if step.made.any (read.getD · false) then
        (step.loadBuffers.foldl (·.setIfInBounds · true) read, true :: stays)
      else (read, false :: stays)
  -- How many steps before each one stay.
  let before := stays.foldl (init := #[0]) fun before stay =>
    before.push (before.back! + if stay then 1 else 0)
  { program with
    steps := (program.steps.zip stays.toArray).filterMap fun (step, stay) =>
      if stay then some step else none
    blocks := program.blocks.map fun block => { block with stop := before[block.stop]! } }

end Glean.Lower

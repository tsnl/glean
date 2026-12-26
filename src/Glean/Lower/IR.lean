import Glean.PyTree

namespace Glean.Lower

--
-- Lowered program IR
--

abbrev BufferId := Nat
abbrev LocalId := Nat

/-- The `raw`-shaped buffer `buffer` read through `view`. -/
structure BufferView (shape : Shape) where
  raw : Shape
  buffer : BufferId
  view : View shape
  inRange : view.InRange raw

/-- All of the `shape`-shaped `buffer`. -/
def BufferView.whole (buffer : BufferId) (shape : Shape) : BufferView shape :=
  { raw := shape, buffer, view := .id shape, inRange := .id shape }

/-- Whether `v` reads all of its buffer, in row-major order. -/
def BufferView.isWhole {shape : Shape} (v : BufferView shape) : Bool :=
  shape.numel == v.raw.numel && v.view.dense

/-- Whether `a` and `b` read the same elements of one buffer. -/
def BufferView.same {shape : Shape} (a b : BufferView shape) : Bool :=
  a.buffer == b.buffer && a.view.same b.view

/--
One SSA instruction inside a kernel, evaluated at the current coordinate of `shape`. Each has a
dtype: a load, a constant, a conversion and the reduced value say theirs, an operator has that of
its operands, `lt` makes an `i32` mask, and `select` has the dtype of the values it picks between.
A `scatter` is the element of `source` that `into`, a view of this space, reads here, or 0 where it
reads none: `nest` has the axes of `source` with more than one element, each of which steps further
in this space than all after it reach, so that what is left of the place here gives the coordinate
along each in turn. A `coord` is the `i32` coordinate along `axis`, and a
`gather` is the element of `buffer`, which has `numel` of them, at the `i32` local `index`, or 0
where that is outside it.
-/
inductive ScalarOp (shape : Shape) where
  | load (dtype : DType) (view : BufferView shape)
  | scatter {inner : Shape}
      (dtype : DType)
      (source : BufferView inner)
      (into : View inner)
      (nest : List (Fin inner.size))
  | gather (dtype : DType) (buffer : BufferId) (numel : Nat) (index : LocalId)
  | const {dtype : DType} (value : dtype.Host)
  | coord (axis : Fin shape.size)
  | reduced (dtype : DType)
  | unary (f : Unary) (x : LocalId)
  | binary (f : Binary) (x y : LocalId)
  | lt (a b : LocalId)
  | select (mask ifNonzero ifZero : LocalId)
  | convert (how : Conversion) (dtype : DType) (value : LocalId)

/-- A flat SSA sequence of scalar ops, each a local named by its index. -/
abbrev Expr (shape : Shape) := Array (ScalarOp shape)

/-- The dtype of each local of `expr`. -/
def Expr.dtypes {shape : Shape} (expr : Expr shape) : Array DType :=
  expr.foldl (init := #[]) fun dtypes inst =>
    dtypes.push <| match inst with
      | .load dtype _ | .scatter dtype _ _ _ | .const (dtype := dtype) _ | .reduced dtype => dtype
      | .gather dtype _ _ _ | .convert _ dtype _ => dtype
      | .unary _ x | .binary _ x _ => dtypes[x]?.getD .f32
      | .lt _ _ | .coord _ => .i32
      | .select _ ifNonzero _ => dtypes[ifNonzero]?.getD .f32

/-- The buffers `expr` loads, each with its dtype. -/
private def Expr.loads {shape : Shape} (expr : Expr shape) : Array (BufferId × DType) :=
  expr.foldl (init := #[]) fun acc inst =>
    let add (buffer : BufferId) (dtype : DType) :=
      if acc.any (·.1 == buffer) then acc else acc.push (buffer, dtype)
    match inst with
    | .load dtype view => add view.buffer dtype
    | .scatter dtype source .. => add source.buffer dtype
    | .gather dtype buffer _ _ => add buffer dtype
    | _ => acc

def Expr.loadBuffers {shape : Shape} (expr : Expr shape) : Array BufferId :=
  expr.loads.map (·.1)

/-- Whether every load of `buffer` reads the element of it that `expr` is evaluated at. -/
def Expr.loadsInPlace
    {shape : Shape}
    (expr : Expr shape)
    (buffer : BufferId)
  : Bool :=
  expr.all fun
    | .load _ view => view.buffer != buffer || view.view.dense
    | .scatter _ source .. => source.buffer != buffer
    | .gather _ source _ _ => source != buffer
    | _ => true

/-- A buffer that a kernel step writes: at each element of the step's space, its local `value`. -/
structure Write where
  buffer : BufferId
  value : LocalId

/--
One step of a program, which makes the buffers it names. An `input` is filled before each run, and
a `literal` is a constant. A kernel step computes each of its `writes` over one space:
`elementwise` at each element of `shape`, and `reduce` at each element of `inputShape` without
`axis`, where `epilogue` reads as `.reduced` the fold by `operator` of `body`'s local `folded`
along `axis`. Each buffer a kernel step writes has the shape of its space.

A `scatter` is the one step that writes where its data says: `buffer`, which has `numel`
elements, starts as 0, and at each element of `shape` the local `value` of `expr` is added to the
element of `buffer` at its `i32` local `index`, if `buffer` has one there.
-/
inductive Step (In : DType → Shape → Type) where
  | input {d : DType} {shape : Shape} (name : In d shape) (buffer : BufferId)
  | literal {d : DType} {shape : Shape} (value : Value d.Host shape) (buffer : BufferId)
  | elementwise {shape : Shape} (expr : Expr shape) (writes : Array Write)
  | reduce
      {inputShape : Shape}
      (body : Expr inputShape)
      (folded : LocalId)
      (operator : ReduceOp)
      (axis : Fin inputShape.size)
      (epilogue : Expr (inputShape.eraseAxis axis))
      (writes : Array Write)
  | scatter {shape : Shape}
      (expr : Expr shape)
      (value index : LocalId)
      (buffer : BufferId)
      (numel : Nat)

/-- The buffers `step` makes. -/
def Step.made {In : DType → Shape → Type} : Step In → Array BufferId
  | .input _ buffer | .literal _ buffer | .scatter _ _ _ buffer _ => #[buffer]
  | .elementwise _ writes | .reduce _ _ _ _ _ writes => writes.map (·.buffer)

/-- The buffers `step` loads, each with its dtype. -/
def Step.loads {In : DType → Shape → Type} : Step In → Array (BufferId × DType)
  | .input .. | .literal .. => #[]
  | .elementwise expr _ | .scatter expr _ _ _ _ => expr.loads
  | .reduce body _ _ _ epilogue _ =>
    epilogue.loads.foldl (init := body.loads) fun acc load =>
      if acc.any (·.1 == load.1) then acc else acc.push load

def Step.loadBuffers {In : DType → Shape → Type} (step : Step In) : Array BufferId :=
  step.loads.map (·.1)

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

A `defer` goes to block `target` too, and makes a thunk of the blocks between, named by the first.
A `demand` runs `thunk`, unless it has run since it was deferred, and goes on to the next block. A
`resume` ends a thunk, which makes `results`, and goes back to the `demand` that it runs for.
-/
inductive Exit where
  | jump (target : Nat) (args : Array BufferId)
  | jumpIfZero (cond : BufferId) (target : Nat)
  | defer (target : Nat)
  | demand (thunk : Nat)
  | resume (results : Array BufferId)
  | done

/-- The blocks that `exit` can lead to from `block`, but for where a thunk goes back to. -/
def Exit.targets (block : Nat) : Exit → List Nat
  | .jump target _ | .defer target => [target]
  | .jumpIfZero _ target | .demand target => [block + 1, target]
  | .resume _ | .done => []

/--
A block's parameters, which a jump to it assigns, then its steps, from where the block before it
stops up to `stop`, and how it ends.
-/
structure Block where
  params : Array BufferId
  stop : Nat
  exit : Exit

/--
A staged tensor computation baked into a pruned sequence of steps over buffers of known types.

`blocks` cuts the steps into basic blocks in static single assignment form, the only control flow
being to a block known when the program is lowered, and back from a thunk. A program without
branches or loops is one block. Each buffer is made by one step or is a parameter of one block. A
step reads buffers made earlier only, and the first jump to a block with parameters is from an
earlier block, so each block comes after all that its steps can read.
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
  | .defer _ | .demand _ => []
  | .resume results => results.toList
  | .done => PyTree.toList (fun _ _ view => view.buffer) program.outputs

/-- Which buffers the exit of some block reads. -/
def Program.readByExits
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
  : Array Bool :=
  program.blocks.foldl (init := Array.replicate program.buffers.size false) fun read block =>
    (program.exitBuffers block.exit).foldl (·.setIfInBounds · true) read

--
-- Compaction
--

/-- `sweep` over and over from `start`, until nothing changes, or `fuel` times. -/
def settle {α : Type} [BEq α] (sweep : α → α) : (fuel : Nat) → (start : α) → α
  | 0, start => start
  | fuel + 1, start =>
    let swept := sweep start
    if swept == start then start else settle sweep fuel swept

/-- What a jump to `target` assigns, each with its parameter. -/
private def assigned (blocks : Array Block) (target : Nat) (args : Array BufferId)
  : Array (BufferId × BufferId) :=
  args.zip (paramsOf blocks target)

/-- `needed`, and the buffers that those, the outputs and the conditions are made from. -/
private def Program.needs
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
    (needed : Array Bool)
  : Array Bool :=
  program.blocks.zipIdx.foldr (init := needed) fun (block, index) needed =>
    let read : List BufferId := match block.exit with
      | .jump target args =>
        let read := (assigned program.blocks target args).filter fun (_, param) =>
          needed.getD param false
        (read.map (·.1)).toList
      | .resume _ => []
      | exit => program.exitBuffers exit
    let needed := read.foldl (·.setIfInBounds · true) needed
    (program.blockSteps index).foldr (init := needed) fun step needed =>
      if step.made.any (needed.getD · false) then
        step.loadBuffers.foldl (·.setIfInBounds · true) needed
      else needed

/--
`program` without what makes no difference to its outputs or to where it goes: steps, and block
parameters, as those of what a branch or a loop makes and nothing reads.
-/
def Program.compact
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (program : Program I O)
  : Program I O :=
  let numBuffers := program.buffers.size
  -- A sweep that changes anything adds a buffer. The jump back of a loop takes more than one.
  let needed := settle program.needs (numBuffers + 1) (Array.replicate numBuffers false)
  let isNeeded (buffer : BufferId) : Bool := needed.getD buffer false
  let stays (step : Step (PyTree.Pos I)) : Bool := step.made.any isNeeded
  -- How many steps before each one stay.
  let before := program.steps.foldl (init := #[0]) fun before step =>
    before.push (before.back! + if stays step then 1 else 0)
  { program with
    steps := program.steps.filter stays
    blocks := program.blocks.map fun { params, stop, exit } =>
      { params := params.filter isNeeded
        stop := before[stop]!
        exit := match exit with
          | .jump target args =>
            let kept := (assigned program.blocks target args).filter fun (_, param) => isNeeded param
            .jump target (kept.map (·.1))
          | .resume results => .resume (results.filter isNeeded)
          | exit => exit } }

end Glean.Lower

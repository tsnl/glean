import Glean.Core

namespace Glean.Lower

--
-- Values
--

/--
What a program computes at one of its steps, by number. Only a value that one kernel computes and
another reads, or that the caller gives or takes, is ever in a buffer.
-/
abbrev ValueId := Nat

def _root_.Glean.DType.elemBytes : DType → Nat
  | .f16 => 2
  | _ => 4

/-- The bytes of a buffer of `numel` elements of `d`: a positive multiple of 4, as WebGPU binds. -/
def _root_.Glean.DType.bufferBytes (d : DType) (numel : Nat) : Nat :=
  max 4 ((numel * d.elemBytes + 3) / 4 * 4)

/-- What `view` reads of the `raw`-shaped `value`. -/
structure ValueView (shape : Shape) where
  raw : Shape
  value : ValueId
  view : View shape
  inRange : view.InRange raw

/-- All of the `shape`-shaped `value`. -/
def ValueView.whole (value : ValueId) (shape : Shape) : ValueView shape :=
  { raw := shape, value, view := .id shape, inRange := .id shape }

/-- Whether `a` and `b` read the same elements of one value. -/
def ValueView.same {shape : Shape} (a b : ValueView shape) : Bool :=
  a.value == b.value && a.view.same b.view

--
-- Expressions
--

/-- What a thread computes at a place, by how many it computes there before. -/
abbrev LocalId := Nat

/-- An instruction, which makes one local at a place of `space`. -/
inductive Inst (space : Shape) where
  /-- The element that `view` reads here. -/
  | load (d : DType) (view : ValueView space)
  /-- The place that `view` reads here. -/
  | place (view : View space)
  /--
  The element of `value`, which has `numel` of them, at the place that the local `place` holds, or
  `outside` where that is outside it.
  -/
  | gather {d : DType} (value : ValueId) (numel : Nat) (place : LocalId) (outside : d.Host)
  /--
  The element of `source` that `into` sends here, or `outside` where it sends none. `nest` has the
  axes of `source` with more than one element, each of which `into` steps further along than all
  after it reach, so that what is left of the place here gives the coordinate along each in turn.
  -/
  | spread {d : DType} {inner : Shape}
      (source : ValueView inner)
      (into : View inner)
      (nest : List (Fin inner.size))
      (outside : d.Host)
  /-- What the fold before comes to here. -/
  | folded (d : DType)
  | apply {args : List DType} {d : DType} (f : ScalarFn args d) (xs : List LocalId)

def Inst.dtype {space : Shape} : Inst space → DType
  | .load d _ | .gather (d := d) .. | .spread (d := d) .. | .folded d | .apply (d := d) .. => d
  | .place _ => .i32

/-- The value that `inst` reads, if it reads one, and whether that is only at its own place. -/
private def Inst.reads? {space : Shape} : Inst space → Option (ValueId × Bool)
  | .load _ { value, view, .. } => some (value, view.dense)
  | .gather value .. | .spread { value, .. } .. => some (value, false)
  | .place _ | .folded _ | .apply .. => none

/-- `inst`, where the local `x` that it reads is called `f x`. -/
def Inst.rename {space : Shape} (f : LocalId → LocalId) : Inst space → Inst space
  | .gather value numel x outside => .gather value numel (f x) outside
  | .apply g xs => .apply g (xs.map f)
  | inst => inst

abbrev Expr (space : Shape) := Array (Inst space)

/--
The fold by `f` of the local `value` of `body`, from the identity of `f`, at each place of `shape`:
over the places of `space` that have its coordinates. Its axis `i` is the axis `axes i` of `space`,
whose others are folded.
-/
structure FoldLoop (shape : Shape) where
  {space : Shape}
  axes : Fin shape.size → Fin space.size
  same : ∀ i, space[axes i] = shape[i]
  body : Expr space
  value : LocalId
  f : Fold

/-- The axes that `fold` goes over at each place, of those with more than one element. -/
def FoldLoop.over {shape : Shape} (fold : FoldLoop shape) : List (Fin fold.space.size) :=
  (List.finRange fold.space.size).filter fun axis =>
    fold.space[axis] != 1 && !(List.finRange shape.size).any (fold.axes · == axis)

/-- Where a local goes that a thread computes at a place. -/
inductive Target where
  | here
  /--
  To the place that the local `place` holds, of a value that has `numel`, where `f` folds what goes
  to one, from its identity. The place may be another thread's, so this takes atomics, and nothing
  can read the value until every thread is done.
  -/
  | there (place : LocalId) (numel : Nat) (f : Fold)

def Target.rename (f : LocalId → LocalId) : Target → Target
  | .here => .here
  | .there place numel g => .there (f place) numel g

--
-- Reads
--

/-- Where a thread reads a value that it does not compute. -/
inductive Reach where
  /-- Only at its own place, once it has folded. -/
  | here
  /-- Only at the place that it is at as it folds. -/
  | folding
  | elsewhere
deriving BEq

/-- The values that a thread reads and does not compute, each once, in the order it reads them. -/
abbrev Reads := List (ValueId × Reach)

/-- `reads`, and `value` read with `reach` too: elsewhere, if that is not how it was read so far. -/
def Reads.add (reads : Reads) (value : ValueId) (reach : Reach) : Reads :=
  match reads.lookup value with
  | none => reads ++ [(value, reach)]
  | some before =>
    if before == reach then reads
    else reads.map fun read => if read.1 == value then (value, .elsewhere) else read

/-- What a thread reads that folds by `fold`, if there is one, and then computes `expr`. -/
private def readsOf {shape : Shape} (fold : Option (FoldLoop shape)) (expr : Expr shape)
  : Reads :=
  let add {space : Shape} (inPlace : Reach) (reads : Reads) (expr : Expr space) : Reads :=
    expr.foldl (init := reads) fun reads inst =>
      match inst.reads? with
      | some (value, here) => reads.add value (if here then inPlace else .elsewhere)
      | none => reads
  add .here (fold.elim [] fun fold => add .folding [] fold.body) expr

--
-- Generics
--

/--
A step of a program before any are fused, after `linalg.generic` of MLIR: at each place of `shape`
it computes `expr`, whose local `value` goes to `target`. If it has a `fold`, that comes first, and
is what `expr` reads as `.folded`.
-/
structure Generic where
  {shape : Shape}
  fold : Option (FoldLoop shape) := none
  expr : Expr shape
  value : LocalId
  target : Target := .here

def Generic.reads (step : Generic) : Reads :=
  readsOf step.fold step.expr

inductive Maker where
  /-- The caller, as the parameter `number`. -/
  | param (number : Nat)
  | generic (step : Generic)

/-- A program as what makes each of its values, from those before it. No value has a buffer. -/
structure Steps where
  values : Array (Ty × Maker)
  outputs : Array ValueId

--
-- Kernels
--

/-- A local that a kernel keeps in a buffer, since something reads it as `value`. -/
structure Write where
  value : ValueId
  source : LocalId
  target : Target

/-- What one dispatch computes: a thread for each place of `shape` does what a `Generic` says. -/
structure Kernel where
  {shape : Shape}
  fold : Option (FoldLoop shape)
  expr : Expr shape
  writes : Array Write

def Kernel.reads (kernel : Kernel) : Reads :=
  readsOf kernel.fold kernel.expr

/-- A program as kernels, in an order that they can run in. -/
structure Program where
  /-- The type of each value. -/
  types : Array Ty
  /-- The number of each parameter that a kernel reads or the caller takes back, and its value. -/
  inputs : Array (Nat × ValueId)
  kernels : Array Kernel
  outputs : Array ValueId

end Glean.Lower

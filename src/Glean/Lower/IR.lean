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
  | apply {args : List DType} {d : DType} (f : Fn args d) (xs : List LocalId)

def Inst.dtype {space : Shape} : Inst space → DType
  | .load d _ | .gather (d := d) .. | .spread (d := d) .. | .folded d | .apply (d := d) .. => d
  | .place _ => .i32

/-- The value that `inst` reads, if it reads one, and whether that is only at its own place. -/
def Inst.reads? {space : Shape} : Inst space → Option (ValueId × Bool)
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
The fold by `f` of the local `value` of `body`, at each place of `shape`, over the places of `space`
that have its coordinates: its axis `i` is the axis `axes i` of `space`, whose others are folded.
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

/-- The values that `kernel` reads, each with its dtype. -/
def Kernel.reads (kernel : Kernel) : Array (ValueId × DType) :=
  let start := (kernel.fold.map fun fold => add #[] fold.body).getD #[]
  add start kernel.expr
where
  add {space : Shape} (reads : Array (ValueId × DType)) (expr : Expr space) :=
    expr.foldl (init := reads) fun reads inst =>
      match inst.reads? with
      | some (value, _) =>
        if reads.any (·.1 == value) then reads else reads.push (value, inst.dtype)
      | none => reads

/-- How many buffers a kernel may bind: WebGPU's default limit for one shader stage. -/
def maxBindings : Nat := 8

/-- Whether `kernel` reads of `value` only the element at its own place, once it has folded. -/
def Kernel.readsInPlace (kernel : Kernel) (value : ValueId) : Bool :=
  let reads {space : Shape} (expr : Expr space) (inPlace : Bool) : Bool :=
    expr.any fun inst => inst.reads?.any fun read => read.1 == value && read.2 == inPlace
  !(kernel.fold.any fun fold => reads fold.body true || reads fold.body false) &&
    !reads kernel.expr false

/-- A program as kernels, in an order that they can run in. -/
structure Program where
  /-- The type of each value. -/
  types : Array Ty
  /-- The number of each parameter that a kernel reads or the caller takes back, and its value. -/
  inputs : Array (Nat × ValueId)
  kernels : Array Kernel
  outputs : Array ValueId

end Glean.Lower

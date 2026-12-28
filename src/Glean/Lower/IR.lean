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
  /-- What a loop carries, by number: in its body as a step begins, and after it as it ends. -/
  | carried (d : DType) (number : Nat)
  | apply {args : List DType} {d : DType} (f : ScalarFn args d) (xs : List LocalId)

def Inst.dtype {space : Shape} : Inst space → DType
  | .load d _ | .gather (d := d) .. | .spread (d := d) .. | .carried d _ | .apply (d := d) .. => d
  | .place _ => .i32

/-- The value that `inst` reads, if it reads one, and whether that is only at its own place. -/
private def Inst.reads? {space : Shape} : Inst space → Option (ValueId × Bool)
  | .load _ { value, view, .. } => some (value, view.dense)
  | .gather value .. | .spread { value, .. } .. => some (value, false)
  | .place _ | .carried .. | .apply .. => none

/-- `inst`, where the local `x` that it reads is called `f x`. -/
def Inst.rename {space : Shape} (f : LocalId → LocalId) : Inst space → Inst space
  | .gather value numel x outside => .gather value numel (f x) outside
  | .apply g xs => .apply g (xs.map f)
  | inst => inst

/-- `inst`, where what a loop carries as `number` is carried as `f number`. -/
def Inst.renumber {space : Shape} (f : Nat → Nat) : Inst space → Inst space
  | .carried d number => .carried d (f number)
  | inst => inst

private def sameScalarFn
  : {as bs : List DType} → {d e : DType} → ScalarFn as d → ScalarFn bs e → Bool
  | _, _, _, _, .const a, .const b => DType.toBits a == DType.toBits b
  | _, _, _, _, .convert how _, .convert how' _ => how == how'
  | _, _, _, _, f, g => f.ctorIdx == g.ctorIdx

/-- Whether `a` and `b` make one local. A value, and so a local, has one dtype. -/
def Inst.same {space : Shape} : Inst space → Inst space → Bool
  | .load _ a, .load _ b => a.same b
  | .place a, .place b => a.same b
  | .gather value _ x outside, .gather value' _ x' outside' =>
    value == value' && x == x' && DType.toBits outside == DType.toBits outside'
  | .spread (inner := a) source into nest outside,
    .spread (inner := b) source' into' nest' outside' =>
    if inner : a = b then
      (inner ▸ source).same source' && (inner ▸ into).same into' && inner ▸ nest == nest' &&
        DType.toBits outside == DType.toBits outside'
    else false
  | .carried _ a, .carried _ b => a == b
  | .apply (d := d) f xs, .apply (d := e) g ys => d == e && xs == ys && sameScalarFn f g
  | _, _ => false

abbrev Expr (space : Shape) := Array (Inst space)

/-- `expr` and then `inst`, with the local that it is: one that `expr` has, if it makes the same. -/
def Expr.add {space : Shape} (expr : Expr space) (inst : Inst space) : Expr space × LocalId :=
  match expr.findIdx? (·.same inst) with
  | some known => (expr, known)
  | none =>
    -- Asked for before the push, which would copy an array that is still needed.
    let made := expr.size
    (expr.push inst, made)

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

/-- A local that is a value: what another kernel reads, or the caller takes. -/
structure Write where
  value : ValueId
  source : LocalId
  target : Target := .here

def Write.rename (f : LocalId → LocalId) (write : Write) : Write :=
  { write with source := f write.source, target := write.target.rename f }

--
-- Loops
--

/-- What a thread carries as a walk begins. -/
inductive Start (d : DType) where
  | const (value : d.Host)
  /-- The element of `value` at the thread's own place. -/
  | own (value : ValueId)

/--
What a thread carries from one step of a loop to the next: `start` at the first, and from then on
the local `next` of the step before.
-/
structure Carry where
  {d : DType}
  start : Start d
  next : LocalId

def Carry.rename (f : LocalId → LocalId) (carry : Carry) : Carry :=
  { carry with next := f carry.next }

/--
A walk for each place of `shape`, in row-major order or `backward`, over a box of `space`. A
thread's coordinate `c` along its axis `i` is a part of the axis `axes i` of `space`, the `part i`
places from `c * part i`, and it has all of any other axis. At each step it computes `body`, where
`.carried` is what it carries, and puts `writes` at the place that it is at. A fold carries what it
has folded so far, and a scan what it leaves at each place, or as it walks a part, what the part
multiplies by and adds.
-/
structure Loop (shape : Shape) where
  {space : Shape}
  axes : Fin shape.size → Fin space.size
  part : Fin shape.size → Nat := fun _ => 1
  same : ∀ i, shape[i] = (space[axes i] + part i - 1) / part i
  backward : Bool := false
  body : Expr space
  carries : Array Carry
  writes : Array Write := #[]

/--
The axes that `loop` walks along, of those that a thread has more than one place of: each with the
axis of `shape` whose parts it is in, if there is one.
-/
def Loop.over {shape : Shape} (loop : Loop shape)
  : List (Fin loop.space.size × Option (Fin shape.size)) :=
  (List.finRange loop.space.size).filterMap fun axis =>
    match (List.finRange shape.size).find? (loop.axes · == axis) with
    | none => if loop.space[axis] == 1 then none else some (axis, none)
    | some own => if loop.part own == 1 then none else some (axis, some own)

--
-- Kernels
--

/--
What one dispatch computes, after `linalg.generic` of MLIR: a thread for each place of `shape` walks
`loop`, if there is one, and then computes `expr`, where `.carried` is what the walk carried last.
-/
structure Kernel where
  {shape : Shape}
  loop : Option (Loop shape) := none
  expr : Expr shape
  writes : Array Write

/-- Where a thread is as it reads a value that it does not compute, or writes one that it does. -/
inductive Reach where
  /-- Only at its own place, once it has walked. -/
  | here
  /-- Only at the place that it is at as it walks. -/
  | walking
  | elsewhere
deriving BEq

/-- The values that `kernel` makes, each with where its thread is as it writes that. -/
def Kernel.makes (kernel : Kernel) : Array (Write × Reach) :=
  kernel.loop.elim #[] (·.writes.map (·, .walking)) ++ kernel.writes.map (·, .here)

/-- The values that a thread reads and does not compute, each once, in the order it reads them. -/
abbrev Reads := List (ValueId × Reach)

/-- `reads`, and `value` read with `reach` too: elsewhere, if that is not how it was read so far. -/
private def Reads.add (reads : Reads) (value : ValueId) (reach : Reach) : Reads :=
  match reads.lookup value with
  | none => reads ++ [(value, reach)]
  | some before =>
    if before == reach then reads
    else reads.map fun read => if read.1 == value then (value, .elsewhere) else read

def Kernel.reads (kernel : Kernel) : Reads :=
  let add {space : Shape} (inPlace : Reach) (reads : Reads) (expr : Expr space) : Reads :=
    expr.foldl (init := reads) fun reads inst =>
      match inst.reads? with
      | some (value, here) => reads.add value (if here then inPlace else .elsewhere)
      | none => reads
  -- What a walk starts from is read before it, so nothing can take its place.
  let starts (loop : Loop kernel.shape) : Reads :=
    loop.carries.foldl (init := []) fun reads carry =>
      match carry.start with
      | .own value => reads.add value .elsewhere
      | .const _ => reads
  add .here (kernel.loop.elim [] fun loop => add .walking (starts loop) loop.body) kernel.expr

/--
A program as kernels, each after those that make what it reads. Lowering makes one for each value,
or for the two that the parts of a long scan make, and fusing puts more of what one makes and the
next reads into one. No value has a buffer yet.
-/
structure Program where
  /-- The type of each value. -/
  types : Array Ty := #[]
  /-- The number of each parameter that a kernel reads or the caller takes back, and its value. -/
  inputs : Array (Nat × ValueId) := #[]
  kernels : Array Kernel := #[]
  outputs : Array ValueId := #[]

def Program.typeOf (program : Program) (value : ValueId) : Ty :=
  program.types.getD value (.tensor .f32 #[])

end Glean.Lower

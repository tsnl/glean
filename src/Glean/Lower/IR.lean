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
  /-- What the fold before comes to here, of the `index`th value that it folds. -/
  | folded (d : DType) (index : Nat)
  /--
  `f` of `xs`. If it is rounded `apart`, no compiler may round it together with what reads it, as
  WGSL lets one do with the product of `a * b + c`.
  -/
  | apply {args : List DType} {d : DType} (f : ScalarFn args d) (xs : List LocalId)
      (apart : Bool := false)

def Inst.dtype {space : Shape} : Inst space → DType
  | .load d _ | .gather (d := d) .. | .spread (d := d) .. | .folded d _ | .apply (d := d) .. => d
  | .place _ => .i32

/-- The value that `inst` reads, if it reads one, and whether that is only at its own place. -/
def Inst.reads? {space : Shape} : Inst space → Option (ValueId × Bool)
  | .load _ { value, view, .. } => some (value, view.dense)
  | .gather value .. | .spread { value, .. } .. => some (value, false)
  | .place _ | .folded .. | .apply .. => none

/-- `inst`, where the local `x` that it reads is called `f x`. -/
def Inst.rename {space : Shape} (f : LocalId → LocalId) : Inst space → Inst space
  | .gather value numel x outside => .gather value numel (f x) outside
  | .apply g xs apart => .apply g (xs.map f) apart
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
  | .folded _ i, .folded _ j => i == j
  | .apply (d := d) f xs apart, .apply (d := e) g ys apart' =>
    d == e && xs == ys && apart == apart' && sameScalarFn f g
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

/--
Folds of locals of `body`, each `values` by its own `Fold` and from the identity of that, at each
place of `shape`: over the places of `space` that have its coordinates. Its axis `i` is the axis
`axes i` of `space`, whose others are folded.
-/
structure FoldLoop (shape : Shape) where
  {space : Shape}
  axes : Fin shape.size → Fin space.size
  same : ∀ i, space[axes i] = shape[i]
  body : Expr space
  values : Array (LocalId × Fold)

/-- The axes that `fold` goes over at each place, of those with more than one element. -/
def FoldLoop.over {shape : Shape} (fold : FoldLoop shape) : List (Fin fold.space.size) :=
  (List.finRange fold.space.size).filter fun axis =>
    fold.space[axis] != 1 && !(List.finRange shape.size).any (fold.axes · == axis)

/--
Which locals of the body are the same in every round, as the axes that `fold` goes over change
nothing that they read.
-/
def FoldLoop.steady {shape : Shape} (fold : FoldLoop shape) : Array Bool :=
  let still (view : View fold.space) : Bool := fold.over.all (view.strides[·] == 0)
  fold.body.foldl (init := #[]) fun steady inst => steady.push <| match inst with
    | .load _ { view, .. } | .place view => still view
    | .gather _ _ x _ => steady[x]!
    | .apply .index .. | .spread .. | .folded .. => false
    | .apply _ xs _ => xs.all (steady[·]!)

/-- Where a local goes that a thread computes at a place. -/
inductive Target where
  | here
  /--
  To the place that the local `place` holds, of a value that has `numel`, where `f` folds what goes
  to one, from its identity. The place may be another thread's, so this takes atomics, and nothing
  can read the value until every thread is done.
  -/
  | there (place : LocalId) (numel : Nat) (f : Fold)

private def Target.rename (f : LocalId → LocalId) : Target → Target
  | .here => .here
  | .there place numel g => .there (f place) numel g

--
-- Kernels
--

/-- A local of a kernel that is a value: what another kernel reads, or the caller takes. -/
structure Write where
  value : ValueId
  source : LocalId
  target : Target := .here

def Write.rename (f : LocalId → LocalId) (write : Write) : Write :=
  { write with source := f write.source, target := write.target.rename f }

/--
What one dispatch computes, after `linalg.generic` of MLIR: a thread for each place of `shape`
computes `expr`, which reads what `fold` comes to there, if there is one, as `.folded`.
-/
structure Kernel where
  {shape : Shape}
  fold : Option (FoldLoop shape) := none
  expr : Expr shape
  writes : Array Write
  /-- Values that it computes and does not load, though others compute them too. -/
  again : List ValueId := []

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
  add .here (kernel.fold.elim [] fun fold => add .folding [] fold.body) kernel.expr

/-- How many buffers a kernel may bind: WebGPU's default limit for one shader stage. -/
private def maxBindings : Nat := 8

def Kernel.fits (kernel : Kernel) : Bool :=
  kernel.reads.length + kernel.writes.size ≤ maxBindings

/--
`into` and then `expr`, with what each local of `expr` became. Neither computes a local twice, and
nor do both as one. An instruction is the local of `into` that `made` says it is, or that `into`
computes by the same one. Two instructions of `expr` itself make one local only once two locals that
they read have become one, so what `expr` added is searched from then on alone: to search it for
every instruction would make a chain of maps cubic to fuse.
-/
def Expr.append
    {space : Shape}
    (into : Expr space)
    (made : Inst space → Option LocalId)
    (expr : Expr space)
  : Expr space × (LocalId → LocalId) :=
  if into.isEmpty then (expr, id) else
  let start := (into, (#[] : Array LocalId), false)
  let (both, names, _) := expr.foldl (init := start) fun (both, names, merged) inst =>
    let inst := inst.rename (names.getD · 0)
    let known := made inst <|> (if merged then both else into).findIdx? (·.same inst)
    -- Both are asked for before a push, which would copy an array that is still needed.
    let merged := merged || known.any names.contains
    let name := known.getD both.size
    (if known.isSome then both else both.push inst, names.push name, merged)
  (both, (names.getD · 0))

/--
A program as kernels, each after those that make what it reads. Lowering makes one for each value,
the next pass computes maps in the kernels that read them, and fusing puts more of what one makes
and the next reads into one. No value has a buffer yet.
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

/-- The bytes of a buffer for `value` alone. -/
def Program.bytesOf (program : Program) (value : ValueId) : Nat :=
  let { dtype, shape } := program.typeOf value
  dtype.bufferBytes shape.numel

end Glean.Lower

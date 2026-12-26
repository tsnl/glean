import Lean
import Std.Data.HashSet
import Glean.Core

namespace Glean

--
-- Traced values
--

/--
What stands for the graph of a traced value: `hash` is that of the whole graph. `free` has bit `n`
set where the graph reads a parameter of a block named `n` that it does not hold, and `top` is
the highest name of a block that it holds or reads a parameter of.
-/
private structure Info where
  hash : UInt64
  free : Nat := 0
  top : Nat := 0

private def Info.tag (tag : UInt64) : Info :=
  { hash := tag }

private def Info.mix (a b : Info) : Info :=
  { hash := mixHash a.hash b.hash, free := a.free ||| b.free, top := max a.top b.top }

/-- Whether a graph reads a parameter of one of the blocks whose names are the bits of `inner`. -/
private def Info.reads (info : Info) (inner : Nat) : Bool :=
  info.free &&& inner != 0

mutual
  /--
  A value of type `ty` as the graph that computes it: tracing a function builds one, and two
  values with the same graph are one value. `error` is a value that could not be built, which
  fails a term that depends on it.
  -/
  inductive Rep : Ty → Type where
    | private prim {args : List Ty} {res : Ty}
        (info : Info)
        (p : Prim args res)
        (operands : HList Rep args)
      : Rep res
    | private param {ty : Ty} (binder index : Nat) : Rep ty
    | private result {outs : List Ty} {ty : Ty} (block : Block outs) (index : Member ty outs)
      : Rep ty
    | error {ty : Ty} (message : String) : Rep ty

  /--
  `Term.loop` before its `rest`: `body` over parameters named `name`, which start as `init` and
  then are what the body recurs with.
  -/
  inductive Block : List Ty → Type where
    | private mk {state outs : List Ty}
        (info : Info)
        (name : Nat)
        (init : HList Rep state)
        (body : Step state outs)
      : Block outs

  /-- How a block's body ends: `Term.exit`, a `Term.recur` to the block, or a `Term.branch`. -/
  inductive Step : List Ty → List Ty → Type where
    | exit {state outs : List Ty} (results : HList Rep outs) : Step state outs
    | recur {state outs : List Ty} (next : HList Rep state) : Step state outs
    | branch {state outs : List Ty}
        (flag : Rep (.tensor .i32 #[]))
        (ifNonzero ifZero : Step state outs)
      : Step state outs
end

/-- A tensor of a program: the graph that computes one, which holds no numbers. -/
abbrev Tensor (d : DType) (shape : Shape) := Rep (.tensor d shape)
abbrev Scalar (d : DType) := Tensor d #[]

abbrev Reps : List Ty → Type :=
  HList Rep

private def Block.info {outs : List Ty} : Block outs → Info
  | .mk info _ _ _ => info

private def Rep.info {ty : Ty} : Rep ty → Info
  | .prim info _ _ => info
  | .param binder index =>
    { hash := mixHash 1 (mixHash (hash binder) (hash index)), free := 1 <<< binder, top := binder }
  | .result block index => (Info.tag (mixHash 2 (hash index.position))).mix block.info
  | .error message => Info.tag (mixHash 3 (hash message))

private def infoOf {tys : List Ty} (reps : Reps tys) : Info :=
  (reps.toList (·.info)).foldl Info.mix (Info.tag 0)

private def Step.info {state outs : List Ty} : Step state outs → Info
  | .exit results => (Info.tag 4).mix (infoOf results)
  | .recur next => (Info.tag 5).mix (infoOf next)
  | .branch flag ifNonzero ifZero =>
    (((Info.tag 6).mix flag.info).mix ifNonzero.info).mix ifZero.info

deriving instance Hashable for DType, Ty, ReduceOp

private def Op.tag : {k : Nat} → Op k → UInt64
  | _, .neg => 0
  | _, .add => 1
  | _, .sub => 2
  | _, .mul => 3
  | _, .div => 4
  | _, .exp => 5
  | _, .sqrt => 6

private def View.hash {shape : Shape} (view : View shape) : UInt64 :=
  Hashable.hash (view.offset, view.strides.toArray)

private def Prim.hash : {args : List Ty} → {res : Ty} → Prim args res → UInt64
  | _, _, .literal value => mixHash 0 (Hashable.hash (value.toArray.map Datatype.toBits))
  | _, _, .op operator => mixHash 1 operator.tag
  | _, _, .reduce operator axis =>
    mixHash 2 (mixHash (Hashable.hash operator) (Hashable.hash axis.val))
  | _, _, .view read _ => mixHash 3 read.hash
  | _, _, .scatterAdd read _ => mixHash 4 read.hash
  | _, _, .lt => 5
  | _, _, .select => 6
  | _, _, .convert how => mixHash 7 (if how == .bits then 1 else 0)
  | _, _, .coordinate axis => mixHash 8 (Hashable.hash axis.val)
  | _, _, .gather => 9
  | _, _, .scatterAddAt => 10

def Rep.apply
    {args : List Ty}
    {res : Ty}
    (p : Prim args res)
    (operands : Reps args)
  : Rep res :=
  .prim ((Info.tag (mixHash p.hash (hash res))).mix (infoOf operands)) p operands

--
-- Literals
--

def literal {d : DType} {shape : Shape} (value : Value d.Host shape) : Tensor d shape :=
  Rep.apply (.literal value) .nil

def Scalar.lit {d : DType} (value : d.Host) : Scalar d :=
  literal ⟨#[value], rfl⟩

--
-- Views
--

/--
`t` read as `read` reads any view of its shape, which `inRange` says stays inside whatever tensor
that view is inside. If `t` is itself a view, this is one view of what `t` views. No `read` can
flatten `t`, since that would not stay inside for a view whose elements are apart.
-/
def Tensor.view
    {d : DType}
    {shape inner : Shape}
    (t : Tensor d shape)
    (read : View shape → View inner)
    (inRange : {raw : Shape} → {v : View shape} → v.InRange raw → (read v).InRange raw)
  : Tensor d inner :=
  match t with
  | .prim _ (.view outer inside) (.cons base .nil) =>
    Rep.apply (.view (read outer) (inRange inside)) (.cons base .nil)
  | t => Rep.apply (.view (read (.id shape)) (inRange (.id shape))) (.cons t .nil)

/-- `t` with its axis `i` as the axis `f i` of `renamed`, and the same all along any other. -/
private def Tensor.rename
    {d : DType}
    {shape renamed : Shape}
    (t : Tensor d shape)
    (f : Fin shape.size → Fin renamed.size)
    (same : ∀ i, renamed[f i] = shape[i])
  : Tensor d renamed :=
  t.view (·.rename f) (·.rename same)

/-- `counts[i]` elements of `t` along each axis `i`: those that `slices i` says. -/
def Tensor.slice
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (counts : Vector Nat shape.size)
    (slices : (i : Fin shape.size) → Slice shape[i] counts[i])
  : Tensor d counts.toArray :=
  t.view (·.narrow counts slices) (·.narrow counts slices)

/-- The elements of `t` at `index` of `axis`, without that axis. -/
def Tensor.pick
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (axis : Fin shape.size)
    (index : Nat)
    (inRange : index < shape[axis] := by simp <;> omega)
  : Tensor d (shape.eraseAxis axis) :=
  t.view (·.pick axis index) (·.pick inRange)

def Tensor.broadcast
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (leading : Shape)
  : Tensor d (leading ++ shape) :=
  t.rename (fun i => ⟨leading.size + i.val, by simp⟩) (by simp)

/-- `t` with an axis after its own for each of `trailing`, the same all along it. -/
def Tensor.broadcastTrailing
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (trailing : Shape)
  : Tensor d (shape ++ trailing) :=
  t.rename (fun i => ⟨i.val, by simp; omega⟩) (by simp)

def Tensor.insertBroadcast
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (axis : Fin (shape.size + 1))
    (dim : Nat)
  : Tensor d (shape.insertAxis axis dim) :=
  t.rename
    (fun i =>
      if i.val < axis.val then
        ⟨i.val, by simp [Shape.insertAxis_eq]⟩
      else
        ⟨i.val + 1, by simp [Shape.insertAxis_eq]⟩)
    (by
      intro i
      simp only [Shape.insertAxis_eq, Fin.getElem_fin]
      split
      · simp [Array.getElem_insertIdx, *]
      · have above : ¬(i.val + 1 < axis.val) := by omega
        have apart : ¬(i.val + 1 = axis.val) := by omega
        simp [Array.getElem_insertIdx, above, apart])

def Tensor.permute
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (perm : Perm shape.size)
  : Tensor d (shape.permute perm) :=
  t.rename (fun i => ⟨(perm.inv.axes[i]).val, by simp [Shape.permute]⟩)
    (fun i => by simpa [Shape.permute] using congrArg (shape[·]) (perm.axes_inv i))

def Tensor.swapAxes
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (i j : Fin shape.size)
  : Tensor d (shape.swapAxes i j) :=
  t.permute (Perm.swap i j)

--
-- Transposes of views
--

/-- `t` as the view that undoes `view`, if that one only reorders the axes of its tensor. -/
private def Tensor.reordered
    {d : DType}
    {raw shape : Shape}
    (view : View shape)
    (t : Tensor d shape)
  : Option (Tensor d raw) := do
  let axes ← (Vector.ofFn fun i : Fin shape.size =>
    (List.finRange raw.size).find? fun j =>
      raw[j] == shape[i] && (View.id raw).strides[j] == view.strides[i]).mapM id
  if same : ∀ i : Fin shape.size, raw[axes[i]] = shape[i] then
    guard (view.rename (renamed := raw) (axes[·])).dense
    pure (t.rename (axes[·]) same)
  else none

/-- `Tensor.scatterAdd`, where only the first `count` axes may read an element more than once. -/
private def Tensor.scatterAddFrom
    {d : DType}
    {raw : Shape}
  : {shape : Shape} → (count : Nat) → (view : View shape) → view.InRange raw → Tensor d shape →
      Tensor d raw
  | _, 0, view, inRange, t =>
    (t.reordered view).getD (Rep.apply (.scatterAdd view inRange) (.cons t .nil))
  | shape, i + 1, view, inRange, t =>
    if repeated : ∃ inside : i < shape.size, 0 < shape[i] ∧ view.strides[i] = 0 then
      let axis : Fin shape.size := ⟨i, repeated.1⟩
      let summed := Rep.apply (.reduce .add axis) (.cons t .nil)
      scatterAddFrom i (view.pick axis 0) (inRange.pick repeated.2.1) summed
    else scatterAddFrom i view inRange t

/--
The transpose of reading through `view`: each element is the sum of the elements of `t` that the
view reads there, so 0 where it reads none. Lowering refuses a `view` that slides a window along an
axis, which no operation on views makes.
-/
def Tensor.scatterAdd
    {d : DType}
    {raw shape : Shape}
    (view : View shape)
    (inRange : view.InRange raw)
    (t : Tensor d shape)
  : Tensor d raw :=
  Tensor.scatterAddFrom shape.size view inRange t

--
-- Elementwise arithmetic
--

private def Tensor.binary
    {d : DType}
    {shape : Shape}
    (op : Op 2)
    (a b : Tensor d shape)
  : Tensor d shape :=
  Rep.apply (.op (d := d) (shape := shape) op) (.cons a (.cons b .nil))

private def Tensor.unary {d : DType} {shape : Shape} (op : Op 1) (x : Tensor d shape)
  : Tensor d shape :=
  Rep.apply (.op (d := d) (shape := shape) op) (.cons x .nil)

instance {d : DType} {shape : Shape} : Neg (Tensor d shape) :=
  ⟨Tensor.unary .neg⟩

instance {d : DType} {shape : Shape} : Add (Tensor d shape) := ⟨Tensor.binary .add⟩
instance {d : DType} {shape : Shape} : Sub (Tensor d shape) := ⟨Tensor.binary .sub⟩
instance {d : DType} {shape : Shape} : Mul (Tensor d shape) := ⟨Tensor.binary .mul⟩
instance {d : DType} {shape : Shape} : Div (Tensor d shape) := ⟨Tensor.binary .div⟩

/-- The remainder of an integer division, which rounds toward zero. -/
private def Tensor.remainder {d : DType} {shape : Shape} (a b : Tensor d shape) : Tensor d shape :=
  a - a / b * b

instance {shape : Shape} : Mod (Tensor .i32 shape) := ⟨Tensor.remainder⟩
instance {shape : Shape} : Mod (Tensor .u32 shape) := ⟨Tensor.remainder⟩

def Tensor.exp {d : DType} {shape : Shape} (x : Tensor d shape) : Tensor d shape :=
  x.unary .exp

def Tensor.sqrt {d : DType} {shape : Shape} (x : Tensor d shape) : Tensor d shape :=
  x.unary .sqrt

/-- `1` where `a` is less than `b`, and `0` elsewhere. -/
def Tensor.lt {d : DType} {shape : Shape} (a b : Tensor d shape) : Tensor .i32 shape :=
  Rep.apply .lt (.cons a (.cons b .nil))

/-- `ifNonzero` where `mask` is nonzero, and `ifZero` elsewhere. -/
def Tensor.select
    {d : DType}
    {shape : Shape}
    (mask : Tensor .i32 shape)
    (ifNonzero ifZero : Tensor d shape)
  : Tensor d shape :=
  Rep.apply .select (.cons mask (.cons ifNonzero (.cons ifZero .nil)))

--
-- Conversions
--

private def Tensor.convert
    {d : DType}
    {shape : Shape}
    (how : Conversion)
    (x : Tensor d shape)
    (dtype : DType)
  : Tensor dtype shape :=
  if same : d = dtype then same ▸ x else Rep.apply (.convert how) (.cons x .nil)

/-- `x` as the nearest values of `dtype`: toward zero for an integer, which saturates. -/
def Tensor.cast {d : DType} {shape : Shape} (x : Tensor d shape) (dtype : DType)
  : Tensor dtype shape :=
  x.convert .value dtype

/-- The values of `dtype` with the bits of `x`. -/
def Tensor.bitcast {d : DType} {shape : Shape} (x : Tensor d shape) (dtype : DType)
  : Tensor dtype shape :=
  x.convert .bits dtype

--
-- Indexed reads and writes
--

/-- At each element of `shape`, its coordinate along `axis`. -/
def coordinate (shape : Shape) (axis : Fin shape.size) : Tensor .i32 shape :=
  Rep.apply (.coordinate axis) .nil

/-- The element of `t`, in row-major order, at each of `indices`: 0 where one is outside `t`. -/
def Tensor.gather
    {d : DType}
    {raw shape : Shape}
    (t : Tensor d raw)
    (indices : Tensor .i32 shape)
  : Tensor d shape :=
  Rep.apply .gather (.cons t (.cons indices .nil))

/--
A `raw`-shaped tensor of 0 with each element of `t` added to the element at its index in
`indices`, in row-major order: the transpose of `gather`. An element whose index is outside `raw`
goes nowhere.
-/
def Tensor.scatterAddAt
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (raw : Shape)
    (indices : Tensor .i32 shape)
  : Tensor d raw :=
  Rep.apply .scatterAddAt (.cons t (.cons indices .nil))

--
-- Reductions and fills
--

def Tensor.reduce
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (op : ReduceOp)
    (axis : Fin shape.size)
  : Tensor d (shape.eraseAxis axis) :=
  Rep.apply (.reduce (d := d) (shape := shape) op axis) (.cons t .nil)

/-- `value` at every coordinate of `shape`: one scalar, broadcast without a copy. -/
def fill {d : DType} (shape : Shape) (value : d.Host) : Tensor d shape :=
  (Array.append_empty : shape ++ #[] = shape) ▸ (Scalar.lit value).broadcast shape

/-- A numeral is a tensor filled with it, by way of `Datatype.ofFloat` and its rounding. -/
instance {d : DType} {shape : Shape} {n : Nat} : OfNat (Tensor d shape) n :=
  ⟨fill shape (Datatype.ofFloat n.toFloat)⟩

instance {d : DType} {shape : Shape} : OfScientific (Tensor d shape) :=
  ⟨fun mantissa exponentSign exponent =>
    fill shape (Datatype.ofFloat (OfScientific.ofScientific mantissa exponentSign exponent))⟩

def Tensor.relu {d : DType} {shape : Shape} (x : Tensor d shape) : Tensor d shape :=
  Tensor.select (Tensor.lt 0 x) x 0

def Tensor.abs {d : DType} {shape : Shape} (x : Tensor d shape) : Tensor d shape :=
  Tensor.select (Tensor.lt x 0) (-x) x

/-- The greater of `a` and `b` at each element. -/
def Tensor.maximum {d : DType} {shape : Shape} (a b : Tensor d shape) : Tensor d shape :=
  Tensor.select (a.lt b) b a

/-- The lesser of `a` and `b` at each element. -/
def Tensor.minimum {d : DType} {shape : Shape} (a b : Tensor d shape) : Tensor d shape :=
  Tensor.select (a.lt b) a b

def Tensor.sum {d : DType} {shape : Shape} (t : Tensor d shape) : Tensor d #[] :=
  if h : 0 < shape.size then
    (t.reduce .add ⟨0, h⟩).sum
  else
    Array.eq_empty_of_size_eq_zero (Nat.eq_zero_of_not_pos h) ▸ t
termination_by shape.size
decreasing_by simp [Shape.eraseAxis_eq]; omega

def Tensor.mean {d : DType} {shape : Shape} (t : Tensor d shape) : Tensor d #[] :=
  t.sum / fill #[] (Datatype.ofFloat shape.numel.toFloat)

--
-- Blocks
--

private def parameters (binder : Nat) (tys : List Ty) : Reps tys :=
  (HList.members tys).map (G := Rep) fun index => .param binder index.position

/--
A name for the block whose body `trace` traces over parameters of types `tys`, found by tracing
it over parameters named 0: one above the name of every block the body holds, and of every block
it is inside and reads a parameter of. A block it holds that reads its parameters is named above
it in turn, and one that reads none of them is the same block under either name. So no two blocks
around a value have one name, and a graph over the parameters of one is never taken for the same
graph over those of another.
-/
private def nameOf (tys : List Ty) (trace : Reps tys → Info) : Nat :=
  (trace (parameters 0 tys)).top + 1

/--
`Term.loop`, traced: the results of `body` on `init`, or on the state it last recurs with. The
body is traced twice, first to name its parameters.

A value is computed inside the block only if it depends on the state the body is given. Whatever
else the body reads is computed before the block, whether or not the body gets to read it, and
that includes a loop: one that must not run unless the body reaches it has to read the state.
-/
def iterate
    {state outs : List Ty}
    (init : Reps state)
    (body : Reps state → Step state outs)
  : Reps outs :=
  let name := nameOf state (body · |>.info)
  let step := body (parameters name state)
  let inside := step.info
  let info := ((Info.tag (hash name)).mix (infoOf init)).mix
    { inside with free := inside.free &&& ((1 <<< name) - 1), top := name }
  (HList.members outs).map (G := Rep) (.result (.mk info name init step) ·)

--
-- Terms from traces
--

/-- The hash of the graph each variable of a context is bound to. -/
private abbrev Hashes : List Ty → Type :=
  HList fun _ => UInt64

private def hashesOf {tys : List Ty} (reps : Reps tys) : Hashes tys :=
  reps.map (G := fun _ => UInt64) (·.info.hash)

private def Hashes.binds (hash : UInt64) : {values : List Ty} → Hashes values → Bool
  | _, .nil => false
  | _, .cons bound rest => bound == hash || Hashes.binds hash rest

/-- The variable bound to the graph with `hash`, which the graph's type says has type `ty`. -/
private def Hashes.find
    (ty : Ty)
    (hash : UInt64)
  : {values : List Ty} → Hashes values → Except String (Member ty values)
  | [], .nil => .error "trace: a value is used outside the loop or the function it is traced in"
  | head :: _, .cons bound rest =>
    if bound == hash then
      if h : head = ty then .ok (h ▸ .head)
      else .error s!"trace: values of types {repr head} and {repr ty} have one hash"
    else do
      pure (.tail (← Hashes.find ty hash rest))

/--
The bindings made so far of a term over `outer`: `wrap` puts them around a term over the `values`
they bind, each the graph with its hash in `hashes`. `passed` holds the graphs found to read a
parameter that is not bound here, which are not worth going into again.
-/
private structure Scope (outer : Context) where
  values : List Ty
  hashes : Hashes values
  passed : Std.HashSet UInt64 := {}
  wrap : {tys : List Ty} → Term ⟨values, outer.labels⟩ tys → Term outer tys

/-- A scope with the bindings of `scope` in reach, for a term that goes inside them. -/
private def Scope.inside {outer : Context} (scope : Scope outer)
  : Scope ⟨scope.values, outer.labels⟩ :=
  { values := scope.values, hashes := scope.hashes, wrap := id }

private def Scope.vars
    {outer : Context}
    {tys : List Ty}
    (scope : Scope outer)
    (reps : Reps tys)
  : Except String (Vars scope.values tys) :=
  reps.mapM (G := fun ty => Member ty scope.values) fun {ty} rep =>
    Hashes.find ty rep.info.hash scope.hashes

private def Scope.let_
    {outer : Context}
    {args : List Ty}
    {res : Ty}
    (scope : Scope outer)
    (hash : UInt64)
    (p : Prim args res)
    (operands : Reps args)
  : Except String (Scope outer) := do
  let operands ← scope.vars operands
  pure { scope with
    values := res :: scope.values
    hashes := .cons hash scope.hashes
    wrap := fun body => scope.wrap (.let_ p operands body) }

private abbrev Bind (outer : Context) :=
  StateT (Scope outer) (Except String)

/--
Whether to go into a graph that is not bound: always if it can be bound here, and once if it
reads a parameter of the blocks `inner`.
-/
private def enters {outer : Context} (inner : Nat) (info : Info) : Bind outer Bool := do
  let scope ← get
  if Hashes.binds info.hash scope.hashes then
    pure false
  else if info.reads inner then
    set { scope with passed := scope.passed.insert info.hash }
    pure !scope.passed.contains info.hash
  else
    pure true

mutual
  /--
  Bind every value `rep` depends on that reads no parameter of the blocks `inner`, which are not
  entered yet: `rep` itself, if it reads none. So what a block reads from outside it is bound
  before it, and inside it only what depends on its parameters.
  -/
  private def bindRep
      {outer : Context}
      (inner : Nat)
    : {ty : Ty} → Rep ty → Bind outer Unit
    | _, .error message => throw message
    | _, .param .. => pure ()
    | _, .prim info p operands => do
      if ← enters inner info then
        bindAll inner operands
        unless info.reads inner do
          set (← (← get).let_ info.hash p operands)
    | _, rep@(.result block _) => do
      unless Hashes.binds rep.info.hash (← get).hashes do
        bindBlock inner block

  private def bindAll
      {outer : Context}
      (inner : Nat)
    : {tys : List Ty} → Reps tys → Bind outer Unit
    | _, .nil => pure ()
    | _, .cons head tail => do
      bindRep inner head
      bindAll inner tail

  private def bindStep
      {outer : Context}
      (inner : Nat)
    : {state outs : List Ty} → Step state outs → Bind outer Unit
    | _, _, .exit results => bindAll inner results
    | _, _, .recur next => bindAll inner next
    | _, _, .branch flag ifNonzero ifZero => do
      bindRep inner flag
      bindStep inner ifNonzero
      bindStep inner ifZero

  private def bindBlock
      {outer : Context}
      (inner : Nat)
    : {outs : List Ty} → Block outs → Bind outer Unit
    | outs, block@(.mk (state := state) info name init body) => do
      if ← enters inner info then
        bindAll inner init
        bindStep (inner ||| 1 <<< name) body
        unless info.reads inner do
          let scope ← get
          let init ← scope.vars init
          let entered : Scope ⟨state ++ scope.values, state :: outer.labels⟩ :=
            { values := state ++ scope.values
              hashes := (hashesOf (parameters name state)).append scope.hashes
              wrap := id }
          let body ← endStep .head body entered
          let results := (HList.members outs).map (G := Rep) (.result block ·)
          set { scope with
            values := outs ++ scope.values
            hashes := (hashesOf results).append scope.hashes
            wrap := fun rest => scope.wrap (.loop init body rest) }

  /-- The term that `step` ends, around the bindings of `scope` and those `step` adds to them. -/
  private def endStep
      {c : Context}
      {state : List Ty}
      (label : Member state c.labels)
    : {outs : List Ty} → Step state outs → Scope c → Except String (Term c outs)
    | _, .exit results, scope => do
      let (_, scope) ← (bindAll 0 results).run scope
      pure (scope.wrap (.exit (← scope.vars results)))
    | _, .recur next, scope => do
      let (_, scope) ← (bindAll 0 next).run scope
      pure (scope.wrap (.recur label (← scope.vars next)))
    | _, .branch flag ifNonzero ifZero, scope => do
      let (_, scope) ← (bindRep 0 flag).run scope
      let .cons flag .nil ← scope.vars (.cons flag .nil)
      let ifNonzero ← endStep (c := ⟨scope.values, c.labels⟩) label ifNonzero scope.inside
      let ifZero ← endStep (c := ⟨scope.values, c.labels⟩) label ifZero scope.inside
      pure (scope.wrap (.branch flag ifNonzero ifZero))
end

/--
The `Term` of `f`, traced over a parameter for each input, with a binding for each value its
results depend on.
-/
def stageTerm
    {inputs outputs : List Ty}
    (f : Reps inputs → Reps outputs)
  : Except String (Term ⟨inputs, []⟩ outputs) := do
  let parameters := parameters (nameOf inputs (infoOf <| f ·)) inputs
  let outputs := f parameters
  let root : Scope ⟨inputs, []⟩ := { values := inputs, hashes := hashesOf parameters, wrap := id }
  let (_, scope) ← (bindAll 0 outputs).run root
  pure (scope.wrap (.exit (← scope.vars outputs)))

--
-- PyTree
--

/--
A record whose leaves are `F d shape` for its last parameter `F`, after Haskell's higher-kinded
data. One declaration then names the symbolic tensors `P Tensor`, the elements on a device
`P Buffer`, and anything else stored per leaf, all with the same dtypes and shapes.
`Pos d shape` names the leaves of dtype `d` and shape `shape`, so `P F` holds exactly one
`F d shape` at each position.
-/
class PyTree (P : (DType → Shape → Type) → Type) where
  Pos : DType → Shape → Type
  get {F : DType → Shape → Type} {d : DType} {shape : Shape} : P F → Pos d shape → F d shape
  generateM
      {M : Type → Type}
      [Monad M]
      {F : DType → Shape → Type}
      (leaf : (d : DType) → (shape : Shape) → Pos d shape → M (F d shape))
    : M (P F)

def PyTree.generate
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    {F : DType → Shape → Type}
    (leaf : (d : DType) → (shape : Shape) → Pos P d shape → F d shape)
  : P F :=
  Id.run (generateM fun d shape pos => pure (leaf d shape pos))

def PyTree.zipWith
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    {F G H : DType → Shape → Type}
    (leaf : (d : DType) → (shape : Shape) → F d shape → G d shape → H d shape)
    (a : P F)
    (b : P G)
  : P H :=
  generate fun d shape pos => leaf d shape (get a pos) (get b pos)

def PyTree.mapM
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    {M : Type → Type}
    [Monad M]
    {F G : DType → Shape → Type}
    (leaf : (d : DType) → (shape : Shape) → F d shape → M (G d shape))
    (a : P F)
  : M (P G) :=
  generateM fun d shape pos => leaf d shape (get a pos)

def PyTree.map
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    {F G : DType → Shape → Type}
    (leaf : (d : DType) → (shape : Shape) → F d shape → G d shape)
    (a : P F)
  : P G :=
  generate fun d shape pos => leaf d shape (get a pos)

def PyTree.toList
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    {F : DType → Shape → Type}
    {α : Type}
    (f : (d : DType) → (shape : Shape) → F d shape → α)
    (a : P F)
  : List α :=
  let collect : StateM (List α) (P fun _ _ => Unit) :=
    mapM (fun d shape leaf => modify (f d shape leaf :: ·)) a
  (Id.run (collect.run [])).2.reverse

/-- The type of each leaf of the pytree `P`, in traversal order. -/
def PyTree.tys (P : (DType → Shape → Type) → Type) [PyTree P] : List Ty :=
  PyTree.toList (fun d shape _ => .tensor d shape)
    (PyTree.generate (P := P) (F := fun _ _ => Unit) fun _ _ _ => ())

--
section

open Lean Elab Command Meta Deriving

-- `deriving PyTree`
--

/-- `DType → Shape → Type`, the kind of a pytree's leaf functor. -/
private def leafKind : MetaM Expr := do
  mkArrow (mkConst ``DType) (← mkArrow (mkConst ``Shape) (mkSort .one))

/-- `(DType → Shape → Type) → Type`: a parameter of this type is itself a pytree. -/
private def pyTreeKind : MetaM Expr := do
  mkArrow (← leafKind) (mkSort .one)

private def applicativeChain (ctor : Ident) (args : Array Lean.Term) : TermElabM Lean.Term := do
  args.foldlM (fun acc arg => `($acc <*> $arg)) (← `(pure $ctor))

/-- `name` relative to the current namespace, so a declaration can refer to itself by it. -/
private def relativeIdent (name : Name) : TermElabM Ident := do
  let current ← getCurrNamespace
  if current.isPrefixOf name then
    return mkIdent (name.replacePrefix current .anonymous)
  return mkIdent (`_root_ ++ name)

private abbrev BracketedBinder := TSyntax ``Parser.Term.bracketedBinder

private inductive FieldKind where
  | leaf (d shape : Lean.Term)
  | subtree (pyTree : Lean.Term)

private structure FieldInfo where
  name : Ident
  posCtor : Ident
  proj : Ident
  kind : FieldKind

private def mkParamBinders
    (outerParams : Array Expr)
  : TermElabM (Array Ident × Array BracketedBinder × Array BracketedBinder) := do
  let kind ← pyTreeKind
  let idents ← outerParams.mapM fun p => return mkIdent (← p.fvarId!.getUserName)
  let explicit ← (outerParams.zip idents).mapM fun (p, x) => do
    `(explicitBinderF| ($x : $(← PrettyPrinter.delab (← inferType p))))
  let implicit ← idents.mapM fun x => `(implicitBinderF| {$x})
  let inst ← (outerParams.zip idents).filterMapM fun (p, x) => do
    if ← isDefEq (← inferType p) kind then
      return some (← `(instBinderF| [PyTree $x]))
    return none
  let posBinders := explicit.map (⟨·.raw⟩) ++ inst.map (⟨·.raw⟩)
  let instBinders := implicit.map (⟨·.raw⟩) ++ inst.map (⟨·.raw⟩)
  return (idents, posBinders, instBinders)

private def analyzeFields
    (declName posName : Name)
    (leafFunctor : Expr)
    (fieldNames : Array Name)
    (fieldExprs : Array Expr)
  : TermElabM (Array FieldInfo) :=
  (fieldNames.zip fieldExprs).mapM fun (fieldName, fieldExpr) => do
    let fieldType ← whnfR (← inferType fieldExpr)
    let kind ← match fieldType.getAppFn == leafFunctor, fieldType.getAppArgs with
      | true, #[d, shape] =>
        pure (.leaf (← PrettyPrinter.delab d) (← PrettyPrinter.delab shape))
      | _, _ =>
        let subtree ← PrettyPrinter.delab (← mkLambdaFVars #[leafFunctor] fieldType).eta
        pure (.subtree subtree)
    return {
      name := mkIdent fieldName
      posCtor := ← relativeIdent (posName ++ fieldName)
      proj := mkCIdent (declName ++ fieldName)
      kind
    }

private def mkPosDecl
    (declName : Name)
    (posIdent : Ident)
    (binders : Array BracketedBinder)
    (pos : Lean.Term)
    (fields : Array FieldInfo)
  : TermElabM Command := do
  let ctorNames := fields.map (·.name)
  let ctorTypes ← fields.mapM fun field =>
    match field.kind with
    | .leaf d shape => `($pos $d $shape)
    | .subtree subtree =>
      `({d : DType} → {shape : Shape} → PyTree.Pos $subtree d shape → $pos d shape)
  if isPrivateName declName then
    `(private inductive $posIdent:ident $binders:bracketedBinder* : DType → Shape → Type
        where $[| $ctorNames:ident : $ctorTypes]*)
  else
    `(inductive $posIdent:ident $binders:bracketedBinder* : DType → Shape → Type
        where $[| $ctorNames:ident : $ctorTypes]*)

private def mkPyTreeInstance
    (ctorName : Name)
    (binders : Array BracketedBinder)
    (self pos : Lean.Term)
    (fields : Array FieldInfo)
  : TermElabM Command := do
  let leaf := mkIdent (← mkFreshUserName `leaf)
  let a := mkIdent (← mkFreshUserName `a)
  let p := mkIdent (← mkFreshUserName `pos)
  let getAlts ← fields.mapM fun field =>
    match field.kind with
    | .leaf _ _ => `(Parser.Term.matchAltExpr| | $(field.posCtor) => $(field.proj) $a)
    | .subtree _ =>
      `(Parser.Term.matchAltExpr| | $(field.posCtor) $p => PyTree.get ($(field.proj) $a) $p)
  let generated ← fields.mapM fun field =>
    match field.kind with
    | .leaf _ _ => `($leaf _ _ $(field.posCtor))
    | .subtree _ =>
      `(PyTree.generateM fun d shape pos => $leaf d shape ($(field.posCtor) pos))
  let body ← applicativeChain (mkCIdent ctorName) generated
  if fields.isEmpty then
    `(instance $binders:bracketedBinder* : PyTree $self where
        Pos := $pos
        get _ $p:ident := nomatch $p:ident
        generateM _ := $body)
  else
    `(instance $binders:bracketedBinder* : PyTree $self where
        Pos := $pos
        get $a:ident $p:ident := match $p:ident with $getAlts:matchAlt*
        generateM $leaf:ident := $body)

/--
For a structure `S params F`, declare `S.Pos params : DType → Shape → Type` with one constructor
per field, and a `PyTree (S params)` instance. A field whose type is `F d shape` is a leaf, named
by a constructor of `S.Pos params d shape`; any other field is a nested pytree, whose positions
its constructor wraps. A parameter of kind `(DType → Shape → Type) → Type` gets a `[PyTree _]`
binder.
-/
private def mkPyTreeCommands (declName : Name) : TermElabM (Array Command) := do
  let indVal ← getConstInfoInduct declName
  let ctorName := indVal.ctors[0]!
  let fieldNames := getStructureFields (← getEnv) declName
  let posName := privateToUserName declName ++ `Pos
  let posIdent ← relativeIdent posName
  forallTelescopeReducing (← getConstInfoCtor ctorName).type fun xs _ => do
    let params := xs.extract 0 indVal.numParams
    unless ← (params.back?.map fun p => do isDefEq (← inferType p) (← leafKind)).getD (pure false)
      do throwError "deriving PyTree requires a trailing `(DType → Shape → Type)` parameter"
    let (paramIdents, posBinders, instBinders) ← mkParamBinders params.pop
    let fields ← analyzeFields declName posName params.back! fieldNames
      (xs.extract indVal.numParams xs.size)
    let pos : Lean.Term := ⟨Syntax.mkApp posIdent paramIdents⟩
    let self : Lean.Term := ⟨Syntax.mkApp (mkCIdent declName) paramIdents⟩
    let posDecl ← mkPosDecl declName posIdent posBinders pos fields
    let instDecl ← mkPyTreeInstance ctorName instBinders self pos fields
    return #[posDecl, instDecl]

private def mkPyTreeInstanceHandler (declNames : Array Name) : CommandElabM Bool := do
  let #[declName] := declNames | return false
  unless isStructure (← getEnv) declName do return false
  for command in ← liftTermElabM (mkPyTreeCommands declName) do
    elabCommand command
  return true

initialize registerDerivingHandler ``PyTree mkPyTreeInstanceHandler

end

--
-- Pytrees as typed lists of their leaves
--

private def leavesOfList
    {G : Ty → Type}
  : (tys : List Ty) → List ((ty : Ty) × G ty) → Except String (HList G tys)
  | [], [] => .ok .nil
  | ty :: tys, ⟨found, leaf⟩ :: rest =>
    if h : found = ty then do
      pure (.cons (h ▸ leaf) (← leavesOfList tys rest))
    else
      .error s!"pytree: leaf type mismatch ({repr found} != {repr ty})"
  | _, _ => .error "pytree: leaf count mismatch"

private def nextLeaf
    {G : Ty → Type}
    (ty : Ty)
  : StateT (List ((ty : Ty) × G ty)) (Except String) (G ty) := do
  match ← get with
  | ⟨found, leaf⟩ :: rest =>
    if h : found = ty then
      set rest
      pure (h ▸ leaf)
    else
      throw s!"pytree: leaf type mismatch ({repr found} != {repr ty})"
  | [] => throw "pytree: leaf count mismatch"

/-- The leaves of `tree`, in traversal order, typed by `PyTree.tys`. -/
def PyTree.toHList
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    {G : Ty → Type}
    (tree : P fun d shape => G (.tensor d shape))
  : Except String (HList G (PyTree.tys P)) :=
  leavesOfList (tys P) (toList (fun d shape leaf => ⟨.tensor d shape, leaf⟩) tree)

/-- The pytree whose leaves, in traversal order, are `leaves`. -/
def PyTree.ofHList
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    {G : Ty → Type}
    (leaves : HList G (PyTree.tys P))
  : Except String (P fun d shape => G (.tensor d shape)) :=
  let build : StateT (List ((ty : Ty) × G ty)) (Except String) _ :=
    generateM fun d shape _ => nextLeaf (.tensor d shape)
  build.run' (leaves.toList fun {ty} leaf => ⟨ty, leaf⟩)


/-- A pytree whose every leaf is `Rep.error message`. -/
def PyTree.error
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (message : String)
  : P Tensor :=
  PyTree.generate fun _ _ _ => .error message

private def leavesOf
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (tree : P Tensor)
  : Reps (PyTree.tys P) :=
  match PyTree.toHList tree with
  | .ok leaves => leaves
  | .error message => (HList.members (PyTree.tys P)).map (G := Rep) fun _ => .error message

private def treeOf
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (leaves : Reps (PyTree.tys P))
  : P Tensor :=
  match PyTree.ofHList leaves with
  | .ok tree => tree
  | .error message => PyTree.error message

/-- The `Term` of a function between pytrees, over their leaves. -/
def stageFn
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (f : I Tensor → O Tensor)
  : Except String (Term ⟨PyTree.tys I, []⟩ (PyTree.tys O)) :=
  stageTerm fun inputs => leavesOf (f (treeOf inputs))

--
-- Control flow over pytrees
--

/-- Leave a loop with `results`. -/
def Step.done
    {O : (DType → Shape → Type) → Type}
    [PyTree O]
    {state : List Ty}
    (results : O Tensor)
  : Step state (PyTree.tys O) :=
  .exit (leavesOf results)

/-- Go back to the start of a loop with the state `next`. -/
def Step.again
    {S : (DType → Shape → Type) → Type}
    [PyTree S]
    {outs : List Ty}
    (next : S Tensor)
  : Step (PyTree.tys S) outs :=
  .recur (leavesOf next)

/-- The two ways on from an `if_`. -/
structure Arms (state outs : List Ty) where
  then_ : Step state outs
  else_ : Step state outs

/-- `then_` if the one element of `flag` is nonzero, and `else_` if it is zero. -/
def if_
    {state outs : List Ty}
    (flag : Scalar .i32)
    (arms : Arms state outs)
  : Step state outs :=
  .branch flag arms.then_ arms.else_

/--
Run `body` on `init`, and again on each state it goes back with, and return what the first run
that does not go back is done with. See `iterate` for what runs inside the loop.
-/
def loop
    {S O : (DType → Shape → Type) → Type}
    [PyTree S]
    [PyTree O]
    (init : S Tensor)
    (body : S Tensor → Step (PyTree.tys S) (PyTree.tys O))
  : O Tensor :=
  treeOf (iterate (leavesOf init) fun state => body (treeOf state))

/-- Replace the state by `body` of it while `cond` of it is nonzero. -/
def while_
    {S : (DType → Shape → Type) → Type}
    [PyTree S]
    (init : S Tensor)
    (cond : S Tensor → Scalar .i32)
    (body : S Tensor → S Tensor)
  : S Tensor :=
  loop init fun state => .branch (cond state) (.again (body state)) (.done state)

/--
Replace the state by `body` of it `count` times over. `body` is also given how many times it has
run before.
-/
def for_
    {S : (DType → Shape → Type) → Type}
    [PyTree S]
    (count : Scalar .i32)
    (init : S Tensor)
    (body : Scalar .i32 → S Tensor → S Tensor)
  : S Tensor :=
  let start : Reps (.tensor .i32 #[] :: PyTree.tys S) := .cons (0 : Scalar .i32) (leavesOf init)
  treeOf (iterate start fun
    | .cons done state =>
      let next := leavesOf (body done (treeOf state))
      .branch (Tensor.lt done count) (.recur (.cons (done + 1) next)) (.exit state))

/--
`ifNonzero` of `args` if the one element of `flag` is nonzero, and `ifZero` of them if not. Only
what an arm computes from `args` waits for the flag. Anything else an arm computes, a loop
included, runs whether or not the arm is taken: see `iterate`.
-/
def branch
    {A O : (DType → Shape → Type) → Type}
    [PyTree A]
    [PyTree O]
    (flag : Scalar .i32)
    (args : A Tensor)
    (ifNonzero ifZero : A Tensor → O Tensor)
  : O Tensor :=
  loop args fun args => .branch flag (.done (ifNonzero args)) (.done (ifZero args))

/--
`while_`, stopped after `bound` iterations if `cond` has not stopped it. Each iteration is a
`branch` of its own, so nothing recurs and there is a gradient, but the graph grows with `bound`.
A loop that always runs `count` times needs no `cond`: it is `count.repeat body init`.
-/
def whileAtMost
    {S : (DType → Shape → Type) → Type}
    [PyTree S]
    (bound : Nat)
    (init : S Tensor)
    (cond : S Tensor → Scalar .i32)
    (body : S Tensor → S Tensor)
  : S Tensor :=
  bound.repeat (fun state => branch (cond state) state body id) init

end Glean

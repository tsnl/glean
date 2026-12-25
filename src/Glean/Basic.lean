import Std.Data.HashSet
import Glean.PyTree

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
-- Functions of pytrees
--

private def leavesOf
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (tree : P Tensor)
  : Reps (PyTree.tys P) :=
  PyTree.leaves tree

private def treeOf
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (leaves : Reps (PyTree.tys P))
  : P Tensor :=
  PyTree.ofLeaves leaves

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

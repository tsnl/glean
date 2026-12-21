import Lean
import Std.Data.HashSet
import Glean.Core

namespace Glean

--
-- Traced values
--

/--
What stands for the graph of a traced value: `hash` is that of the whole graph. `free` has bit `n`
set where the graph reads a parameter of a block named `n` that it does not hold, and `jumps`
where it recurs to one. `top` is the highest name of a block that it holds, reads or recurs to.
-/
private structure Info where
  hash : UInt64
  free : Nat := 0
  jumps : Nat := 0
  top : Nat := 0

private def Info.tag (tag : UInt64) : Info :=
  { hash := tag }

private def Info.mix (a b : Info) : Info :=
  { hash := mixHash a.hash b.hash
    free := a.free ||| b.free
    jumps := a.jumps ||| b.jumps
    top := max a.top b.top }

/--
Whether a graph is bound inside the blocks whose names are the bits of `inner`, and not before
them: it reads a parameter of one, or it recurs to a block around it, which it must do only
where the body that holds it gets to.
-/
private def Info.staysIn (info : Info) (inner : Nat) : Bool :=
  info.free &&& inner != 0 || inner != 0 && info.jumps != 0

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
        (body : Step outs)
      : Block outs

  /--
  How a block's body ends: `Term.exit`, a `Term.recur` to the block named `name` that the body is
  in, or a `Term.branch`. `run` binds `values` before `rest`, whether or not `rest` reads them.
  -/
  inductive Step : List Ty → Type where
    | exit {outs : List Ty} (results : HList Rep outs) : Step outs
    | private recur {state outs : List Ty} (name : Nat) (next : HList Rep state) : Step outs
    | branch {outs : List Ty}
        (flag : Rep (.tensor .i32 #[]))
        (ifNonzero ifZero : Step outs)
      : Step outs
    | private run {tys outs : List Ty} (values : HList Rep tys) (rest : Step outs) : Step outs
end

abbrev Tensor (d : DType) (shape : Shape) := Rep (.tensor d shape)
abbrev Scalar (d : DType) := Rep (.tensor d #[])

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

private def Step.info {outs : List Ty} : Step outs → Info
  | .exit results => (Info.tag 4).mix (infoOf results)
  | .recur name next =>
    ({ hash := mixHash 5 (hash name), jumps := 1 <<< name, top := name } : Info).mix (infoOf next)
  | .branch flag ifNonzero ifZero =>
    (((Info.tag 6).mix flag.info).mix ifNonzero.info).mix ifZero.info
  | .run values rest => ((Info.tag 7).mix (infoOf values)).mix rest.info

deriving instance Hashable for DType, Ty, ReduceOp

private def Op.tag : {k : Nat} → Op k → UInt64
  | _, .neg => 0
  | _, .add => 1
  | _, .sub => 2
  | _, .mul => 3
  | _, .div => 4

private def bits : (d : DType) → d.Host → UInt64
  | .f32, x => x.toBits.toUInt64
  | .f16, x => x.toBits.toUInt64
  | .i32, x => x.toBitVec.toNat.toUInt64
  | .u32, x => x.toUInt64

private def View.hash {raw shape : Shape} (view : View raw shape) : UInt64 :=
  Hashable.hash
    (view.axes.toArray.map fun read => (read.source.map (·.val), read.offset, read.step))

private def Prim.hash : {args : List Ty} → {res : Ty} → Prim args res → UInt64
  | _, _, .literal (d := d) value => mixHash 0 (Hashable.hash (value.toArray.map (bits d)))
  | _, _, .op operator => mixHash 1 operator.tag
  | _, _, .reduce operator axis =>
    mixHash 2 (mixHash (Hashable.hash operator) (Hashable.hash axis.val))
  | _, _, .view axes => mixHash 3 axes.hash
  | _, _, .scatterAdd axes => mixHash 4 axes.hash
  | _, _, .lt => 5
  | _, _, .select => 6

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

def Rep.view
    {d : DType}
    {raw shape : Shape}
    (axes : View raw shape)
    (t : Tensor d raw)
  : Tensor d shape :=
  Rep.apply (.view axes) (.cons t .nil)

def Rep.scatterAdd
    {d : DType}
    {raw shape : Shape}
    (axes : View raw shape)
    (t : Tensor d shape)
  : Tensor d raw :=
  Rep.apply (.scatterAdd axes) (.cons t .nil)

/-- `t` through `View.narrow`: 0 past its end. -/
def Rep.slice
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (axis : Fin shape.size)
    (start count : Nat)
    (step : Nat := 1)
  : Tensor d (shape.set axis.val count) :=
  t.view (View.narrow shape axis start count step)

/-- `t` through `View.pick`. -/
def Rep.pick
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (axis : Fin shape.size)
    (index : Nat)
  : Tensor d (shape.eraseAxis axis) :=
  t.view (View.pick shape axis index)

def Rep.broadcast
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (leading : Shape)
  : Tensor d (leading ++ shape) :=
  t.view ((View.id shape).broadcast leading)

def Rep.insertBroadcast
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (axis : Fin (shape.size + 1))
    (dim : Nat)
  : Tensor d (shape.insertAxis axis dim) :=
  t.view ((View.id shape).insertBroadcast axis dim)

def Rep.permute
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (perm : Perm shape.size)
  : Tensor d (shape.permute perm) :=
  t.view ((View.id shape).permute perm)

def Rep.swapAxes
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (i j : Fin shape.size)
  : Tensor d (shape.swapAxes i j) :=
  t.permute (Perm.swap i j)

--
-- Elementwise arithmetic
--

private def Rep.binary
    {d : DType}
    {shape : Shape}
    (op : Op 2)
    (a b : Tensor d shape)
  : Tensor d shape :=
  Rep.apply (.op (d := d) (shape := shape) op) (.cons a (.cons b .nil))

instance {d : DType} {shape : Shape} : Neg (Tensor d shape) :=
  ⟨fun x => Rep.apply (.op (d := d) (shape := shape) .neg) (.cons x .nil)⟩

instance {d : DType} {shape : Shape} : Add (Tensor d shape) := ⟨Rep.binary .add⟩
instance {d : DType} {shape : Shape} : Sub (Tensor d shape) := ⟨Rep.binary .sub⟩
instance {d : DType} {shape : Shape} : Mul (Tensor d shape) := ⟨Rep.binary .mul⟩
instance {d : DType} {shape : Shape} : Div (Tensor d shape) := ⟨Rep.binary .div⟩

/-- `1` where `a` is less than `b`, and `0` elsewhere. -/
def Rep.lt {d : DType} {shape : Shape} (a b : Tensor d shape) : Tensor .i32 shape :=
  Rep.apply .lt (.cons a (.cons b .nil))

/-- `ifNonzero` where `mask` is nonzero, and `ifZero` elsewhere. -/
def Rep.select
    {d : DType}
    {shape : Shape}
    (mask : Tensor .i32 shape)
    (ifNonzero ifZero : Tensor d shape)
  : Tensor d shape :=
  Rep.apply .select (.cons mask (.cons ifNonzero (.cons ifZero .nil)))

--
-- Reductions and fills
--

def Rep.reduce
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

def Rep.relu {d : DType} {shape : Shape} (x : Tensor d shape) : Tensor d shape :=
  Rep.select (Rep.lt 0 x) x 0

def Rep.sum {d : DType} {shape : Shape} (t : Tensor d shape) : Tensor d #[] :=
  if h : 0 < shape.size then
    (t.reduce .add ⟨0, h⟩).sum
  else
    Array.eq_empty_of_size_eq_zero (Nat.eq_zero_of_not_pos h) ▸ t
termination_by shape.size
decreasing_by simp [Shape.eraseAxis]; omega

--
-- Blocks
--

private def parameters (binder : Nat) (tys : List Ty) : Reps tys :=
  (HList.members tys).map (G := Rep) fun index => .param binder index.position

/--
A name for the block whose body `trace` traces under a name, found by tracing it under the name 0:
one above the name of every block the body holds, and of every block around it that it reads or
recurs to. A block it holds that reads or recurs to this one is named above it in turn, and one that
does neither is the same block under either name. So no two blocks around a value have one name, and
a graph over the parameters of one is never taken for the same graph over those of another.
-/
private def nameOf (trace : Nat → Info) : Nat :=
  (trace 0).top + 1

/--
`iterate` for a body that is given what recurs to the block, which a block inside this one may do
too. The body is traced twice, first to name the block.
-/
private def iterateWith
    {state outs : List Ty}
    (init : Reps state)
    (body : ({tys : List Ty} → Reps state → Step tys) → Reps state → Step outs)
  : Reps outs :=
  let trace (name : Nat) := body (.recur name) (parameters name state)
  let name := nameOf (trace · |>.info)
  let step := trace name
  let inside := step.info
  let around := (1 <<< name) - 1
  let info := ((Info.tag (hash name)).mix (infoOf init)).mix
    { inside with
      free := inside.free &&& around
      jumps := inside.jumps &&& around
      top := max name inside.top }
  (HList.members outs).map (G := Rep) (.result (.mk info name init step) ·)

/--
`Term.loop`, traced: the results of `body` on `init`. Only a `Body` recurs.

A value is computed inside the block only if it depends on the state the body is given. Whatever
else the body reads is computed before the block, whether or not the body gets to read it, and
that includes a loop: one that must not run unless the body reaches it has to read the state.
Only a loop that recurs to a block around it is never moved, since where it runs is what it does.
-/
def iterate
    {state outs : List Ty}
    (init : Reps state)
    (body : Reps state → Step outs)
  : Reps outs :=
  iterateWith init fun _ => body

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

/-- The entry of `xs` that `keys` gives `key`, which is `x` unless two things have one key. -/
private def findKey
    {α κ : Type}
    [DecidableEq α]
    [Repr α]
    [BEq κ]
    (missing : String)
    (x : α)
    (key : κ)
  : {xs : List α} → HList (fun _ => κ) xs → Except String (Member x xs)
  | [], .nil => .error missing
  | head :: _, .cons bound rest =>
    if bound == key then
      if h : head = x then .ok (h ▸ .head)
      else .error s!"trace: {repr head} and {repr x} are taken for one"
    else do
      pure (.tail (← findKey missing x key rest))

/--
The bindings made so far of a term over `outer`: `wrap` puts them around a term over the `values`
they bind, each the graph with its hash in `hashes`, and `labels` names the block of each label.
`passed` holds the graphs found to stay in a block that is not entered here, which are not worth
going into again.
-/
private structure Scope (outer : Context) where
  values : List Ty
  hashes : Hashes values
  labels : HList (fun _ => Nat) outer.labels
  passed : Std.HashSet UInt64 := {}
  wrap : {tys : List Ty} → Term ⟨values, outer.labels⟩ tys → Term outer tys

/-- A scope with the bindings of `scope` in reach, for a term that goes inside them. -/
private def Scope.inside {outer : Context} (scope : Scope outer)
  : Scope ⟨scope.values, outer.labels⟩ :=
  { values := scope.values, hashes := scope.hashes, labels := scope.labels, wrap := id }

private def Scope.vars
    {outer : Context}
    {tys : List Ty}
    (scope : Scope outer)
    (reps : Reps tys)
  : Except String (Vars scope.values tys) :=
  reps.mapM (G := fun ty => Member ty scope.values) fun {ty} rep =>
    findKey "trace: a value is used outside the loop or the function it is traced in"
      ty rep.info.hash scope.hashes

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
stays in the blocks `inner`.
-/
private def enters {outer : Context} (inner : Nat) (info : Info) : Bind outer Bool := do
  let scope ← get
  if Hashes.binds info.hash scope.hashes then
    pure false
  else if info.staysIn inner then
    set { scope with passed := scope.passed.insert info.hash }
    pure !scope.passed.contains info.hash
  else
    pure true

mutual
  /--
  Bind every value `rep` depends on that does not stay in the blocks `inner`, which are not
  entered yet: `rep` itself, if it does not. So what a block reads from outside it is bound
  before it, and inside it only what `Info.staysIn` says.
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
        unless info.staysIn inner do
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
    : {outs : List Ty} → Step outs → Bind outer Unit
    | _, .exit results => bindAll inner results
    | _, .recur _ next => bindAll inner next
    | _, .branch flag ifNonzero ifZero => do
      bindRep inner flag
      bindStep inner ifNonzero
      bindStep inner ifZero
    | _, .run values rest => do
      bindAll inner values
      bindStep inner rest

  private def bindBlock
      {outer : Context}
      (inner : Nat)
    : {outs : List Ty} → Block outs → Bind outer Unit
    | outs, block@(.mk (state := state) info name init body) => do
      if ← enters inner info then
        bindAll inner init
        bindStep (inner ||| 1 <<< name) body
        unless info.staysIn inner do
          let scope ← get
          let init ← scope.vars init
          let entered : Scope ⟨state ++ scope.values, state :: outer.labels⟩ :=
            { values := state ++ scope.values
              hashes := (hashesOf (parameters name state)).append scope.hashes
              labels := .cons name scope.labels
              wrap := id }
          let body ← endStep body entered
          let results := (HList.members outs).map (G := Rep) (.result block ·)
          set { scope with
            values := outs ++ scope.values
            hashes := (hashesOf results).append scope.hashes
            wrap := fun rest => scope.wrap (.loop init body rest) }

  /-- The term that `step` ends, around the bindings of `scope` and those `step` adds to them. -/
  private def endStep
      {c : Context}
    : {outs : List Ty} → Step outs → Scope c → Except String (Term c outs)
    | _, .exit results, scope => do
      let (_, scope) ← (bindAll 0 results).run scope
      pure (scope.wrap (.exit (← scope.vars results)))
    | _, .recur (state := state) name next, scope => do
      let (_, scope) ← (bindAll 0 next).run scope
      let label ← findKey "trace: a loop is recurred to outside its body" state name scope.labels
      pure (scope.wrap (.recur label (← scope.vars next)))
    | _, .branch flag ifNonzero ifZero, scope => do
      let (_, scope) ← (bindRep 0 flag).run scope
      let .cons flag .nil ← scope.vars (.cons flag .nil)
      let ifNonzero ← endStep (c := ⟨scope.values, c.labels⟩) ifNonzero scope.inside
      let ifZero ← endStep (c := ⟨scope.values, c.labels⟩) ifZero scope.inside
      pure (scope.wrap (.branch flag ifNonzero ifZero))
    | _, .run values rest, scope => do
      let (_, scope) ← (bindAll 0 values).run scope
      endStep rest scope
end

/--
The `Term` of `f`, traced over a parameter for each input, with a binding for each value its
results depend on.
-/
def stageTerm
    {inputs outputs : List Ty}
    (f : Reps inputs → Reps outputs)
  : Except String (Term ⟨inputs, []⟩ outputs) := do
  let parameters := parameters (nameOf (infoOf <| f <| parameters · inputs)) inputs
  let outputs := f parameters
  let root : Scope ⟨inputs, []⟩ :=
    { values := inputs, hashes := hashesOf parameters, labels := .nil, wrap := id }
  let (_, scope) ← (bindAll 0 outputs).run root
  pure (scope.wrap (.exit (← scope.vars outputs)))

--
-- PyTree
--

/--
A record whose leaves are `F d shape` for its last parameter `F`, after Haskell's higher-kinded
data. One declaration then names the values `P Data`, the traced tensors `P Tensor`, and
anything else stored per leaf, all with the same dtypes and shapes. `Pos d shape` names the leaves
of dtype `d` and shape `shape`, so `P F` holds exactly one `F d shape` at each position.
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

/--
A loop's body up to some point: how the body ends, given how it ends after a value. In `do`
notation a body then reads in the order it runs, and an action that drops what comes after it
ends the body where it stands. `ρ` is the same for a loop's body and the body of each `Body.loop`
in it, and for no other, so what recurs to a loop is of use only inside it.
-/
structure Body (ρ : Type) (O : (DType → Shape → Type) → Type) [PyTree O] (α : Type) where
  private mk ::
  private ends : (α → Step (PyTree.tys O)) → Step (PyTree.tys O)

instance {ρ : Type} {O : (DType → Shape → Type) → Type} [PyTree O] : Monad (Body ρ O) where
  pure value := ⟨fun rest => rest value⟩
  bind body next := ⟨fun rest => body.ends fun value => (next value).ends rest⟩

/--
Whether the one element of `flag` is nonzero. The rest of the body is traced for each answer, so
`if ← nonzero flag then … else …` is a branch on `flag`.
-/
def nonzero
    {ρ : Type}
    {O : (DType → Shape → Type) → Type}
    [PyTree O]
    (flag : Scalar .i32)
  : Body ρ O Bool :=
  ⟨fun rest => .branch flag (rest true) (rest false)⟩

/--
Go back to the start of a loop with a next state, from its body or that of a `Body.loop` inside
it. It drops the rest of the body it is in, so nothing follows it.
-/
abbrev Recur (ρ : Type) (S : (DType → Shape → Type) → Type) [PyTree S] : Type 1 :=
  {O : (DType → Shape → Type) → Type} → [PyTree O] → {α : Type} → S Tensor → Body ρ O α

private def iterateBody
    {ρ : Type}
    {S O : (DType → Shape → Type) → Type}
    [PyTree S]
    [PyTree O]
    (init : S Tensor)
    (body : Recur ρ S → S Tensor → Body ρ O (O Tensor))
  : Reps (PyTree.tys O) :=
  iterateWith (leavesOf init) fun recur state =>
    (body (fun next => ⟨fun _ => recur (leavesOf next)⟩) (treeOf state)).ends fun results =>
      .exit (leavesOf results)

/--
Run `body` on `init`, and again on each state it recurs with, and return what the first run that
does not recur returns. The loop is a value: it is part of a term only if something reads its
results, and its body recurs to no loop but it. See `iterate` for what runs inside the loop.
-/
def loop
    {S O : (DType → Shape → Type) → Type}
    [PyTree S]
    [PyTree O]
    (init : S Tensor)
    (body : {ρ : Type} → Recur ρ S → S Tensor → Body ρ O (O Tensor))
  : O Tensor :=
  treeOf (iterateBody (ρ := Unit) init body)

/--
`loop` as a statement of another loop's body: it is part of the term whether or not anything
reads its results, and its body may recur to the loops around it.
-/
def Body.loop
    {ρ : Type}
    {S O R : (DType → Shape → Type) → Type}
    [PyTree S]
    [PyTree O]
    [PyTree R]
    (init : S Tensor)
    (body : Recur ρ S → S Tensor → Body ρ O (O Tensor))
  : Body ρ R (O Tensor) :=
  ⟨fun rest =>
    let results := iterateBody init body
    .run results (rest (treeOf results))⟩

/-- Replace the state by `body` of it while `cond` of it is nonzero. -/
def while_
    {S : (DType → Shape → Type) → Type}
    [PyTree S]
    (init : S Tensor)
    (cond : S Tensor → Scalar .i32)
    (body : S Tensor → S Tensor)
  : S Tensor :=
  loop init fun recur state => do
    if ← nonzero (cond state) then
      recur (body state)
    return state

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
  loop args fun _ args => do
    return if ← nonzero flag then ifNonzero args else ifZero args

end Glean

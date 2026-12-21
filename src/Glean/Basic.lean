import Lean
import Glean.Core

namespace Glean

--
-- Handles
--

/--
A staged value of type `ty`. `stageTerm` quantifies over the scope `σ`, so a handle can neither be
forged nor used outside the staging that made it.
-/
structure Rep (σ : Type) (ty : Ty) where
  private mk ::
  private id : Nat

abbrev Tensor (σ : Type) (d : DType) (shape : Shape) := Rep σ (.tensor d shape)
abbrev Scalar (σ : Type) (d : DType) := Rep σ (.tensor d #[])

/-- One staged handle for each entry of `tys`. -/
abbrev Reps (σ : Type) : List Ty → Type :=
  HList (Rep σ)

--
-- Stage
--

/-- The id of one staged value for each entry of `tys`. -/
private abbrev Ids : List Ty → Type :=
  HList fun _ => Nat

private def Ids.range (first : Nat) : (tys : List Ty) → Ids tys
  | [] => .nil
  | _ :: rest => .cons first (Ids.range (first + 1) rest)

private def Ids.ofReps {σ : Type} {tys : List Ty} (reps : Reps σ tys) : Ids tys :=
  reps.map (G := fun _ => Nat) (·.id)

private def Ids.toReps {σ : Type} {tys : List Ty} (ids : Ids tys) : Reps σ tys :=
  ids.map (G := Rep σ) fun id => ⟨id⟩

/--
A statement binds the values whose ids it names. `prim` binds its result; `branch` binds `outs`
to the results of the arm that ran, and `loop` to those of the iteration that did not recur
to `label`, after starting `body` from `vars`. The results of an arm or a body go unused when one
of its statements recurs.
-/
private inductive Stmt where
  | prim {args : List Ty} {res : Ty} (out : Nat) (p : Prim args res) (operands : Ids args)
  | branch {outs : List Ty}
      (cond : Nat)
      (ifNonzero : List Stmt)
      (nonzeroResults : Ids outs)
      (ifZero : List Stmt)
      (zeroResults : Ids outs)
      (outs : Ids outs)
  | loop {state outs : List Ty}
      (label : Nat)
      (vars : Ids state)
      (init : Ids state)
      (body : List Stmt)
      (exits : Ids outs)
      (outs : Ids outs)
  | recur {state : List Ty} (label : Nat) (args : Ids state)

/-- The statements of the block being staged, and the next id no value has. -/
private structure Tape where
  next : Nat
  stmts : Array Stmt

/-- Staging monad. Only `stageTerm` runs it, so its handles stay inside one staging. -/
structure Stage (σ : Type) (α : Type) where
  private mk ::
  private run : StateT Tape (Except String) α

instance {σ : Type} : Monad (Stage σ) where
  pure value := ⟨pure value⟩
  bind stage next := ⟨stage.run >>= fun value => (next value).run⟩

instance {σ : Type} : MonadExceptOf String (Stage σ) where
  throw message := ⟨throw message⟩
  tryCatch stage handle := ⟨tryCatch stage.run fun message => (handle message).run⟩

private def freshIds (tys : List Ty) : StateT Tape (Except String) (Ids tys) :=
  modifyGet fun tape => (Ids.range tape.next tys, { tape with next := tape.next + tys.length })

private def push (stmt : Stmt) : StateT Tape (Except String) Unit :=
  modify fun tape => { tape with stmts := tape.stmts.push stmt }

def Stage.prim
    {σ : Type}
    {args : List Ty}
    {res : Ty}
    (p : Prim args res)
    (operands : Reps σ args)
  : Stage σ (Rep σ res) :=
  ⟨do
    let .cons out .nil ← freshIds [res]
    push (.prim out p (Ids.ofReps operands))
    pure ⟨out⟩⟩

--
-- Literals
--

def literal
    {σ : Type}
    {d : DType}
    {shape : Shape}
    (value : Value d.Host shape)
  : Stage σ (Tensor σ d shape) :=
  Stage.prim (.literal value) .nil

def Scalar.lit {σ : Type} {d : DType} (value : d.Host) : Stage σ (Scalar σ d) :=
  literal ⟨#[value], rfl⟩

--
-- Views
--

def Rep.view
    {σ : Type}
    {d : DType}
    {raw shape : Shape}
    (axes : AxisMap raw shape)
    (t : Tensor σ d raw)
  : Stage σ (Tensor σ d shape) :=
  Stage.prim (.view axes) (.cons t .nil)

/-- `Prim.scatter`, staged: the sum at each element of what a view through `axes` reads there. -/
def Rep.scatter
    {σ : Type}
    {d : DType}
    {raw shape : Shape}
    (axes : AxisMap raw shape)
    (t : Tensor σ d shape)
  : Stage σ (Tensor σ d raw) :=
  Stage.prim (.scatter axes) (.cons t .nil)

/-- `count` elements of `axis`, from `start` and `step` apart: 0 past the end of `t`. -/
def Rep.slice
    {σ : Type}
    {d : DType}
    {shape : Shape}
    (t : Tensor σ d shape)
    (axis : Fin shape.size)
    (start count : Nat)
    (step : Nat := 1)
  : Stage σ (Tensor σ d (shape.set axis.val count)) :=
  t.view (AxisMap.narrow shape axis start count step)

/-- The elements at `index` of `axis`, without that axis. -/
def Rep.pick
    {σ : Type}
    {d : DType}
    {shape : Shape}
    (t : Tensor σ d shape)
    (axis : Fin shape.size)
    (index : Nat)
  : Stage σ (Tensor σ d (shape.eraseAxis axis)) :=
  t.view (AxisMap.pick shape axis index)

def Rep.broadcast
    {σ : Type}
    {d : DType}
    {shape : Shape}
    (t : Tensor σ d shape)
    (leading : Shape)
  : Stage σ (Tensor σ d (leading ++ shape)) :=
  t.view ((AxisMap.id shape).broadcast leading)

def Rep.insertBroadcast
    {σ : Type}
    {d : DType}
    {shape : Shape}
    (t : Tensor σ d shape)
    (axis : Fin (shape.size + 1))
    (dim : Nat)
  : Stage σ (Tensor σ d (shape.insertAxis axis dim)) :=
  t.view ((AxisMap.id shape).insertBroadcast axis dim)

def Rep.permute
    {σ : Type}
    {d : DType}
    {shape : Shape}
    (t : Tensor σ d shape)
    (perm : Perm shape.size)
  : Stage σ (Tensor σ d (shape.permute perm)) :=
  t.view ((AxisMap.id shape).permute perm)

def Rep.swapAxes
    {σ : Type}
    {d : DType}
    {shape : Shape}
    (t : Tensor σ d shape)
    (i j : Fin shape.size)
  : Stage σ (Tensor σ d (shape.swapAxes i j)) :=
  t.permute (Perm.swap i j)

--
-- Elementwise arithmetic
--

def Rep.unary
    {σ : Type}
    {d : DType}
    {shape : Shape}
    (op : Op 1)
    (x : Tensor σ d shape)
  : Stage σ (Tensor σ d shape) :=
  Stage.prim (.op (d := d) (shape := shape) op) (.cons x .nil)

def Rep.binary
    {σ : Type}
    {d : DType}
    {shape : Shape}
    (op : Op 2)
    (a b : Tensor σ d shape)
  : Stage σ (Tensor σ d shape) :=
  Stage.prim (.op (d := d) (shape := shape) op) (.cons a (.cons b .nil))

def Rep.neg
    {σ : Type}
    {d : DType}
    {shape : Shape}
    (x : Tensor σ d shape)
  : Stage σ (Tensor σ d shape) :=
  x.unary .neg

/-- `1` where `a` is less than `b`, and `0` elsewhere. -/
def Rep.lt
    {σ : Type}
    {d : DType}
    {shape : Shape}
    (a b : Tensor σ d shape)
  : Stage σ (Tensor σ .i32 shape) :=
  Stage.prim .lt (.cons a (.cons b .nil))

/-- `ifNonzero` where `mask` is nonzero, and `ifZero` elsewhere. -/
def Rep.select
    {σ : Type}
    {d : DType}
    {shape : Shape}
    (mask : Tensor σ .i32 shape)
    (ifNonzero ifZero : Tensor σ d shape)
  : Stage σ (Tensor σ d shape) :=
  Stage.prim .select (.cons mask (.cons ifNonzero (.cons ifZero .nil)))

instance
    {σ : Type}
    {d : DType}
    {shape : Shape}
  : HAdd (Tensor σ d shape) (Tensor σ d shape) (Stage σ (Tensor σ d shape)) :=
  ⟨Rep.binary .add⟩

instance
    {σ : Type}
    {d : DType}
    {shape : Shape}
  : HSub (Tensor σ d shape) (Tensor σ d shape) (Stage σ (Tensor σ d shape)) :=
  ⟨Rep.binary .sub⟩

instance
    {σ : Type}
    {d : DType}
    {shape : Shape}
  : HMul (Tensor σ d shape) (Tensor σ d shape) (Stage σ (Tensor σ d shape)) :=
  ⟨Rep.binary .mul⟩

instance
    {σ : Type}
    {d : DType}
    {shape : Shape}
  : HDiv (Tensor σ d shape) (Tensor σ d shape) (Stage σ (Tensor σ d shape)) :=
  ⟨Rep.binary .div⟩

--
-- Reductions and fills
--

def Rep.reduce
    {σ : Type}
    {d : DType}
    {shape : Shape}
    (t : Tensor σ d shape)
    (op : ReduceOp)
    (axis : Fin shape.size)
  : Stage σ (Tensor σ d (shape.eraseAxis axis)) :=
  Stage.prim (.reduce (d := d) (shape := shape) op axis) (.cons t .nil)

/-- `value` at every coordinate of `shape`: one scalar, broadcast without a copy. -/
def fill
    {σ : Type}
    {d : DType}
    (shape : Shape)
    (value : d.Host)
  : Stage σ (Tensor σ d shape) := do
  let scalar : Tensor σ d #[] ← Scalar.lit value
  let bcast ← scalar.broadcast shape
  pure ((Array.append_empty : shape ++ #[] = shape) ▸ bcast)

/-- A scalar times a tensor. -/
instance
    {σ : Type}
    {d : DType}
    {shape : Shape}
  : HMul d.Host (Tensor σ d shape) (Stage σ (Tensor σ d shape)) :=
  ⟨fun scalar t => do (← fill shape scalar) * t⟩

def Rep.relu
    {σ : Type}
    {d : DType}
    {shape : Shape}
    (x : Tensor σ d shape)
  : Stage σ (Tensor σ d shape) := do
  let zero ← fill shape Datatype.zero
  Rep.select (← zero.lt x) x zero

def Rep.sum
    {σ : Type}
    {d : DType}
    {shape : Shape}
    (t : Tensor σ d shape)
  : Stage σ (Tensor σ d #[]) :=
  if h : 0 < shape.size then do
    let reduced ← t.reduce .add ⟨0, h⟩
    reduced.sum
  else
    pure (Array.eq_empty_of_size_eq_zero (Nat.eq_zero_of_not_pos h) ▸ t)
termination_by shape.size
decreasing_by simp [Shape.eraseAxis]; omega

--
-- Control flow
--

/-- Stage `stage` as a block of its own: its statements are returned, not appended. -/
private def Stage.block
    {σ α : Type}
    (stage : Stage σ α)
  : StateT Tape (Except String) (α × List Stmt) := do
  let outer ← modifyGet fun tape => (tape.stmts, { tape with stmts := #[] })
  let value ← stage.run
  let inner ← modifyGet fun tape => (tape.stmts, { tape with stmts := outer })
  pure (value, inner.toList)

/-- `Term.branch`, staged: the results of `ifNonzero` if `flag` is nonzero, and else of `ifZero`. -/
def Stage.branch
    {σ : Type}
    {outs : List Ty}
    (flag : Scalar σ .i32)
    (ifNonzero ifZero : Stage σ (Reps σ outs))
  : Stage σ (Reps σ outs) :=
  ⟨do
    let (nonzero, nonzeroStmts) ← ifNonzero.block
    let (zero, zeroStmts) ← ifZero.block
    let outs ← freshIds outs
    let (nonzero, zero) := (Ids.ofReps nonzero, Ids.ofReps zero)
    push (.branch flag.id nonzeroStmts nonzero zeroStmts zero outs)
    pure outs.toReps⟩

/-- The start of a loop being staged, which `recur` goes back to with a state of type `state`. -/
private structure Label (σ : Type) (state : List Ty) where
  id : Nat

/--
`Term.loop`, staged: run `body` on `init`, and on each state it recurs to its label with, and
return what the first run that does not recur returns.
-/
private def Stage.loop
    {σ : Type}
    {state outs : List Ty}
    (init : Reps σ state)
    (body : Label σ state → Reps σ state → Stage σ (Reps σ outs))
  : Stage σ (Reps σ outs) :=
  ⟨do
    let label ← modifyGet fun tape => (tape.next, { tape with next := tape.next + 1 })
    let vars ← freshIds state
    let (exits, stmts) ← (body ⟨label⟩ vars.toReps).block
    let outs ← freshIds outs
    push (.loop label vars (Ids.ofReps init) stmts (Ids.ofReps exits) outs)
    pure outs.toReps⟩

/--
`Term.recur`, staged: go back to the start of the loop `label` with the state `args`. The block
ends here, so what it returns is never read, and neither is anything staged after it.
-/
private def Stage.recur
    {σ : Type}
    {state tys : List Ty}
    (label : Label σ state)
    (args : Reps σ state)
  : Stage σ (Reps σ tys) :=
  ⟨do
    push (.recur label.id (Ids.ofReps args))
    pure (← freshIds tys).toReps⟩

--
-- Totality
--

/--
A term with no `recur`: it runs each of its bindings at most once, and the body of each loop once.
Staging decides it for a term, after pruning, so a loop that no result depends on is no obstacle.
-/
inductive Term.Total : {c : Context} → {tys : List Ty} → Term c tys → Prop where
  | exit {c : Context} {tys : List Ty} {vars : Vars c.values tys} : Total (.exit vars)
  | let_ {c : Context} {args : List Ty} {res : Ty} {tys : List Ty}
      {p : Prim args res}
      {operands : Vars c.values args}
      {body : Term (c.bind [res]) tys}
      (body_total : body.Total)
    : Total (.let_ p operands body)
  | branch {c : Context} {tys : List Ty}
      {cond : Member (.tensor .i32 #[]) c.values}
      {ifNonzero ifZero : Term c tys}
      (ifNonzero_total : ifNonzero.Total)
      (ifZero_total : ifZero.Total)
    : Total (.branch cond ifNonzero ifZero)
  | loop {c : Context} {state outs tys : List Ty}
      {init : Vars c.values state}
      {body : Term (c.enter state) outs}
      {rest : Term (c.bind outs) tys}
      (body_total : body.Total)
      (rest_total : rest.Total)
    : Total (.loop init body rest)

instance Term.decideTotal
    {c : Context}
    {tys : List Ty}
  : (term : Term c tys) → Decidable term.Total
  | .exit _ => isTrue .exit
  | .let_ _ _ body =>
    match decideTotal body with
    | isTrue total => isTrue (.let_ total)
    | isFalse loops => isFalse fun | .let_ total => loops total
  | .branch _ ifNonzero ifZero =>
    match decideTotal ifNonzero, decideTotal ifZero with
    | isTrue a, isTrue b => isTrue (.branch a b)
    | isFalse recurs, _ => isFalse fun | .branch total _ => recurs total
    | _, isFalse recurs => isFalse fun | .branch _ total => recurs total
  | .loop _ body rest =>
    match decideTotal body, decideTotal rest with
    | isTrue a, isTrue b => isTrue (.loop a b)
    | isFalse recurs, _ => isFalse fun | .loop total _ => recurs total
    | _, isFalse recurs => isFalse fun | .loop _ total => recurs total
  | .recur .. => isFalse nofun

--
-- Inlining a term
--

private def Term.inlineAt
    {σ : Type}
    {c : Context}
    {tys : List Ty}
  : Term c tys → HList (Label σ) c.labels → Reps σ c.values → Stage σ (Reps σ tys)
  | .exit vars, _, inputs => pure (vars.map (inputs.get ·))
  | .let_ p operands body, labels, inputs => do
    let out ← Stage.prim p (operands.map (inputs.get ·))
    body.inlineAt labels (.cons out inputs)
  | .branch cond ifNonzero ifZero, labels, inputs =>
    Stage.branch (inputs.get cond)
      (ifNonzero.inlineAt labels inputs) (ifZero.inlineAt labels inputs)
  | .loop init body rest, labels, inputs => do
    let outs ← Stage.loop (init.map (inputs.get ·)) fun label state =>
      body.inlineAt (.cons label labels) (state.append inputs)
    rest.inlineAt labels (outs.append inputs)
  | .recur label args, labels, inputs =>
    Stage.recur (labels.get label) (args.map (inputs.get ·))

/-- A label for each of `labels` that no loop being staged has, so a `recur` to one fails. -/
private def freshLabels {σ : Type} : (labels : List (List Ty)) → Stage σ (HList (Label σ) labels)
  | [] => pure .nil
  | _ :: rest => do
    let id ← Stage.mk (modifyGet fun tape => (tape.next, { tape with next := tape.next + 1 }))
    pure (.cons ⟨id⟩ (← freshLabels rest))

/--
Stage `term`'s statements over `inputs`, one primitive at a time. A term that recurs to a label of
`c` fails to elaborate.
-/
def Term.inline
    {σ : Type}
    {c : Context}
    {tys : List Ty}
    (term : Term c tys)
    (inputs : Reps σ c.values)
  : Stage σ (Reps σ tys) := do
  term.inlineAt (← freshLabels c.labels) inputs

--
-- Pruning statements the results do not depend on
--

private def demand {tys : List Ty} (demanded : Array Bool) (ids : Ids tys) : Array Bool :=
  (ids.toList fun id => id).foldl (fun demanded id => demanded.setIfInBounds id true) demanded

private def isDemanded {tys : List Ty} (demanded : Array Bool) (ids : Ids tys) : Bool :=
  (ids.toList fun id => id).any (demanded.getD · false)

/-- Whether running `stmts` can recur to a loop other than one of `inside`. -/
private def recursOut (inside : List Nat) : List Stmt → Bool
  | [] => false
  | .prim .. :: rest => recursOut inside rest
  | .branch _ ifNonzero _ ifZero _ _ :: rest =>
    recursOut inside ifNonzero || recursOut inside ifZero || recursOut inside rest
  | .loop label _ _ body _ _ :: rest => recursOut (label :: inside) body || recursOut inside rest
  | .recur label _ :: _ => !inside.contains label

/--
`stmts` without the statements no demanded value depends on, and the values those that stay
demand. One sweep up from the last statement decides. A branch or a loop stays if a later
statement reads it or it can recur out, and then keeps all its results; a loop keeps its whole
state.
-/
private def prune (demanded : Array Bool) : List Stmt → Array Bool × List Stmt
  | [] => (demanded, [])
  | .prim out p operands :: rest =>
    let (demanded, rest) := prune demanded rest
    if demanded.getD out false then (demand demanded operands, .prim out p operands :: rest)
    else (demanded, rest)
  | .branch cond ifNonzero nonzeroResults ifZero zeroResults outs :: rest =>
    let (demanded, rest) := prune demanded rest
    if isDemanded demanded outs || recursOut [] ifNonzero || recursOut [] ifZero then
      let (demanded, ifNonzero) := prune (demand demanded nonzeroResults) ifNonzero
      let (demanded, ifZero) := prune (demand demanded zeroResults) ifZero
      let stmt := Stmt.branch cond ifNonzero nonzeroResults ifZero zeroResults outs
      (demanded.setIfInBounds cond true, stmt :: rest)
    else
      (demanded, rest)
  | .loop label vars init body exits outs :: rest =>
    let (demanded, rest) := prune demanded rest
    if isDemanded demanded outs || recursOut [label] body then
      let (demanded, body) := prune (demand demanded exits) body
      (demand demanded init, .loop label vars init body exits outs :: rest)
    else
      (demanded, rest)
  | .recur label args :: _ => (demand demanded args, [.recur label args])

--
-- Elaboration from ids to intrinsically typed `Term`
--

-- Handles cannot be forged or escape their staging, so no lookup below fails for a staged term.

/-- Where `id` sits in `ctx`, given the id bound to each of its entries. -/
private def lookup
    {α : Type}
    [DecidableEq α]
    [Repr α]
    (x : α)
    (id : Nat)
  : {ctx : List α} → HList (fun _ => Nat) ctx → Except String (Member x ctx)
  | [], .nil => .error s!"elaborate: {id} is used outside its scope"
  | head :: _, .cons bound rest =>
    if bound == id then
      if h : head = x then .ok (h ▸ .head)
      else .error s!"elaborate: type mismatch (expected {repr x}, got {repr head})"
    else do
      pure (.tail (← lookup x id rest))

private def lookupAll
    {ctx : List Ty}
    {tys : List Ty}
    (scope : Ids ctx)
    (ids : Ids tys)
  : Except String (Vars ctx tys) :=
  ids.mapM (G := fun ty => Member ty ctx) fun {ty} id => lookup ty id scope

/-- `ids` with each of `bound` replaced by the id in its place in `arm`. -/
private def Ids.substitute {tys outs : List Ty} (ids : Ids tys) (bound arm : Ids outs) : Ids tys :=
  let pairs := (bound.toList fun id => id).zip (arm.toList fun id => id)
  ids.map (G := fun _ => Nat) fun id => (pairs.lookup id).getD id

/--
The term that `stmts` are, over the values `scope` and inside the loops `labels`. A branch that
ends them ends the term; any other is a block of its own, a loop that never recurs, labelled by
the id of its flag, which no loop has.
-/
private def elaborate
    {c : Context}
    {tys : List Ty}
    (labels : HList (fun _ => Nat) c.labels)
    (scope : Ids c.values)
    (results : Ids tys)
  : List Stmt → Except String (Term c tys)
  | [] => do pure (.exit (← lookupAll scope results))
  | .prim out p operands :: rest => do
    let operands ← lookupAll scope operands
    pure (.let_ p operands (← elaborate (c := c.bind [_]) labels (.cons out scope) results rest))
  | [.branch cond ifNonzero nonzeroResults ifZero zeroResults outs] => do
    let flag ← lookup (Ty.tensor .i32 #[]) cond scope
    let ifNonzero ← elaborate labels scope (results.substitute outs nonzeroResults) ifNonzero
    let ifZero ← elaborate labels scope (results.substitute outs zeroResults) ifZero
    pure (.branch flag ifNonzero ifZero)
  | .branch cond ifNonzero nonzeroResults ifZero zeroResults outs :: rest => do
    let flag ← lookup (Ty.tensor .i32 #[]) cond scope
    let block := .cons cond labels
    let ifNonzero ← elaborate (c := c.enter []) block scope nonzeroResults ifNonzero
    let ifZero ← elaborate (c := c.enter []) block scope zeroResults ifZero
    pure (.loop .nil (.branch flag ifNonzero ifZero)
      (← elaborate (c := c.bind _) labels (outs.append scope) results rest))
  | .loop label vars init body exits outs :: rest => do
    let init ← lookupAll scope init
    let body ← elaborate (c := c.enter _) (.cons label labels) (vars.append scope) exits body
    pure (.loop init body (← elaborate (c := c.bind _) labels (outs.append scope) results rest))
  | .recur (state := state) label args :: _ => do
    pure (.recur (← lookup state label labels) (← lookupAll scope args))

/--
Elaborate `f`, staged over a handle for each input, into an intrinsically typed `Term`, without
the statements its results do not depend on.
-/
def stageTerm
    {inputs outputs : List Ty}
    (f : {σ : Type} → Reps σ inputs → Stage σ (Reps σ outputs))
  : Except String (Term ⟨inputs, []⟩ outputs) := do
  let scope := Ids.range 0 inputs
  let staged := (f (σ := Unit) scope.toReps).run
  let (results, tape) ← staged.run { next := inputs.length, stmts := #[] }
  let results := Ids.ofReps results
  let demanded := demand (Array.replicate tape.next false) results
  elaborate .nil scope results (prune demanded tape.stmts.toList).2

--
-- PyTree
--

/--
A record whose leaves are `F d shape` for its last parameter `F`, after Haskell's higher-kinded
data. One declaration then names the values `P Data`, the symbolic tensors `P (Tensor σ)`, and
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

def PyTree.zipWithM
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    {M : Type → Type}
    [Monad M]
    {F G H : DType → Shape → Type}
    (leaf : (d : DType) → (shape : Shape) → F d shape → G d shape → M (H d shape))
    (a : P F)
    (b : P G)
  : M (P H) :=
  generateM fun d shape pos => leaf d shape (get a pos) (get b pos)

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

private def leavesOf
    {σ : Type}
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (tree : P (Tensor σ))
  : Stage σ (Reps σ (PyTree.tys P)) :=
  MonadExcept.ofExcept (PyTree.toHList tree)

private def treeOf
    {σ : Type}
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (leaves : Reps σ (PyTree.tys P))
  : Stage σ (P (Tensor σ)) :=
  MonadExcept.ofExcept (PyTree.ofHList leaves)

/-- Elaborate a staged function between pytrees into a `Term` over their leaves. -/
def stageFn
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (f : {σ : Type} → I (Tensor σ) → Stage σ (O (Tensor σ)))
  : Except String (Term ⟨PyTree.tys I, []⟩ (PyTree.tys O)) :=
  stageTerm fun inputs => do leavesOf (← f (← treeOf inputs))

--
-- Control flow over pytrees
--

/-- `ifNonzero` if the one element of `flag` is nonzero, and `ifZero` if not. -/
def branch
    {σ : Type}
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (flag : Scalar σ .i32)
    (ifNonzero ifZero : Stage σ (P (Tensor σ)))
  : Stage σ (P (Tensor σ)) := do
  treeOf (← Stage.branch flag (do leavesOf (← ifNonzero)) (do leavesOf (← ifZero)))

/--
Go back to the start of a loop with the state `next`. The arm that does so ends there, so this
has the type of whatever the arm would have returned.
-/
abbrev Again (σ : Type) (S : (DType → Shape → Type) → Type) :=
  {P : (DType → Shape → Type) → Type} → [PyTree P] → S (Tensor σ) → Stage σ (P (Tensor σ))

/--
Run `body` on `init`, and again on each state it goes back with through `again`, and return what
the first run that does not go back returns. Name `S` where `init` is a structure literal, which
does not say whose it is.
-/
def loop
    {σ : Type}
    {S O : (DType → Shape → Type) → Type}
    [PyTree S]
    [PyTree O]
    (init : S (Tensor σ))
    (body : Again σ S → S (Tensor σ) → Stage σ (O (Tensor σ)))
  : Stage σ (O (Tensor σ)) := do
  let results ← Stage.loop (← leavesOf init) fun label state => do
    let again : Again σ S := fun next => do treeOf (← Stage.recur label (← leavesOf next))
    leavesOf (← body again (← treeOf state))
  treeOf results

/-- Replace the state by `body` of it while `cond` of it is nonzero, then return `finish` of it. -/
def while_
    {σ : Type}
    {S O : (DType → Shape → Type) → Type}
    [PyTree S]
    [PyTree O]
    (init : S (Tensor σ))
    (cond : S (Tensor σ) → Stage σ (Scalar σ .i32))
    (body : S (Tensor σ) → Stage σ (S (Tensor σ)))
    (finish : S (Tensor σ) → Stage σ (O (Tensor σ)))
  : Stage σ (O (Tensor σ)) :=
  loop init fun again state => do
    branch (← cond state) (do again (← body state)) (finish state)

end Glean

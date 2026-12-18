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
A statement binds the values whose ids it names: `prim` its result, and `loop` its state, which
`cond` and `body` see during an iteration and the statements after the loop see once it stops.
-/
private inductive Stmt where
  | prim {args : List Ty} {res : Ty} (out : Nat) (p : Prim args res) (operands : Ids args)
  | loop {state : List Ty} {d : DType}
      (vars init : Ids state)
      (cond : List Stmt)
      (flag : Nat)
      (body : List Stmt)
      (next : Ids state)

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

def Stage.prim
    {σ : Type}
    {args : List Ty}
    {res : Ty}
    (p : Prim args res)
    (operands : Reps σ args)
  : Stage σ (Rep σ res) :=
  ⟨do
    let .cons out .nil ← freshIds [res]
    modify fun tape => { tape with stmts := tape.stmts.push (.prim out p (Ids.ofReps operands)) }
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

def Rep.relu
    {σ : Type}
    {d : DType}
    {shape : Shape}
    (x : Tensor σ d shape)
  : Stage σ (Tensor σ d shape) :=
  x.unary .relu

/-- One where `a` is less than `b`, and zero elsewhere. -/
def Rep.lt
    {σ : Type}
    {d : DType}
    {shape : Shape}
    (a b : Tensor σ d shape)
  : Stage σ (Tensor σ d shape) :=
  a.binary .lt b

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
-- Loops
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

/--
Starting from `init`, replace the state by `body` of it for as long as `cond` of it is nonzero, and
return the state `cond` stopped at. Neither `cond` nor `body` can leak a handle of an iteration.
-/
def Stage.loop
    {σ : Type}
    {state : List Ty}
    {d : DType}
    (init : Reps σ state)
    (cond : Reps σ state → Stage σ (Scalar σ d))
    (body : Reps σ state → Stage σ (Reps σ state))
  : Stage σ (Reps σ state) :=
  ⟨do
    let vars ← freshIds state
    let (flag, condStmts) ← (cond vars.toReps).block
    let (next, bodyStmts) ← (body vars.toReps).block
    let stmt :=
      Stmt.loop (d := d) vars (Ids.ofReps init) condStmts flag.id bodyStmts (Ids.ofReps next)
    modify fun tape => { tape with stmts := tape.stmts.push stmt }
    pure vars.toReps⟩

--
-- Inlining a term
--

/-- Stage `term`'s statements over `inputs`, one primitive at a time. -/
def Term.inline
    {σ : Type}
    {t : Totality}
    {Γ : List Ty}
    {tys : List Ty}
  : Term t Γ tys → Reps σ Γ → Stage σ (Reps σ tys)
  | .results vars, inputs => pure (vars.map (inputs.get ·))
  | .let_ p operands body, inputs => do
    let out ← Stage.prim p (operands.map (inputs.get ·))
    body.inline (.cons out inputs)
  | .loop init cond body rest, inputs => do
    let state ← Stage.loop (init.map (inputs.get ·))
      (fun state => do
        let .cons flag .nil ← cond.inline (state.append inputs)
        pure flag)
      (fun state => body.inline (state.append inputs))
    rest.inline (state.append inputs)

--
-- Pruning statements the results do not depend on
--

private def demand {tys : List Ty} (demanded : Array Bool) (ids : Ids tys) : Array Bool :=
  (ids.toList fun id => id).foldl (fun demanded id => demanded.setIfInBounds id true) demanded

private def isDemanded {tys : List Ty} (demanded : Array Bool) (ids : Ids tys) : Bool :=
  (ids.toList fun id => id).any (demanded.getD · false)

/--
`stmts` without the statements no demanded value depends on, and the values those that stay
demand. One sweep up from the last statement decides: a loop that stays keeps its whole state.
-/
private def prune (demanded : Array Bool) : List Stmt → Array Bool × List Stmt
  | [] => (demanded, [])
  | .prim out p operands :: rest =>
    let (demanded, rest) := prune demanded rest
    if demanded.getD out false then (demand demanded operands, .prim out p operands :: rest)
    else (demanded, rest)
  | .loop (d := d) vars init cond flag body next :: rest =>
    let (demanded, rest) := prune demanded rest
    if isDemanded demanded vars then
      let (demanded, body) := prune (demand demanded next) body
      let (demanded, cond) := prune (demanded.setIfInBounds flag true) cond
      (demand demanded init, .loop (d := d) vars init cond flag body next :: rest)
    else
      (demanded, rest)

--
-- Elaboration from ids to intrinsically typed `Term`
--

-- Handles cannot be forged or escape their staging, so no lookup below fails for a staged term.

/-- Where the value `id` sits in `ctx`, given the id bound to each of its variables. -/
private def lookup
    (ty : Ty)
    (id : Nat)
  : {ctx : List Ty} → Ids ctx → Except String (Member ty ctx)
  | [], .nil => .error s!"elaborate: value {id} is used outside its scope"
  | head :: _, .cons bound rest =>
    if bound == id then
      if h : head = ty then .ok (h ▸ .head)
      else .error s!"elaborate: type mismatch (expected {repr ty}, got {repr head})"
    else do
      pure (.tail (← lookup ty id rest))

private def lookupAll
    {ctx : List Ty}
    {tys : List Ty}
    (scope : Ids ctx)
    (ids : Ids tys)
  : Except String (Vars ctx tys) :=
  ids.mapM (G := fun ty => Member ty ctx) fun {ty} id => lookup ty id scope

/--
The term of totality `t` that `stmts` are. This is where a staged function proves to end or not:
its statements are a `total` term unless one of them is a loop.
-/
private def elaborate
    {t : Totality}
    {ctx : List Ty}
    {tys : List Ty}
    (scope : Ids ctx)
    (results : Ids tys)
  : List Stmt → Except String (Term t ctx tys)
  | [] => do pure (.results (← lookupAll scope results))
  | .prim out p operands :: rest => do
    let operands ← lookupAll scope operands
    let body ← elaborate (.cons out scope) results rest
    pure (.let_ p operands body)
  | .loop (d := d) vars init cond flag body next :: rest =>
    match t with
    | .total => .error "a loop in a term that has to be total: nothing bounds how long a loop runs"
    | .unbounded => do
      let init ← lookupAll scope init
      let inner := vars.append scope
      let cond ← elaborate (tys := [.tensor d #[]]) inner (.cons flag .nil) cond
      let body ← elaborate inner next body
      let rest ← elaborate inner results rest
      pure (.loop init cond body rest)

/--
Elaborate `f`, staged over a handle for each input, into an intrinsically typed `Term` of the
totality asked for. A `total` term is refused a function whose results depend on a loop.
-/
def stageTerm
    {t : Totality}
    {inputs outputs : List Ty}
    (f : {σ : Type} → Reps σ inputs → Stage σ (Reps σ outputs))
  : Except String (Term t inputs outputs) := do
  let scope := Ids.range 0 inputs
  let staged := (f (σ := Unit) scope.toReps).run
  let (results, tape) ← staged.run { next := inputs.length, stmts := #[] }
  let results := Ids.ofReps results
  let demanded := demand (Array.replicate tape.next false) results
  elaborate scope results (prune demanded tape.stmts.toList).2

--
-- PyTree
--

/--
A record whose leaves are `F shape` for its last parameter `F`, after Haskell's higher-kinded
data. One declaration then names the values `P (Value DType)`, the symbolic tensors
`P (Tensor σ d)`, and anything else stored per leaf, all with the same shapes. `Pos shape`
names the leaves of shape `shape`, so `P F` holds exactly one `F shape` at each position.
-/
class PyTree (P : (Shape → Type) → Type) where
  Pos : Shape → Type
  get {F : Shape → Type} {shape : Shape} : P F → Pos shape → F shape
  generateM
      {M : Type → Type}
      [Monad M]
      {F : Shape → Type}
      (leaf : (shape : Shape) → Pos shape → M (F shape))
    : M (P F)

def PyTree.generate
    {P : (Shape → Type) → Type}
    [PyTree P]
    {F : Shape → Type}
    (leaf : (shape : Shape) → Pos P shape → F shape)
  : P F :=
  Id.run (generateM fun shape pos => pure (leaf shape pos))

def PyTree.zipWithM
    {P : (Shape → Type) → Type}
    [PyTree P]
    {M : Type → Type}
    [Monad M]
    {F G H : Shape → Type}
    (leaf : (shape : Shape) → F shape → G shape → M (H shape))
    (a : P F)
    (b : P G)
  : M (P H) :=
  generateM fun shape pos => leaf shape (get a pos) (get b pos)

def PyTree.zipWith
    {P : (Shape → Type) → Type}
    [PyTree P]
    {F G H : Shape → Type}
    (leaf : (shape : Shape) → F shape → G shape → H shape)
    (a : P F)
    (b : P G)
  : P H :=
  generate fun shape pos => leaf shape (get a pos) (get b pos)

def PyTree.mapM
    {P : (Shape → Type) → Type}
    [PyTree P]
    {M : Type → Type}
    [Monad M]
    {F G : Shape → Type}
    (leaf : (shape : Shape) → F shape → M (G shape))
    (a : P F)
  : M (P G) :=
  generateM fun shape pos => leaf shape (get a pos)

def PyTree.map
    {P : (Shape → Type) → Type}
    [PyTree P]
    {F G : Shape → Type}
    (leaf : (shape : Shape) → F shape → G shape)
    (a : P F)
  : P G :=
  generate fun shape pos => leaf shape (get a pos)

def PyTree.toList
    {P : (Shape → Type) → Type}
    [PyTree P]
    {F : Shape → Type}
    {α : Type}
    (f : (shape : Shape) → F shape → α)
    (a : P F)
  : List α :=
  let collect : StateM (List α) (P fun _ => Unit) :=
    mapM (fun shape leaf => modify (f shape leaf :: ·)) a
  (Id.run (collect.run [])).2.reverse

def PyTree.leafShapes (P : (Shape → Type) → Type) [PyTree P] : List Shape :=
  PyTree.toList (fun shape _ => shape) (PyTree.generate (P := P) (F := fun _ => Unit) fun _ _ => ())

--
section

open Lean Elab Command Meta Deriving

-- `deriving PyTree`
--

/-- `(Shape → Type) → Type`: a parameter of this type is itself a pytree. -/
private def pyTreeKind : MetaM Expr := do
  let leaf ← mkArrow (mkConst ``Shape) (mkSort .one)
  mkArrow leaf (mkSort .one)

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
  | leaf (shape : Lean.Term)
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
    let kind ← if fieldType.getAppFn == leafFunctor then
      pure (.leaf (← PrettyPrinter.delab fieldType.appArg!))
    else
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
    | .leaf shape => `($pos $shape)
    | .subtree subtree => `({shape : Shape} → PyTree.Pos $subtree shape → $pos shape)
  if isPrivateName declName then
    `(private inductive $posIdent:ident $binders:bracketedBinder* : Shape → Type
        where $[| $ctorNames:ident : $ctorTypes]*)
  else
    `(inductive $posIdent:ident $binders:bracketedBinder* : Shape → Type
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
    | .leaf _ => `(Parser.Term.matchAltExpr| | $(field.posCtor) => $(field.proj) $a)
    | .subtree _ =>
      `(Parser.Term.matchAltExpr| | $(field.posCtor) $p => PyTree.get ($(field.proj) $a) $p)
  let generated ← fields.mapM fun field =>
    match field.kind with
    | .leaf _ => `($leaf _ $(field.posCtor))
    | .subtree _ => `(PyTree.generateM fun shape pos => $leaf shape ($(field.posCtor) pos))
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
For a structure `S params F`, declare `S.Pos params : Shape → Type` with one constructor per
field, and a `PyTree (S params)` instance. A field whose type is `F shape` is a leaf, named by a
constructor of `S.Pos params shape`; any other field is a nested pytree, whose positions its
constructor wraps. A parameter of kind `(Shape → Type) → Type` gets a `[PyTree _]` binder.
-/
private def mkPyTreeCommands (declName : Name) : TermElabM (Array Command) := do
  let indVal ← getConstInfoInduct declName
  let ctorName := indVal.ctors[0]!
  let fieldNames := getStructureFields (← getEnv) declName
  let posName := privateToUserName declName ++ `Pos
  let posIdent ← relativeIdent posName
  forallTelescopeReducing (← getConstInfoCtor ctorName).type fun xs _ => do
    let params := xs.extract 0 indVal.numParams
    if params.isEmpty then
      throwError "deriving PyTree requires a trailing `(Shape → Type)` parameter"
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

/-- The type of each leaf of the pytree `P`, in traversal order. -/
def PyTree.tys (d : DType) (P : (Shape → Type) → Type) [PyTree P] : List Ty :=
  (PyTree.leafShapes P).map (.tensor d)

private def leavesOfList
    {d : DType}
    {G : Ty → Type}
  : (shapes : List Shape) →
    List ((shape : Shape) × G (.tensor d shape)) →
    Except String (HList G (shapes.map (.tensor d)))
  | [], [] => .ok .nil
  | shape :: shapes, ⟨found, leaf⟩ :: rest =>
    if h : found = shape then do
      pure (.cons (h ▸ leaf) (← leavesOfList shapes rest))
    else
      .error s!"pytree: leaf shape mismatch ({found} != {shape})"
  | _, _ => .error "pytree: leaf count mismatch"

private def listOfLeaves
    {d : DType}
    {G : Ty → Type}
  : {shapes : List Shape} →
    HList G (shapes.map (.tensor d)) →
    List ((shape : Shape) × G (.tensor d shape))
  | [], .nil => []
  | shape :: _, .cons head tail => ⟨shape, head⟩ :: listOfLeaves tail

private def nextLeaf
    {F : Shape → Type}
    (shape : Shape)
  : StateT (List ((shape : Shape) × F shape)) (Except String) (F shape) := do
  match ← get with
  | ⟨found, leaf⟩ :: rest =>
    if h : found = shape then
      set rest
      pure (h ▸ leaf)
    else
      throw s!"pytree: leaf shape mismatch ({found} != {shape})"
  | [] => throw "pytree: leaf count mismatch"

/-- The leaves of `tree`, in traversal order, typed by `PyTree.tys`. -/
def PyTree.toHList
    {d : DType}
    {P : (Shape → Type) → Type}
    [PyTree P]
    {G : Ty → Type}
    (tree : P fun shape => G (.tensor d shape))
  : Except String (HList G (PyTree.tys d P)) :=
  leavesOfList (leafShapes P) (toList (fun shape leaf => ⟨shape, leaf⟩) tree)

/-- The pytree whose leaves, in traversal order, are `leaves`. -/
def PyTree.ofHList
    {d : DType}
    {P : (Shape → Type) → Type}
    [PyTree P]
    {G : Ty → Type}
    (leaves : HList G (PyTree.tys d P))
  : Except String (P fun shape => G (.tensor d shape)) :=
  let build : StateT (List ((shape : Shape) × G (.tensor d shape))) (Except String) _ :=
    generateM fun shape _ => nextLeaf shape
  build.run' (listOfLeaves leaves)

/-- Elaborate a staged function between pytrees into a `Term` over their leaves. -/
def stageFn
    {t : Totality}
    {d : DType}
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (f : {σ : Type} → I (Tensor σ d) → Stage σ (O (Tensor σ d)))
  : Except String (Term t (PyTree.tys d I) (PyTree.tys d O)) :=
  stageTerm fun inputs => do
    let outputs ← f (← MonadExcept.ofExcept (PyTree.ofHList inputs))
    MonadExcept.ofExcept (PyTree.toHList outputs)

/-- `Stage.loop` over a pytree of state: iterate `body` from `init` while `cond` is nonzero. -/
def loop
    {σ : Type}
    {d : DType}
    {S : (Shape → Type) → Type}
    [PyTree S]
    (init : S (Tensor σ d))
    (cond : S (Tensor σ d) → Stage σ (Scalar σ d))
    (body : S (Tensor σ d) → Stage σ (S (Tensor σ d)))
  : Stage σ (S (Tensor σ d)) := do
  let ofLeaves (leaves : Reps σ (PyTree.tys d S)) : Stage σ (S (Tensor σ d)) :=
    MonadExcept.ofExcept (PyTree.ofHList leaves)
  let final ← Stage.loop (← MonadExcept.ofExcept (PyTree.toHList init))
    (fun leaves => do cond (← ofLeaves leaves))
    (fun leaves => do MonadExcept.ofExcept (PyTree.toHList (← body (← ofLeaves leaves))))
  ofLeaves final

end Glean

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
  private level : Nat

abbrev Tensor (σ : Type) (d : DType) (shape : Shape) := Rep σ (.tensor d shape)
abbrev Scalar (σ : Type) (d : DType) := Rep σ (.tensor d #[])

/-- One staged handle for each entry of `tys`. -/
abbrev Reps (σ : Type) : List Ty → Type :=
  HList (Rep σ)

--
-- Stage
--

private abbrev Levels : List Ty → Type :=
  HList fun _ => Nat

/-- A saturated primitive applied to the values at `operands`. -/
private structure Stmt where
  {args : List Ty}
  {res : Ty}
  prim : Prim args res
  operands : Levels args

/-- The level of `stmts[index]`: the block's inputs hold the levels below `inputs`. -/
private def levelOfIndex (inputs index : Nat) : Nat :=
  inputs + index

/-- Reads how many inputs are in scope and accumulates let-normal statements. -/
private abbrev Tape := ReaderT Nat (StateT (Array Stmt) (Except String))

/-- Staging monad. Only `stageTerm` runs it, so its handles stay inside one staging. -/
structure Stage (σ : Type) (α : Type) where
  private mk ::
  private run : Tape α

instance {σ : Type} : Monad (Stage σ) where
  pure value := ⟨pure value⟩
  bind stage next := ⟨stage.run >>= fun value => (next value).run⟩

instance {σ : Type} : MonadExceptOf String (Stage σ) where
  throw message := ⟨throw message⟩
  tryCatch stage handle := ⟨tryCatch stage.run fun message => (handle message).run⟩

def Stage.prim
    {σ : Type}
    {args : List Ty}
    {res : Ty}
    (p : Prim args res)
    (operands : Reps σ args)
  : Stage σ (Rep σ res) :=
  ⟨do
    let inputs ← read
    let stmt : Stmt := ⟨p, operands.map (G := fun _ => Nat) (·.level)⟩
    modifyGet fun stmts => (⟨levelOfIndex inputs stmts.size⟩, stmts.push stmt)⟩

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
-- Inlining a term
--

/-- Stage `term`'s statements over `inputs`, one primitive at a time. -/
def Term.inline
    {σ : Type}
    {Γ : List Ty}
    {tys : List Ty}
  : Term Γ tys → Reps σ Γ → Stage σ (Reps σ tys)
  | .results vars, inputs => pure (vars.map (inputs.get ·))
  | .let_ p operands body, inputs => do
    let out ← Stage.prim p (operands.map (inputs.get ·))
    body.inline (.cons out inputs)

--
-- Pruning statements the results do not depend on
--

/-- Which levels `results` depend on, marked in one sweep down from the last statement. -/
private def demanded (inputs : Nat) (stmts : Array Stmt) (results : List Nat) : Array Bool :=
  let mark (marked : Array Bool) (level : Nat) := marked.setIfInBounds level true
  let marked := results.foldl mark (Array.replicate (levelOfIndex inputs stmts.size) false)
  stmts.zipIdx.foldr (init := marked) fun (stmt, index) marked =>
    if marked[levelOfIndex inputs index]! then
      (stmt.operands.toList fun level => level).foldl mark marked
    else
      marked

/-- `stmts` without the statements `results` do not depend on, renumbered to stay dense. -/
private def prune
    {tys : List Ty}
    (inputs : Nat)
    (stmts : Array Stmt)
    (results : Levels tys)
  : Array Stmt × Levels tys :=
  let live := demanded inputs stmts (results.toList fun level => level)
  let renumber (moved : Array Nat) (level : Nat) := moved.getD level level
  let init : Array Stmt × Array Nat := (#[], Array.range inputs)
  let (kept, moved) := stmts.zipIdx.foldl (init := init) fun (kept, moved) (stmt, index) =>
    if live[levelOfIndex inputs index]! then
      let operands := stmt.operands.map (G := fun _ => Nat) (renumber moved)
      (kept.push { stmt with operands }, moved.push (levelOfIndex inputs kept.size))
    else
      (kept, moved.push 0)
  (kept, results.map (G := fun _ => Nat) (renumber moved))

--
-- Elaboration from de Bruijn levels to intrinsically typed `Term`
--

-- Handles cannot be forged or escape their staging, so no lookup below fails for a staged term.

private def memberAt : (ctx : List Ty) → Fin ctx.length → (ty : Ty) → Except String (Member ty ctx)
  | [], index, _ => index.elim0
  | head :: _, ⟨0, _⟩, ty =>
    if h : head = ty then .ok (h ▸ .head)
    else .error s!"elaborate: type mismatch (expected {repr ty}, got {repr head})"
  | _ :: rest, ⟨index + 1, h⟩, ty => do
    pure (.tail (← memberAt rest ⟨index, Nat.lt_of_succ_lt_succ h⟩ ty))

/-- Where `level` sits in `ctx`, which lists the levels in scope from the newest down to 0. -/
private def lookup (ctx : List Ty) {ty : Ty} (level : Nat) : Except String (Member ty ctx) :=
  if h : level < ctx.length then
    memberAt ctx ⟨ctx.length - 1 - level, by omega⟩ ty
  else
    .error s!"elaborate: level {level} escapes scope of depth {ctx.length}"

private def elaborateStmts
    (ctx : List Ty)
    {tys : List Ty}
    (results : Levels tys)
  : List Stmt → Except String (Term ctx tys)
  | [] => do pure (.results (← results.mapM (G := fun ty => Member ty ctx) (lookup ctx)))
  | stmt :: rest => do
    let operands ← stmt.operands.mapM (G := fun ty => Member ty ctx) (lookup ctx)
    let body ← elaborateStmts (stmt.res :: ctx) results rest
    pure (.let_ stmt.prim operands body)

/-- A handle for each variable of the context `tys`, whose head is the newest. -/
private def Reps.ofContext {σ : Type} : (tys : List Ty) → Reps σ tys
  | [] => .nil
  | _ :: rest => .cons ⟨rest.length⟩ (Reps.ofContext rest)

/-- Elaborate `f`, staged over a handle for each input, into an intrinsically typed `Term`. -/
def stageTerm
    {inputs outputs : List Ty}
    (f : {σ : Type} → Reps σ inputs → Stage σ (Reps σ outputs))
  : Except String (Term inputs outputs) := do
  let staged := (f (σ := Unit) (.ofContext inputs)).run
  let (results, stmts) ← (staged.run inputs.length).run #[]
  let (stmts, results) := prune inputs.length stmts (results.map (G := fun _ => Nat) (·.level))
  elaborateStmts inputs results stmts.toList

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
    {d : DType}
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (f : {σ : Type} → I (Tensor σ d) → Stage σ (O (Tensor σ d)))
  : Except String (Term (PyTree.tys d I) (PyTree.tys d O)) :=
  stageTerm fun inputs => do
    let outputs ← f (← MonadExcept.ofExcept (PyTree.ofHList inputs))
    MonadExcept.ofExcept (PyTree.toHList outputs)

end Glean

import Lean
import Glean.Tensor.Basic

namespace Glean.Tensor

open Lean Elab Command Meta Deriving

--
-- PyTree
--

/--
A record whose leaves are `F shape` for its last parameter `F`, after Haskell's higher-kinded
data. One declaration then names the values `P (Value DType)`, the symbolic tensors
`P (Tensor d)`, and anything else stored per leaf, all with the same shapes. `Pos shape`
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
-- Leaves in traversal order
--

private def foldShaped?
    {F : Shape → Type}
    {L : List Shape → Type}
    (nil : L [])
    (cons : {shape : Shape} → {shapes : List Shape} → F shape → L shapes → L (shape :: shapes))
  : (shapes : List Shape) → List ((shape : Shape) × F shape) → Option (L shapes)
  | [], [] => some nil
  | shape :: shapes, ⟨found, leaf⟩ :: rest =>
    if h : found = shape then (foldShaped? nil cons shapes rest).map (cons (h ▸ leaf)) else none
  | _, _ => none

/--
The leaves of `tree` folded from the right into `L`, a list that `leafShapes` types: `cons` puts
one leaf in front of those after it.
-/
def PyTree.foldLeaves
    {P : (Shape → Type) → Type}
    [PyTree P]
    {F : Shape → Type}
    {L : List Shape → Type}
    (nil : L [])
    (cons : {shape : Shape} → {shapes : List Shape} → F shape → L shapes → L (shape :: shapes))
    (tree : P F)
  : Except String (L (leafShapes P)) :=
  let leaves := toList (fun shape leaf => (⟨shape, leaf⟩ : (shape : Shape) × F shape)) tree
  match foldShaped? nil cons (leafShapes P) leaves with
  | some folded => .ok folded
  | none => .error "pytree: leaves do not follow leafShapes"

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

private def unfoldShaped
    {F : Shape → Type}
    {L : List Shape → Type}
    (uncons : {shape : Shape} → {shapes : List Shape} → L (shape :: shapes) → F shape × L shapes)
  : (shapes : List Shape) → L shapes → List ((shape : Shape) × F shape)
  | [], _ => []
  | shape :: shapes, leaves =>
    let (leaf, rest) := uncons leaves
    ⟨shape, leaf⟩ :: unfoldShaped uncons shapes rest

/--
The pytree whose leaves are `leaves`, a list that `leafShapes` types: `uncons` splits its first
leaf from those after it.
-/
def PyTree.unfoldLeaves
    {P : (Shape → Type) → Type}
    [PyTree P]
    {F : Shape → Type}
    {L : List Shape → Type}
    (uncons : {shape : Shape} → {shapes : List Shape} → L (shape :: shapes) → F shape × L shapes)
    (leaves : L (leafShapes P))
  : Except String (P F) :=
  let build : StateT (List ((shape : Shape) × F shape)) (Except String) (P F) :=
    generateM fun shape _ => nextLeaf shape
  build.run' (unfoldShaped uncons (leafShapes P) leaves)

--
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

end Glean.Tensor

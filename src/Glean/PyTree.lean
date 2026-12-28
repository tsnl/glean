import Lean
import Glean.Core
import Glean.Util.HList

namespace Glean

--
-- PyTree
--

/--
A record whose leaves are `F d shape` for its last parameter `F`, after Haskell's higher-kinded
data. One declaration then names the symbolic tensors `P Tensor`, the elements on a device
`P Buffer`, and anything else stored per leaf, all with the same dtypes and shapes. `P F` is a list
with an `F d shape` for each of `tys`, under names.
-/
class PyTree (P : (DType → Shape → Type) → Type) where
  tys : List Ty
  leaves {F : DType → Shape → Type} : P F → HList (fun ty => F ty.dtype ty.shape) tys
  ofLeaves {F : DType → Shape → Type} : HList (fun ty => F ty.dtype ty.shape) tys → P F

namespace PyTree

variable {P : (DType → Shape → Type) → Type} [PyTree P] {F G H : DType → Shape → Type}

/-- The leaves of dtype `d` and shape `shape`, by where they are. -/
abbrev Pos (P : (DType → Shape → Type) → Type) [PyTree P] (d : DType) (shape : Shape) : Type :=
  Member (.tensor d shape) (tys P)

def get {d : DType} {shape : Shape} (tree : P F) (pos : Pos P d shape) : F d shape :=
  (leaves tree).get pos

def generateM
    {M : Type → Type}
    [Monad M]
    (leaf : (d : DType) → (shape : Shape) → Pos P d shape → M (F d shape))
  : M (P F) := do
  pure (ofLeaves (← (HList.members (tys P)).mapM fun {ty : Ty} pos => leaf ty.dtype ty.shape pos))

def generate (leaf : (d : DType) → (shape : Shape) → Pos P d shape → F d shape) : P F :=
  ofLeaves ((HList.members (tys P)).map fun {ty : Ty} pos => leaf ty.dtype ty.shape pos)

def zipWith
    (leaf : (d : DType) → (shape : Shape) → F d shape → G d shape → H d shape)
    (a : P F)
    (b : P G)
  : P H :=
  generate fun d shape pos => leaf d shape (get a pos) (get b pos)

def mapM
    {M : Type → Type}
    [Monad M]
    (leaf : (d : DType) → (shape : Shape) → F d shape → M (G d shape))
    (tree : P F)
  : M (P G) := do
  pure (ofLeaves (← (leaves tree).mapM fun {ty : Ty} => leaf ty.dtype ty.shape))

def map (leaf : (d : DType) → (shape : Shape) → F d shape → G d shape) (tree : P F) : P G :=
  ofLeaves ((leaves tree).map fun {ty : Ty} => leaf ty.dtype ty.shape)

def toList {α : Type} (f : (d : DType) → (shape : Shape) → F d shape → α) (tree : P F) : List α :=
  (leaves tree).toList fun {ty : Ty} => f ty.dtype ty.shape

end PyTree

--
-- `deriving PyTree`
--

section

open Lean Elab Command Meta Deriving

/-- `DType → Shape → Type`, the kind of a pytree's leaf functor. -/
private def leafKind : MetaM Expr := do
  mkArrow (mkConst ``DType) (← mkArrow (mkConst ``Shape) (mkSort .one))

/-- `(DType → Shape → Type) → Type`: a parameter of this type is itself a pytree. -/
private def pyTreeKind : MetaM Expr := do
  mkArrow (← leafKind) (mkSort .one)

private abbrev BracketedBinder := TSyntax ``Parser.Term.bracketedBinder

private inductive Field where
  | leaf (name : Name) (d shape : Lean.Term)
  | subtree (name : Name) (pyTree : Lean.Term)

private def Field.name : Field → Name
  | .leaf name .. | .subtree name _ => name

private def mkParamBinders (params : Array Expr)
  : TermElabM (Array Ident × Array BracketedBinder) := do
  let kind ← pyTreeKind
  let idents ← params.mapM fun p => return mkIdent (← p.fvarId!.getUserName)
  let implicit ← idents.mapM fun x => `(implicitBinderF| {$x})
  let inst ← (params.zip idents).filterMapM fun (p, x) => do
    if ← isDefEq (← inferType p) kind then
      return some (← `(instBinderF| [PyTree $x]))
    return none
  return (idents, implicit.map (⟨·.raw⟩) ++ inst.map (⟨·.raw⟩))

private def analyzeField (leafFunctor : Expr) (name : Name) (field : Expr) : TermElabM Field := do
  let type ← whnfR (← inferType field)
  match type.getAppFn == leafFunctor, type.getAppArgs with
  | true, #[d, shape] =>
    return .leaf name (← PrettyPrinter.delab d) (← PrettyPrinter.delab shape)
  | _, _ =>
    return .subtree name (← PrettyPrinter.delab (← mkLambdaFVars #[leafFunctor] type).eta)

private def mkPyTreeInstance
    (declName ctorName : Name)
    (binders : Array BracketedBinder)
    (self : Lean.Term)
    (fields : Array Field)
  : TermElabM Command := do
  let tree := mkIdent (← mkFreshUserName `tree)
  let rest := mkIdent (← mkFreshUserName `rest)
  let parts ← fields.mapM fun field => return mkIdent (← mkFreshUserName field.name)
  let tys ← fields.foldrM (init := ← `([])) fun field tys =>
    match field with
    | .leaf _ d shape => `(Ty.tensor $d $shape :: $tys)
    | .subtree _ pyTree => `(PyTree.tys $pyTree ++ $tys)
  let leaves ← fields.foldrM (init := ← `(HList.nil)) fun field leaves =>
    let part := mkCIdent (declName ++ field.name)
    match field with
    | .leaf .. => `(HList.cons ($part $tree) $leaves)
    | .subtree .. => `(HList.append (PyTree.leaves ($part $tree)) $leaves)
  let made ← (fields.zip parts).mapM fun (field, part) =>
    match field with
    | .leaf .. => `($part)
    | .subtree .. => `(PyTree.ofLeaves $part)
  let whole : Lean.Term := ⟨Syntax.mkApp (mkCIdent ctorName) made⟩
  let ofLeaves ← (fields.zip parts).foldrM (init := whole) fun (field, part) whole =>
    match field with
    | .leaf .. => `(let ($part, $rest) := HList.uncons $rest; $whole)
    | .subtree .. => `(let ($part, $rest) := HList.split $rest; $whole)
  `(instance $binders:bracketedBinder* : PyTree $self where
      tys := $tys
      leaves $tree:ident := $leaves
      ofLeaves $rest:ident := $ofLeaves)

/--
For a structure `S params F`, a `PyTree (S params)` instance. A field whose type is `F d shape` is
a leaf, and any other field is a nested pytree. A parameter of kind
`(DType → Shape → Type) → Type` gets a `[PyTree _]` binder.
-/
private def mkPyTreeCommand (declName : Name) : TermElabM Command := do
  let indVal ← getConstInfoInduct declName
  let ctorName := indVal.ctors[0]!
  forallTelescopeReducing (← getConstInfoCtor ctorName).type fun xs _ => do
    let params := xs.extract 0 indVal.numParams
    unless ← (params.back?.map fun p => do isDefEq (← inferType p) (← leafKind)).getD (pure false)
      do throwError "deriving PyTree requires a trailing `(DType → Shape → Type)` parameter"
    let (paramIdents, binders) ← mkParamBinders params.pop
    let fieldNames := getStructureFields (← getEnv) declName
    let fields ← (fieldNames.zip (xs.extract indVal.numParams xs.size)).mapM fun (name, field) =>
      analyzeField params.back! name field
    let self : Lean.Term := ⟨Syntax.mkApp (mkCIdent declName) paramIdents⟩
    mkPyTreeInstance declName ctorName binders self fields

private def mkPyTreeInstanceHandler (declNames : Array Name) : CommandElabM Bool := do
  let #[declName] := declNames | return false
  unless isStructure (← getEnv) declName do return false
  elabCommand (← liftTermElabM (mkPyTreeCommand declName))
  return true

initialize registerDerivingHandler ``PyTree mkPyTreeInstanceHandler

end

end Glean

import Lean
import Glean.Tensor.Basic

namespace Glean.Tensor

open Lean Elab Command Meta Deriving

--
-- Pytree
--

/--
A record whose leaves are `F shape` for its last parameter `F`, after Haskell's higher-kinded
data. One declaration then names the values `P (Value DType)`, the symbolic tensors
`P (Tensor DType)`, and anything else stored per leaf, all with the same shapes. `Pos shape`
names the leaves of shape `shape`, so `P F` holds exactly one `F shape` at each position.
-/
class Pytree (P : (Shape → Type) → Type) where
  Pos : Shape → Type
  get {F : Shape → Type} {shape : Shape} : P F → Pos shape → F shape
  generateM
      {M : Type → Type}
      [Monad M]
      {F : Shape → Type}
      (leaf : (shape : Shape) → Pos shape → M (F shape))
    : M (P F)

def Pytree.generate
    {P : (Shape → Type) → Type}
    [Pytree P]
    {F : Shape → Type}
    (leaf : (shape : Shape) → Pos P shape → F shape)
  : P F :=
  Id.run (generateM fun shape pos => pure (leaf shape pos))

def Pytree.zipWithM
    {P : (Shape → Type) → Type}
    [Pytree P]
    {M : Type → Type}
    [Monad M]
    {F G H : Shape → Type}
    (leaf : (shape : Shape) → F shape → G shape → M (H shape))
    (a : P F)
    (b : P G)
  : M (P H) :=
  generateM fun shape pos => leaf shape (get a pos) (get b pos)

def Pytree.zipWith
    {P : (Shape → Type) → Type}
    [Pytree P]
    {F G H : Shape → Type}
    (leaf : (shape : Shape) → F shape → G shape → H shape)
    (a : P F)
    (b : P G)
  : P H :=
  generate fun shape pos => leaf shape (get a pos) (get b pos)

def Pytree.mapM
    {P : (Shape → Type) → Type}
    [Pytree P]
    {M : Type → Type}
    [Monad M]
    {F G : Shape → Type}
    (leaf : (shape : Shape) → F shape → M (G shape))
    (a : P F)
  : M (P G) :=
  generateM fun shape pos => leaf shape (get a pos)

def Pytree.map
    {P : (Shape → Type) → Type}
    [Pytree P]
    {F G : Shape → Type}
    (leaf : (shape : Shape) → F shape → G shape)
    (a : P F)
  : P G :=
  generate fun shape pos => leaf shape (get a pos)

def Pytree.toList
    {P : (Shape → Type) → Type}
    [Pytree P]
    {F : Shape → Type}
    {α : Type}
    (f : (shape : Shape) → F shape → α)
    (a : P F)
  : List α :=
  let collect : StateM (List α) (P fun _ => Unit) :=
    mapM (fun shape leaf => modify (f shape leaf :: ·)) a
  (Id.run (collect.run [])).2.reverse

--
-- `deriving Pytree`
--

/-- `(Shape → Type) → Type`: a parameter of this type is itself a pytree. -/
private def pytreeKind : MetaM Expr := do
  let leaf ← mkArrow (mkConst ``Shape) (mkSort .one)
  mkArrow leaf (mkSort .one)

private def applicativeChain (ctor : Ident) (args : Array Term) : TermElabM Term := do
  args.foldlM (fun acc arg => `($acc <*> $arg)) (← `(pure $ctor))

/-- `name` relative to the current namespace, so a declaration can refer to itself by it. -/
private def relativeIdent (name : Name) : TermElabM Ident := do
  let current ← getCurrNamespace
  if current.isPrefixOf name then
    return mkIdent (name.replacePrefix current .anonymous)
  return mkIdent (`_root_ ++ name)

/--
For a structure `S params F`, declare `S.Pos params : Shape → Type` with one constructor per
field, and a `Pytree (S params)` instance. A field whose type is `F shape` is a leaf, named by a
constructor of `S.Pos params shape`; any other field is a nested pytree, whose positions its
constructor wraps. A parameter of kind `(Shape → Type) → Type` gets a `[Pytree _]` binder.
-/
private def mkPytreeCommands (declName : Name) : TermElabM (Array Command) := do
  let indVal ← getConstInfoInduct declName
  let ctorName := indVal.ctors[0]!
  let fieldNames := getStructureFields (← getEnv) declName
  let posName := privateToUserName declName ++ `Pos
  let posIdent ← relativeIdent posName
  forallTelescopeReducing (← getConstInfoCtor ctorName).type fun xs _ => do
    let params := xs.extract 0 indVal.numParams
    if params.isEmpty then
      throwError "deriving Pytree requires a trailing `(Shape → Type)` parameter"
    let leafFunctor := params.back!
    let outerParams := params.pop
    let fields := xs.extract indVal.numParams xs.size
    let kind ← pytreeKind
    let paramIdents ← outerParams.mapM fun p => return mkIdent (← p.fvarId!.getUserName)
    let explicitBinders ← (outerParams.zip paramIdents).mapM fun (p, x) => do
      `(explicitBinderF| ($x : $(← PrettyPrinter.delab (← inferType p))))
    let implicitBinders ← paramIdents.mapM fun x => `(implicitBinderF| {$x})
    let instBinders ← (outerParams.zip paramIdents).filterMapM fun (p, x) => do
      if ← isDefEq (← inferType p) kind then
        return some (← `(instBinderF| [Pytree $x]))
      return none
    let posBinders : Array (TSyntax ``Parser.Term.bracketedBinder) :=
      explicitBinders.map (⟨·.raw⟩) ++ instBinders.map (⟨·.raw⟩)
    let instanceBinders : Array (TSyntax ``Parser.Term.bracketedBinder) :=
      implicitBinders.map (⟨·.raw⟩) ++ instBinders.map (⟨·.raw⟩)
    let pos : Term := ⟨Syntax.mkApp posIdent paramIdents⟩
    let self : Term := ⟨Syntax.mkApp (mkCIdent declName) paramIdents⟩
    let fieldTypes ← fields.mapM fun f => do whnfR (← inferType f)
    let leafFields := fieldTypes.map (·.getAppFn == leafFunctor)
    let ctorNames := fieldNames.map (mkIdent ·)
    let ctorTypes ← (fieldTypes.zip leafFields).mapM fun (fieldType, isLeaf) => do
      if isLeaf then
        `($pos $(← PrettyPrinter.delab fieldType.appArg!))
      else
        let subtree ← PrettyPrinter.delab (← mkLambdaFVars #[leafFunctor] fieldType).eta
        `({shape : Shape} → Pytree.Pos $subtree shape → $pos shape)
    let posCtors ← fieldNames.mapM fun field => relativeIdent (posName ++ field)
    let leaf := mkIdent (← mkFreshUserName `leaf)
    let a := mkIdent (← mkFreshUserName `a)
    let p := mkIdent (← mkFreshUserName `pos)
    let generated ← (leafFields.zip posCtors).mapM fun (isLeaf, posCtor) =>
      if isLeaf then `($leaf _ $posCtor)
      else `(Pytree.generateM fun shape pos => $leaf shape ($posCtor pos))
    let projs := fieldNames.map fun name => mkCIdent (declName ++ name)
    let getAlts ← ((leafFields.zip posCtors).zip projs).mapM fun ((isLeaf, posCtor), proj) =>
      if isLeaf then `(Parser.Term.matchAltExpr| | $posCtor => $proj $a)
      else `(Parser.Term.matchAltExpr| | $posCtor $p => Pytree.get ($proj $a) $p)
    let posDecl ← if isPrivateName declName then
      `(private inductive $posIdent:ident $posBinders:bracketedBinder* : Shape → Type
          where $[| $ctorNames:ident : $ctorTypes]*)
    else
      `(inductive $posIdent:ident $posBinders:bracketedBinder* : Shape → Type
          where $[| $ctorNames:ident : $ctorTypes]*)
    let ctor := mkCIdent ctorName
    let inst ← `(instance $instanceBinders:bracketedBinder* : Pytree $self where
        Pos := $pos
        get $a:ident $p:ident := match $p:ident with $getAlts:matchAlt*
        generateM $leaf:ident := $(← applicativeChain ctor generated))
    return #[posDecl, inst]

private def mkPytreeInstanceHandler (declNames : Array Name) : CommandElabM Bool := do
  let #[declName] := declNames | return false
  unless isStructure (← getEnv) declName do return false
  for command in ← liftTermElabM (mkPytreeCommands declName) do
    elabCommand command
  return true

initialize registerDerivingHandler ``Pytree mkPytreeInstanceHandler

end Glean.Tensor

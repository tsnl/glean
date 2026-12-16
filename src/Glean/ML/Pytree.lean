import Lean
import Glean.Tensor.Basic

namespace Glean.ML.Pytree

open Lean Elab Command Meta Deriving
open Glean.Tensor.Basic

--
-- Pytree
--

/--
A record whose leaves are `F shape` for its last parameter `F`, after Haskell's higher-kinded
data. One declaration then names the graph inputs `P (Tensor DType)`, the weights
`P (Value DType)`, and anything else stored per leaf, all with the same shapes.
-/
class Pytree (P : (Shape → Type) → Type) where
  generateM
      {M : Type → Type}
      [Monad M]
      {F : Shape → Type}
      (leaf : (shape : Shape) → M (F shape))
    : M (P F)
  zipWithM
      {M : Type → Type}
      [Monad M]
      {F G H : Shape → Type}
      (leaf : (shape : Shape) → F shape → G shape → M (H shape))
      (a : P F)
      (b : P G)
    : M (P H)

def Pytree.generate
    {P : (Shape → Type) → Type}
    [Pytree P]
    {F : Shape → Type}
    (leaf : (shape : Shape) → F shape)
  : P F :=
  Id.run (generateM fun shape => pure (leaf shape))

def Pytree.zipWith
    {P : (Shape → Type) → Type}
    [Pytree P]
    {F G H : Shape → Type}
    (leaf : (shape : Shape) → F shape → G shape → H shape)
    (a : P F)
    (b : P G)
  : P H :=
  Id.run (zipWithM (fun shape x y => pure (leaf shape x y)) a b)

def Pytree.mapM
    {P : (Shape → Type) → Type}
    [Pytree P]
    {M : Type → Type}
    [Monad M]
    {F G : Shape → Type}
    (leaf : (shape : Shape) → F shape → M (G shape))
    (a : P F)
  : M (P G) :=
  zipWithM (fun shape x _ => leaf shape x) a a

def Pytree.map
    {P : (Shape → Type) → Type}
    [Pytree P]
    {F G : Shape → Type}
    (leaf : (shape : Shape) → F shape → G shape)
    (a : P F)
  : P G :=
  Id.run (mapM (fun shape x => pure (leaf shape x)) a)

--
-- `deriving Pytree`
--

/-- `(Shape → Type) → Type`: a parameter of this type is itself a pytree. -/
private def pytreeKind : MetaM Expr := do
  let leaf ← mkArrow (mkConst ``Shape) (mkSort .one)
  mkArrow leaf (mkSort .one)

private def applicativeChain (ctor : Ident) (args : Array Term) : TermElabM Term := do
  args.foldlM (fun acc arg => `($acc <*> $arg)) (← `(pure $ctor))

/--
A field whose type is `F shape` is a leaf, and any other field is a nested pytree.
A parameter of kind `(Shape → Type) → Type` gets a `[Pytree _]` binder.
-/
private def mkPytreeInstance (declName : Name) : TermElabM Command := do
  let indVal ← getConstInfoInduct declName
  let ctorName := indVal.ctors[0]!
  let fieldNames := getStructureFields (← getEnv) declName
  forallTelescopeReducing (← getConstInfoCtor ctorName).type fun xs _ => do
    let params := xs.extract 0 indVal.numParams
    let leafFunctor := params.back!
    let outerParams := params.pop
    let fields := xs.extract indVal.numParams xs.size
    let kind ← pytreeKind
    let paramIdents ← outerParams.mapM fun p => return mkIdent (← p.fvarId!.getUserName)
    let implicitBinders ← paramIdents.mapM fun x => `(implicitBinderF| {$x})
    let instBinders ← (outerParams.zip paramIdents).filterMapM fun (p, x) => do
      if ← isDefEq (← inferType p) kind then
        return some (← `(instBinderF| [Pytree $x]))
      return none
    let binders : Array (TSyntax ``Parser.Term.bracketedBinder) :=
      implicitBinders.map (⟨·.raw⟩) ++ instBinders.map (⟨·.raw⟩)
    let leafFields ← fields.mapM fun f =>
      return (← whnfR (← inferType f)).getAppFn == leafFunctor
    let leaf := mkIdent (← mkFreshUserName `leaf)
    let a := mkIdent (← mkFreshUserName `a)
    let b := mkIdent (← mkFreshUserName `b)
    let generated ← leafFields.mapM fun isLeaf =>
      if isLeaf then `($leaf _) else `(Pytree.generateM $leaf)
    let zipped ← (leafFields.zip fieldNames).mapM fun (isLeaf, field) => do
      let proj := mkCIdent (declName ++ field)
      if isLeaf then `($leaf _ ($proj $a) ($proj $b))
      else `(Pytree.zipWithM $leaf ($proj $a) ($proj $b))
    let ctor := mkCIdent ctorName
    let self : Term := ⟨Syntax.mkApp (mkCIdent declName) paramIdents⟩
    `(instance $binders:bracketedBinder* : Pytree $self where
        generateM $leaf:ident := $(← applicativeChain ctor generated)
        zipWithM $leaf:ident $a:ident $b:ident := $(← applicativeChain ctor zipped))

private def mkPytreeInstanceHandler (declNames : Array Name) : CommandElabM Bool := do
  let #[declName] := declNames | return false
  unless isStructure (← getEnv) declName do return false
  elabCommand (← liftTermElabM (mkPytreeInstance declName))
  return true

initialize registerDerivingHandler ``Pytree mkPytreeInstanceHandler

end Glean.ML.Pytree

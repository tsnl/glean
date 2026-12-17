import Glean.Tensor.IR

namespace Glean.Tensor

--
-- Staged handles and de Bruijn level ANF statements
--

/-- A staged value of type `ty`, tracked by de Bruijn level (input at 0, `stmts[i]` at `i + 1`). -/
structure Rep (ty : Ty) where
  level : Nat
deriving BEq, DecidableEq, Repr

set_option linter.dupNamespace false in
abbrev Tensor (d : DType) (shape : Shape) := Rep (.tensor d shape)
abbrev Scalar (d : DType) := Rep (.tensor d #[])

inductive Stmt where
  | prim {args : List Ty} {res : Ty} (p : Prim args res) (argLevels : Vector Nat args.length)
  | tuple (elems : List (Ty × Nat))
  | proj (srcLevel : Nat) (srcTys : List Ty) (idx : Nat) (resTy : Ty)

def Stmt.ty : Stmt → Ty
  | .prim (res := res) _ _ => res
  | .tuple elems => .tuple (elems.map Prod.fst)
  | .proj _ _ _ resTy => resTy

/-- Staging monad accumulating ANF statements with input at level 0. -/
abbrev Stage := StateT (Array Stmt) (Except String)

--
-- Core staging primitives
--

private def emit (stmt : Stmt) : Stage (Rep stmt.ty) :=
  modifyGet fun stmts => (⟨stmts.size + 1⟩, stmts.push stmt)

def Stage.prim
    {args : List Ty}
    {res : Ty}
    (p : Prim args res)
    (argLevels : Vector Nat args.length)
  : Stage (Rep res) :=
  emit (.prim p argLevels)

--
-- Packing host tuples and pytrees across staged boundaries
--

class Pack (α : Type) where
  ty : Ty
  pack : α → Stage (Rep ty)
  unpack : Rep ty → Stage α

instance {t : Ty} : Pack (Rep t) where
  ty := t
  pack x := pure x
  unpack x := pure x

instance : Pack Unit where
  ty := Ty.unit
  pack _ := emit (.tuple [])
  unpack _ := pure ()

instance {α β : Type} [Pack α] [Pack β] : Pack (α × β) where
  ty := Ty.pair (Pack.ty α) (Pack.ty β)
  pack p := do
    let a ← Pack.pack p.1
    let b ← Pack.pack p.2
    emit (.tuple [(Pack.ty α, a.level), (Pack.ty β, b.level)])
  unpack r := do
    let a ← emit (.proj r.level [Pack.ty α, Pack.ty β] 0 (Pack.ty α))
    let b ← emit (.proj r.level [Pack.ty α, Pack.ty β] 1 (Pack.ty β))
    pure (← Pack.unpack a, ← Pack.unpack b)

private def packPyTree
    {d : DType}
    {P : (Shape → Type) → Type}
    [PyTree P]
    (tree : P (Tensor d))
  : Stage (Rep (PyTree.ty d P)) :=
  let elems := PyTree.toList (fun shape t => (Ty.tensor d shape, t.level)) tree
  modifyGet fun stmts => (⟨stmts.size + 1⟩, stmts.push (.tuple elems))

private def unpackPyTree
    {d : DType}
    {P : (Shape → Type) → Type}
    [PyTree P]
    (tupleRep : Rep (PyTree.ty d P))
  : Stage (P (Tensor d)) := do
  let leafTys := (PyTree.leafShapes P).map (.tensor d)
  let go : StateT Nat Stage (P (Tensor d)) :=
    PyTree.generateM fun shape _ => do
      let idx ← modifyGet fun i => (i, i + 1)
      emit (.proj tupleRep.level leafTys idx (.tensor d shape))
  go.run' 0

instance {d : DType} {P : (Shape → Type) → Type} [PyTree P] : Pack (P (Tensor d)) where
  ty := PyTree.ty d P
  pack := packPyTree
  unpack := unpackPyTree

--
-- Elaboration from de Bruijn levels to intrinsically typed `Term`
--

private def lookupIndex : (ctx : List Ty) → Nat → (ty : Ty) → Except String (Member ty ctx)
  | [], _, _ => .error "elaborate: index out of range"
  | t :: _, 0, ty =>
    if h : t = ty then .ok (h ▸ .head)
    else .error s!"elaborate: type mismatch (expected {repr ty}, got {repr t})"
  | _ :: ts, n + 1, ty => do
    pure (.tail (← lookupIndex ts n ty))

private def lookupLevel
    (ctx : List Ty)
    (level : Nat)
    (ty : Ty)
  : Except String (Member ty ctx) :=
  if level < ctx.length then
    lookupIndex ctx (ctx.length - 1 - level) ty
  else
    .error s!"elaborate: level {level} escapes scope of depth {ctx.length}"

private def elaborateArgs
    (ctx : List Ty)
  : (tys : List Ty) → List Nat → Except String (Terms ctx tys)
  | [], [] => .ok .nil
  | t :: ts, lvl :: lvls => do
    let head := Term.var (← lookupLevel ctx lvl t)
    let tail ← elaborateArgs ctx ts lvls
    pure (.cons head tail)
  | _, _ => .error "elaborate: operand count mismatch"

private def elaborateTuple
    (ctx : List Ty)
  : (elems : List (Ty × Nat)) → Except String (Terms ctx (elems.map Prod.fst))
  | [] => .ok .nil
  | (t, lvl) :: rest => do
    let head := Term.var (← lookupLevel ctx lvl t)
    let tail ← elaborateTuple ctx rest
    pure (.cons head tail)

private def elaborateStmt (ctx : List Ty) : (stmt : Stmt) → Except String (Term ctx stmt.ty)
  | .prim (args := args) p argLevels => do
    let operands ← elaborateArgs ctx args argLevels.toList
    pure (.prim p operands)
  | .tuple elems => do
    let ts ← elaborateTuple ctx elems
    pure (.tuple ts)
  | .proj srcLevel srcTys idx resTy => do
    let src ← lookupLevel ctx srcLevel (.tuple srcTys)
    let member ← lookupIndex srcTys idx resTy
    pure (.proj (.var src) member)

private def elaborateStmts
    (ctx : List Ty)
    (stmts : List Stmt)
    (resultLevel : Nat)
    (targetTy : Ty)
  : Except String (Term ctx targetTy) :=
  match stmts with
  | [] => do pure (.var (← lookupLevel ctx resultLevel targetTy))
  | stmt :: rest => do
    let rhs ← elaborateStmt ctx stmt
    let body ← elaborateStmts (stmt.ty :: ctx) rest resultLevel targetTy
    pure (.let_ rhs body)

/-- Elaborate a staged function `f : Rep a → Stage (Rep b)` into an intrinsically typed `Term`. -/
def stageTerm
    {a b : Ty}
    (f : Rep a → Stage (Rep b))
  : Except String (Term [a] b) := do
  let (res, stmts) ← (f ⟨0⟩).run #[]
  elaborateStmts [a] stmts.toList res.level b

/-- Elaborate any staged function over `Pack`-able inputs and outputs into a `Term`. -/
def stageFn
    {α β : Type}
    [Pack α]
    [Pack β]
    (f : α → Stage β)
  : Except String (Term [Pack.ty α] (Pack.ty β)) :=
  stageTerm fun arg => do
    Pack.pack (← f (← Pack.unpack arg))

end Glean.Tensor

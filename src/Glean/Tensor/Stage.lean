import Glean.Tensor.IR

namespace Glean.Tensor

--
-- Staged handles and de Bruijn level ANF statements
--

/-- A staged value of type `ty`, tracked by de Bruijn level. -/
structure Rep (ty : Ty) where
  level : Nat

set_option linter.dupNamespace false in
abbrev Tensor (d : DType) (shape : Shape) := Rep (.tensor d shape)
abbrev Scalar (d : DType) := Rep (.tensor d #[])

/-- One staged handle for each entry of `tys`. -/
inductive Reps : List Ty → Type where
  | nil : Reps []
  | cons {ty : Ty} {tys : List Ty} (head : Rep ty) (tail : Reps tys) : Reps (ty :: tys)

private def Reps.get {ty : Ty} : {tys : List Ty} → Reps tys → Member ty tys → Rep ty
  | _, .cons head _, .head => head
  | _, .cons _ tail, .tail idx => tail.get idx

inductive Stmt where
  | prim {args : List Ty} {res : Ty} (p : Prim args res) (operands : Reps args)
  | tuple {tys : List Ty} (elems : Reps tys)
  | proj {tys : List Ty} {ty : Ty} (src : Rep (.tuple tys)) (idx : Member ty tys)

private def Stmt.ty : Stmt → Ty
  | .prim (res := res) _ _ => res
  | .tuple (tys := tys) _ => .tuple tys
  | .proj (ty := ty) _ _ => ty

/-- The level of `stmts[index]`: the input holds level 0. -/
def levelOfIndex (index : Nat) : Nat :=
  index + 1

private def stmtAt? (stmts : Array Stmt) : (level : Nat) → Option Stmt
  | 0 => none
  | index + 1 => stmts[index]?

/-- Staging monad accumulating ANF statements. -/
abbrev Stage := StateT (Array Stmt) (Except String)

--
-- Core staging primitives
--

private def emit (stmt : Stmt) : Stage (Rep stmt.ty) :=
  modifyGet fun stmts => (⟨levelOfIndex stmts.size⟩, stmts.push stmt)

def Stage.prim
    {args : List Ty}
    {res : Ty}
    (p : Prim args res)
    (operands : Reps args)
  : Stage (Rep res) :=
  emit (.prim p operands)

private def tupleElems?
    {tys : List Ty}
    (stmts : Array Stmt)
    (src : Rep (.tuple tys))
  : Option (Reps tys) :=
  match stmtAt? stmts src.level with
  | some (.tuple (tys := built) elems) => if h : built = tys then some (h ▸ elems) else none
  | _ => none

/--
Element `idx` of `src`. A tuple this block built is read directly, so a `proj` statement only ever
reads the input or another `proj`.
-/
private def project
    {tys : List Ty}
    {ty : Ty}
    (src : Rep (.tuple tys))
    (idx : Member ty tys)
  : Stage (Rep ty) := do
  match tupleElems? (← get) src with
  | some elems => pure (elems.get idx)
  | none => emit (.proj src idx)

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
  pack _ := emit (.tuple .nil)
  unpack _ := pure ()

instance {α β : Type} [Pack α] [Pack β] : Pack (α × β) where
  ty := Ty.pair (Pack.ty α) (Pack.ty β)
  pack p := do
    let a ← Pack.pack p.1
    let b ← Pack.pack p.2
    emit (.tuple (.cons a (.cons b .nil)))
  unpack src := do
    let a ← project src .head
    let b ← project src (.tail .head)
    pure (← Pack.unpack a, ← Pack.unpack b)

/-- Where each leaf of `shapes` sits in the tuple of its tensors. -/
private def leafMembers
    {d : DType}
  : (shapes : List Shape) →
    List ((shape : Shape) × Member (Ty.tensor d shape) (shapes.map (.tensor d)))
  | [] => []
  | shape :: rest => ⟨shape, .head⟩ :: (leafMembers rest).map fun ⟨leaf, idx⟩ => ⟨leaf, .tail idx⟩

instance {d : DType} {P : (Shape → Type) → Type} [PyTree P] : Pack (P (Tensor d)) where
  ty := PyTree.ty d P
  pack tree := do
    let elems ← MonadExcept.ofExcept <| PyTree.foldLeaves
      (L := fun shapes => Reps (shapes.map (.tensor d)))
      .nil (fun leaf rest => .cons leaf rest) tree
    emit (.tuple elems)
  unpack src := do
    let leaves ← (leafMembers (PyTree.leafShapes P)).mapM fun ⟨shape, idx⟩ => do
      pure (⟨shape, ← project src idx⟩ : (shape : Shape) × Tensor d shape)
    MonadExcept.ofExcept (PyTree.ofList leaves)

--
-- Pruning statements the result does not depend on
--

private def Reps.levels : {tys : List Ty} → Reps tys → List Nat
  | _, .nil => []
  | _, .cons head tail => head.level :: tail.levels

private def Reps.mapLevels (f : Nat → Nat) : {tys : List Ty} → Reps tys → Reps tys
  | _, .nil => .nil
  | _, .cons head tail => .cons ⟨f head.level⟩ (tail.mapLevels f)

private def Stmt.operandLevels : Stmt → List Nat
  | .prim _ operands => operands.levels
  | .tuple elems => elems.levels
  | .proj src _ => [src.level]

private def Stmt.mapLevels (f : Nat → Nat) : Stmt → Stmt
  | .prim p operands => .prim p (operands.mapLevels f)
  | .tuple elems => .tuple (elems.mapLevels f)
  | .proj src idx => .proj ⟨f src.level⟩ idx

/-- Which levels `result` depends on, marked in one sweep down from the last statement. -/
private def demanded (stmts : Array Stmt) (result : Nat) : Array Bool :=
  let mark (marked : Array Bool) (level : Nat) := marked.setIfInBounds level true
  let marked := mark (Array.replicate (levelOfIndex stmts.size) false) result
  stmts.zipIdx.foldr (init := marked) fun (stmt, index) marked =>
    if marked[levelOfIndex index]! then stmt.operandLevels.foldl mark marked else marked

/-- `stmts` without the statements `result` does not depend on, renumbered to stay dense. -/
private def prune
    {ty : Ty}
    (stmts : Array Stmt)
    (result : Rep ty)
  : Array Stmt × Rep ty :=
  let live := demanded stmts result.level
  -- A level with no entry is out of scope: it is left as it is for elaboration to reject.
  let renumber (moved : Array Nat) (level : Nat) := moved.getD level level
  let init : Array Stmt × Array Nat := (#[], #[0])
  let (kept, moved) := stmts.zipIdx.foldl (init := init) fun (kept, moved) (stmt, index) =>
    if live[levelOfIndex index]! then
      (kept.push (stmt.mapLevels (renumber moved)), moved.push (levelOfIndex kept.size))
    else
      (kept, moved.push 0)
  (kept, ⟨renumber moved result.level⟩)

--
-- Elaboration from de Bruijn levels to intrinsically typed `Term`
--

private def memberAt : (ctx : List Ty) → Fin ctx.length → (ty : Ty) → Except String (Member ty ctx)
  | [], index, _ => index.elim0
  | head :: _, ⟨0, _⟩, ty =>
    if h : head = ty then .ok (h ▸ .head)
    else .error s!"elaborate: type mismatch (expected {repr ty}, got {repr head})"
  | _ :: rest, ⟨index + 1, h⟩, ty => do
    pure (.tail (← memberAt rest ⟨index, Nat.lt_of_succ_lt_succ h⟩ ty))

/-- Where `rep` sits in `ctx`, which lists the levels in scope from the newest down to the input. -/
private def lookup
    (ctx : List Ty)
    {ty : Ty}
    (rep : Rep ty)
  : Except String (Member ty ctx) :=
  if h : rep.level < ctx.length then
    memberAt ctx ⟨ctx.length - 1 - rep.level, by omega⟩ ty
  else
    .error s!"elaborate: level {rep.level} escapes scope of depth {ctx.length}"

private def elaborateReps
    (ctx : List Ty)
  : {tys : List Ty} → Reps tys → Except String (Terms ctx tys)
  | _, .nil => .ok .nil
  | _, .cons head tail => do
    pure (.cons (.var (← lookup ctx head)) (← elaborateReps ctx tail))

private def elaborateStmt (ctx : List Ty) : (stmt : Stmt) → Except String (Term ctx stmt.ty)
  | .prim p operands => do pure (.prim p (← elaborateReps ctx operands))
  | .tuple elems => do pure (.tuple (← elaborateReps ctx elems))
  | .proj src idx => do pure (.proj (.var (← lookup ctx src)) idx)

private def elaborateStmts
    (ctx : List Ty)
    {ty : Ty}
    (result : Rep ty)
  : List Stmt → Except String (Term ctx ty)
  | [] => do pure (.var (← lookup ctx result))
  | stmt :: rest => do
    let rhs ← elaborateStmt ctx stmt
    let body ← elaborateStmts (stmt.ty :: ctx) result rest
    pure (.let_ rhs body)

/-- Elaborate a staged function `f : Rep a → Stage (Rep b)` into an intrinsically typed `Term`. -/
def stageTerm
    {a b : Ty}
    (f : Rep a → Stage (Rep b))
  : Except String (Term [a] b) := do
  let (result, stmts) ← (f ⟨0⟩).run #[]
  let (stmts, result) := prune stmts result
  elaborateStmts [a] result stmts.toList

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

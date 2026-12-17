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

/-- A saturated primitive applied to staged values. -/
structure Stmt where
  {args : List Ty}
  {res : Ty}
  prim : Prim args res
  operands : Reps args

/-- The level of `stmts[index]`: the block's inputs hold the levels below `inputs`. -/
def levelOfIndex (inputs index : Nat) : Nat :=
  inputs + index

/-- Staging monad: reads how many inputs are in scope and accumulates ANF statements. -/
abbrev Stage := ReaderT Nat (StateT (Array Stmt) (Except String))

def Stage.prim
    {args : List Ty}
    {res : Ty}
    (p : Prim args res)
    (operands : Reps args)
  : Stage (Rep res) := do
  let inputs ← read
  modifyGet fun stmts => (⟨levelOfIndex inputs stmts.size⟩, stmts.push ⟨p, operands⟩)

--
-- Pruning statements the results do not depend on
--

private def Reps.levels : {tys : List Ty} → Reps tys → List Nat
  | _, .nil => []
  | _, .cons head tail => head.level :: tail.levels

private def Reps.mapLevels (f : Nat → Nat) : {tys : List Ty} → Reps tys → Reps tys
  | _, .nil => .nil
  | _, .cons head tail => .cons ⟨f head.level⟩ (tail.mapLevels f)

/-- Which levels `results` depend on, marked in one sweep down from the last statement. -/
private def demanded (inputs : Nat) (stmts : Array Stmt) (results : List Nat) : Array Bool :=
  let mark (marked : Array Bool) (level : Nat) := marked.setIfInBounds level true
  let marked := results.foldl mark (Array.replicate (levelOfIndex inputs stmts.size) false)
  stmts.zipIdx.foldr (init := marked) fun (stmt, index) marked =>
    if marked[levelOfIndex inputs index]! then stmt.operands.levels.foldl mark marked else marked

/-- `stmts` without the statements `results` do not depend on, renumbered to stay dense. -/
private def prune
    {tys : List Ty}
    (inputs : Nat)
    (stmts : Array Stmt)
    (results : Reps tys)
  : Array Stmt × Reps tys :=
  let live := demanded inputs stmts results.levels
  -- A level with no entry is out of scope: it is left as it is for elaboration to reject.
  let renumber (moved : Array Nat) (level : Nat) := moved.getD level level
  let init : Array Stmt × Array Nat := (#[], Array.range inputs)
  let (kept, moved) := stmts.zipIdx.foldl (init := init) fun (kept, moved) (stmt, index) =>
    if live[levelOfIndex inputs index]! then
      let operands := stmt.operands.mapLevels (renumber moved)
      (kept.push { stmt with operands }, moved.push (levelOfIndex inputs kept.size))
    else
      (kept, moved.push 0)
  (kept, results.mapLevels (renumber moved))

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

/-- Where `rep` sits in `ctx`, which lists the levels in scope from the newest down to level 0. -/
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
  : {tys : List Ty} → Reps tys → Except String (Vars ctx tys)
  | _, .nil => .ok .nil
  | _, .cons head tail => do
    pure (.cons (← lookup ctx head) (← elaborateReps ctx tail))

private def elaborateStmts
    (ctx : List Ty)
    {tys : List Ty}
    (results : Reps tys)
  : List Stmt → Except String (Term ctx tys)
  | [] => do pure (.results (← elaborateReps ctx results))
  | stmt :: rest => do
    let operands ← elaborateReps ctx stmt.operands
    let body ← elaborateStmts (stmt.res :: ctx) results rest
    pure (.let_ stmt.prim operands body)

/-- A handle for each variable of the context `tys`, whose head is the newest. -/
private def Reps.ofContext : (tys : List Ty) → Reps tys
  | [] => .nil
  | _ :: rest => .cons ⟨rest.length⟩ (Reps.ofContext rest)

/-- Elaborate `f`, staged over a handle for each input, into an intrinsically typed `Term`. -/
def stageTerm
    {inputs outputs : List Ty}
    (f : Reps inputs → Stage (Reps outputs))
  : Except String (Term inputs outputs) := do
  let (results, stmts) ← ((f (.ofContext inputs)).run inputs.length).run #[]
  let (stmts, results) := prune inputs.length stmts results
  elaborateStmts inputs results stmts.toList

/-- Elaborate a staged function between pytrees into a `Term` over their leaves. -/
def stageFn
    {d : DType}
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (f : I (Tensor d) → Stage (O (Tensor d)))
  : Except String (Term (PyTree.tys d I) (PyTree.tys d O)) :=
  stageTerm fun inputs => do
    let args ← MonadExcept.ofExcept <| PyTree.unfoldLeaves
      (L := fun shapes => Reps (shapes.map (.tensor d)))
      (fun | .cons leaf rest => (leaf, rest)) inputs
    let outputs ← f args
    MonadExcept.ofExcept <| PyTree.foldLeaves
      (L := fun shapes => Reps (shapes.map (.tensor d)))
      .nil (fun leaf rest => .cons leaf rest) outputs

end Glean.Tensor

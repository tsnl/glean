import Glean.Tensor.IR
import Glean.Tensor.PyTree

namespace Glean.Tensor

--
-- Staged handles and de Bruijn level ANF blocks
--

/-- A staged value of type `ty`, tracked by its de Bruijn level in the enclosing scope. -/
structure Rep (ty : Ty) where
  level : Nat
deriving BEq, DecidableEq, Repr

set_option linter.dupNamespace false in
abbrev Tensor (d : DType) (shape : Shape) := Rep (.tensor d shape)
abbrev Scalar (d : DType) := Rep (.tensor d #[])

mutual
  inductive StmtRhs where
    | builtin {ty : Ty} (b : Builtin ty)
    | tuple (elems : List (Ty × Nat))
    | proj (srcLevel : Nat) (srcTys : List Ty) (idx : Nat) (resTy : Ty)
    | app (fnLevel argLevel : Nat) (dom cod : Ty)
    | lam (dom cod : Ty) (body : Block)
    | iter (dom cod : Ty) (body : Block)

  structure Stmt where
    ty : Ty
    rhs : StmtRhs

  structure Block where
    stmts : List Stmt
    resultLevel : Nat
    resultTy : Ty
end

/-- Staging monad: carries the base de Bruijn level and accumulates statements for one block. -/
abbrev Stage := ReaderT Nat (StateT (Array Stmt) (Except String))

--
-- Core staging primitives
--

def Stage.emit {ty : Ty} (rhs : StmtRhs) : Stage (Rep ty) := do
  let base ← read
  modifyGet fun stmts => (⟨base + stmts.size⟩, stmts.push ⟨ty, rhs⟩)

def Stage.builtin {ty : Ty} (b : Builtin ty) : Stage (Rep ty) :=
  Stage.emit (.builtin b)

def Stage.app {a b : Ty} (f : Rep (.fn a b)) (x : Rep a) : Stage (Rep b) :=
  Stage.emit (.app f.level x.level a b)

def Stage.unit : Stage (Rep Ty.unit) :=
  Stage.emit (.tuple [])

def Stage.tuple1 {a : Ty} (x : Rep a) : Stage (Rep (.tuple [a])) :=
  Stage.emit (.tuple [(a, x.level)])

def Stage.tuple2 {a b : Ty} (x : Rep a) (y : Rep b) : Stage (Rep (.tuple [a, b])) :=
  Stage.emit (.tuple [(a, x.level), (b, y.level)])

def Stage.tuple3
    {a b c : Ty}
    (x : Rep a)
    (y : Rep b)
    (z : Rep c)
  : Stage (Rep (.tuple [a, b, c])) :=
  Stage.emit (.tuple [(a, x.level), (b, y.level), (c, z.level)])

def Stage.projAt {ts : List Ty} (src : Rep (.tuple ts)) (idx : Nat) (ty : Ty) : Stage (Rep ty) :=
  Stage.emit (.proj src.level ts idx ty)

def Stage.lam {a b : Ty} (body : Rep a → Stage (Rep b)) : Stage (Rep (.fn a b)) := do
  let depth := (← read) + (← get).size
  let param : Rep a := ⟨depth⟩
  let (res, inner) ← ((body param).run (depth + 1)).run #[]
  Stage.emit (.lam a b { stmts := inner.toList, resultLevel := res.level, resultTy := b })

def Stage.iterRaw
    {a b : Ty}
    (body : Rep a → Stage (Rep (.sum a b)))
  : Stage (Rep (.fn a b)) := do
  let depth := (← read) + (← get).size
  let param : Rep a := ⟨depth⟩
  let (res, inner) ← ((body param).run (depth + 1)).run #[]
  Stage.emit (.iter a b { stmts := inner.toList, resultLevel := res.level, resultTy := .sum a b })

--
-- Packing host tuples and structs across staged boundaries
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
  pack _ := Stage.unit
  unpack _ := pure ()

instance {α β : Type} [Pack α] [Pack β] : Pack (α × β) where
  ty := Ty.pair (Pack.ty α) (Pack.ty β)
  pack p := do
    let a ← Pack.pack p.1
    let b ← Pack.pack p.2
    Stage.tuple2 a b
  unpack r := do
    let a ← Stage.projAt r 0 (Pack.ty α)
    let b ← Stage.projAt r 1 (Pack.ty β)
    pure (← Pack.unpack a, ← Pack.unpack b)

def PyTree.ty (d : DType) (P : (Shape → Type) → Type) [PyTree P] : Ty :=
  .tuple ((PyTree.leafShapes P).map (.tensor d))

def PyTree.pack
    {d : DType}
    {P : (Shape → Type) → Type}
    [PyTree P]
    (tree : P (Tensor d))
  : Stage (Rep (PyTree.ty d P)) :=
  let elems := PyTree.toList (fun shape t => (Ty.tensor d shape, t.level)) tree
  Stage.emit (.tuple elems)

def PyTree.unpack
    {d : DType}
    {P : (Shape → Type) → Type}
    [PyTree P]
    (tupleRep : Rep (PyTree.ty d P))
  : Stage (P (Tensor d)) := do
  let leafTys := (PyTree.leafShapes P).map (.tensor d)
  let go : StateT Nat Stage (P (Tensor d)) :=
    PyTree.generateM fun shape _ => do
      let idx ← modifyGet fun i => (i, i + 1)
      Stage.emit (.proj tupleRep.level leafTys idx (.tensor d shape))
  go.run' 0

instance {d : DType} {P : (Shape → Type) → Type} [PyTree P] : Pack (P (Tensor d)) where
  ty := PyTree.ty d P
  pack := PyTree.pack
  unpack := PyTree.unpack

--
-- High-level LMS combinators
--

def recur
    {α β : Type}
    [Pack α]
    [Pack β]
    (next : α)
  : Stage (Rep (.sum (Pack.ty α) (Pack.ty β))) := do
  let f ← Stage.builtin (.inl (a := Pack.ty α) (b := Pack.ty β))
  Stage.app f (← Pack.pack next)

def done
    {α β : Type}
    [Pack α]
    [Pack β]
    (result : β)
  : Stage (Rep (.sum (Pack.ty α) (Pack.ty β))) := do
  let f ← Stage.builtin (.inr (a := Pack.ty α) (b := Pack.ty β))
  Stage.app f (← Pack.pack result)

/-- Strictly tail-recursive loop via Elgot iteration (`recur` continues, `done` exits). -/
def iter
    {α β : Type}
    [Pack α]
    [Pack β]
    (init : α)
    (body : α → Stage (Rep (.sum (Pack.ty α) (Pack.ty β))))
  : Stage β := do
  let loopFn ← Stage.iterRaw (a := Pack.ty α) (b := Pack.ty β) fun state => do
    body (← Pack.unpack state)
  let res ← Stage.app loopFn (← Pack.pack init)
  Pack.unpack res

def if_
    {α : Type}
    [Pack α]
    (cond : Scalar .bool)
    (then_ else_ : Stage α)
  : Stage α := do
  let t ← Stage.lam (a := Ty.unit) (b := Pack.ty α) fun _ => do Pack.pack (← then_)
  let e ← Stage.lam (a := Ty.unit) (b := Pack.ty α) fun _ => do Pack.pack (← else_)
  let b ← Stage.builtin (.branch (r := Pack.ty α))
  let res ← Stage.app b (← Stage.tuple3 cond t e)
  Pack.unpack res

def matchSum
    {α β γ : Type}
    [Pack α]
    [Pack β]
    [Pack γ]
    (scrut : Rep (.sum (Pack.ty α) (Pack.ty β)))
    (onLeft : α → Stage γ)
    (onRight : β → Stage γ)
  : Stage γ := do
  let l ← Stage.lam (a := Pack.ty α) (b := Pack.ty γ) fun x => do
    Pack.pack (← onLeft (← Pack.unpack x))
  let r ← Stage.lam (a := Pack.ty β) (b := Pack.ty γ) fun y => do
    Pack.pack (← onRight (← Pack.unpack y))
  let c ← Stage.builtin (.case (a := Pack.ty α) (b := Pack.ty β) (r := Pack.ty γ))
  let res ← Stage.app c (← Stage.tuple3 scrut l r)
  Pack.unpack res

--
-- Elaboration from de Bruijn levels (`Block`) to intrinsically typed `Term`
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

private def elaborateTuple
    (ctx : List Ty)
  : (elems : List (Ty × Nat)) → Except String (Terms ctx (elems.map Prod.fst))
  | [] => .ok .nil
  | (t, lvl) :: rest => do
    let head := Term.var (← lookupLevel ctx lvl t)
    let tail ← elaborateTuple ctx rest
    pure (.cons head tail)

mutual
  private def elaborateRhs
      (ctx : List Ty)
      (rhs : StmtRhs)
      (expected : Ty)
    : Except String (Term ctx expected) :=
    match rhs with
    | .builtin (ty := ty) b =>
      if h : ty = expected then .ok (h ▸ .builtin b)
      else .error s!"elaborate: builtin type mismatch"
    | .tuple elems =>
      let t := Ty.tuple (elems.map Prod.fst)
      if h : t = expected then do
        let ts ← elaborateTuple ctx elems
        pure (h ▸ .tuple ts)
      else .error s!"elaborate: tuple type mismatch"
    | .proj srcLevel srcTys idx resTy =>
      if h : resTy = expected then do
        let src ← lookupLevel ctx srcLevel (.tuple srcTys)
        let member ← lookupIndex srcTys idx resTy
        pure (h ▸ .proj (.var src) member)
      else .error s!"elaborate: proj type mismatch"
    | .app fnLevel argLevel dom cod =>
      if h : cod = expected then do
        let fn ← lookupLevel ctx fnLevel (.fn dom cod)
        let arg ← lookupLevel ctx argLevel dom
        pure (h ▸ .app (.var fn) (.var arg))
      else .error s!"elaborate: app type mismatch"
    | .lam dom cod body =>
      if h : Ty.fn dom cod = expected then do
        let inner ← elaborateBlock (dom :: ctx) body cod
        pure (h ▸ .lam inner)
      else .error s!"elaborate: lam type mismatch"
    | .iter dom cod body =>
      if h : Ty.fn dom cod = expected then do
        let inner ← elaborateBlock (dom :: ctx) body (.sum dom cod)
        pure (h ▸ .iter inner)
      else .error s!"elaborate: iter type mismatch"
  termination_by sizeOf rhs

  private def elaborateStmts
      (ctx : List Ty)
      (stmts : List Stmt)
      (resultLevel : Nat)
      (targetTy : Ty)
    : Except String (Term ctx targetTy) :=
    match stmts with
    | [] => do
      pure (.var (← lookupLevel ctx resultLevel targetTy))
    | ⟨stmtTy, stmtRhs⟩ :: rest => do
      let rhs ← elaborateRhs ctx stmtRhs stmtTy
      let body ← elaborateStmts (stmtTy :: ctx) rest resultLevel targetTy
      pure (.let_ rhs body)
  termination_by sizeOf stmts

  private def elaborateBlock
      (ctx : List Ty)
      (block : Block)
      (targetTy : Ty)
    : Except String (Term ctx targetTy) :=
    match block with
    | { stmts, resultLevel, .. } => elaborateStmts ctx stmts resultLevel targetTy
  termination_by sizeOf block
end

/-- Elaborate a staged closed function `f : Rep a → Stage (Rep b)` into `Term [] (.fn a b)`. -/
def stageTerm
    {a b : Ty}
    (f : Rep a → Stage (Rep b))
  : Except String (Term [] (.fn a b)) := do
  let (res, stmts) ← ((f ⟨0⟩).run 1).run #[]
  let body ← elaborateBlock [a] { stmts := stmts.toList, resultLevel := res.level, resultTy := b } b
  pure (.lam body)

/-- Elaborate any staged function over `Pack`-able inputs and outputs into a closed `Term`. -/
def stageFn
    {α β : Type}
    [Pack α]
    [Pack β]
    (f : α → Stage β)
  : Except String (Term [] (.fn (Pack.ty α) (Pack.ty β))) :=
  stageTerm fun arg => do
    Pack.pack (← f (← Pack.unpack arg))

end Glean.Tensor

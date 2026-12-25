import Std.Data.HashMap
import Glean.Basic

namespace Glean

universe u

/-!
From terms to a `Block`: finds the terms that hold one op, and binds each op once in the block that
computes it.

A block computes the ops that it needs whichever way its flags go. What only one arm of a branch
needs is computed in that arm, so an arm that is not taken computes nothing. An op that does not
read the state of a loop is computed before the loop, wherever it is written, and as if every loop
went round: what its next state needs is computed even if the loop stops at once.
-/

--
-- The ops of a graph
--

/--
Where `x` is in memory. In what `ShareCommon.shareCommon'` gives, parts that are equal are one
object, so an op is known by its address.
-/
@[implemented_by ptrAddrUnsafe]
private opaque address {α : Type u} (x : @& α) : USize

/-- What a term or an op uses, itself or by way of the ops that it reads. -/
private structure Uses where
  /-- The ops that are computed whenever it is: a bit for the number of each. -/
  needs : Nat := 0
  /-- The binders that it reads: a bit for how many there are from each outwards, itself counted. -/
  reads : Nat := 0
deriving Inhabited

private def Uses.both (a b : Uses) : Uses :=
  { needs := a.needs ||| b.needs, reads := a.reads ||| b.reads }

/--
An op, whose number in the graph is above those of the ops that it needs. `scopes` has a number for
the scope that it is written in and for each around that one: the program is 0, and a loop's body
has one of its own.
-/
private structure Node where
  {scope : Context}
  {outs : List Ty}
  op : Op Term Terms scope outs
  scopes : List Nat
  uses : Uses
  /-- The number of the body of the loop that it is, if it is one. -/
  body : Nat

/-- How many binders are around `node` where it is computed: out from the last that it reads. -/
private def Node.depth (node : Node) : Nat :=
  node.uses.reads.log2

/-- The scope that `node` is computed in. -/
private def Node.home (node : Node) : Nat :=
  (node.scopes.drop (node.scopes.length - 1 - node.depth)).headD 0

private structure Graph where
  nodes : Array Node := #[]
  /-- The number of each op, by the scope that it is written in and its address. -/
  numbers : Std.HashMap (Nat × USize) Nat := {}
  /-- How many scopes have a number. -/
  scopes : Nat := 1

private def Graph.number?
    (graph : Graph)
    {Γ : Context}
    {outs : List Ty}
    (scopes : List Nat)
    (op : Op Term Terms Γ outs)
  : Option Nat :=
  graph.numbers[(scopes.headD 0, address op)]?

--
-- What a loop's body does last
--

/-- Whether `terms` are the results of `op` from the one at `place` on, each of them whole. -/
private def Operands.areResults
    {Γ Δ : Context}
    {made : List Ty}
    (op : Op Term Terms Δ made)
  : {outs : List Ty} → Terms Γ outs → (place : Nat) → Bool
  | _, .nil, place => place == made.length
  | _, .cons (.read found .zero out view _) rest, place =>
    address found == address op && out.position == place && view.dense &&
      rest.areResults op (place + 1)
  | _, .cons _ _, _ => false

/-- The flag and the arms of a branch, if `terms` are all that one makes. -/
private def Operands.branch? {Γ : Context} {outs : List Ty} (terms : Terms Γ outs)
  : Option (Term Γ (.tensor .i32 #[]) × Terms Γ outs × Terms Γ outs) := do
  let ⟨made, op⟩ ← first? terms
  let isAll := terms.areResults op 0
  if same : made = outs then
    match isAll, op with
    | true, .branch flag ifNonzero ifZero => some (flag, same ▸ ifNonzero, same ▸ ifZero)
    | _, _ => none
  else none
where
  first? : {outs : List Ty} → Terms Γ outs → Option ((made : List Ty) × Op Term Terms Γ made)
    | _, .cons (.read op .zero ..) _ => some ⟨_, op⟩
    | _, _ => none

/-- Whether the flag at the front of what a loop's body makes is zero, whichever way it goes. -/
private partial def Operands.stops
    {Γ : Context}
    {state : List Ty}
    (step : Terms Γ (.tensor .i32 #[] :: state))
  : Bool :=
  match step.branch? with
  | some (_, ifNonzero, ifZero) => ifNonzero.stops && ifZero.stops
  | none =>
    match step with
    | .cons (.read (.literal value) ..) _ => value.all fun element => Datatype.toBits element == 0
    | _ => false

--
-- What an op uses
--

private abbrev Walk := StateM Graph

mutual
  /-- What `t` uses, once each op has a number. -/
  private partial def Term.uses {Γ : Context} {ty : Ty} (scopes : List Nat) : Term Γ ty → Walk Uses
    | .var (.read binder ..) => return { reads := 1 <<< (scopes.length - 1 - binder.position) }
    | .read op index .. => do
      let number ← op.number (scopes.drop index.position)
      return ((← get).nodes[number]?.map (·.uses)).getD {}

  private partial def Operands.uses {Γ : Context} {tys : List Ty} (scopes : List Nat)
    : Terms Γ tys → Walk Uses
    | .nil => return {}
    | .cons head tail => return (← head.uses scopes).both (← tail.uses scopes)

  /-- What a loop's body needs to go round again, where `step` is all that it makes. -/
  private partial def Operands.needsNext
      {Γ : Context}
      {state : List Ty}
      (scopes : List Nat)
      (step : Terms Γ (.tensor .i32 #[] :: state))
    : Walk Nat := do
    let needs := (← step.uses scopes).needs
    let some (flag, ifNonzero, ifZero) := step.branch? | return needs
    let flag := (← flag.uses scopes).needs
    match ifNonzero.stops, ifZero.stops with
    | false, true => return flag ||| (← ifNonzero.needsNext scopes)
    | true, false => return flag ||| (← ifZero.needsNext scopes)
    | _, _ => return needs

  private partial def Op.number
      {Γ : Context}
      {outs : List Ty}
      (scopes : List Nat)
      (op : Op Term Terms Γ outs)
    : Walk Nat := do
    if let some number := (← get).number? scopes op then
      return number
    let body ← modifyGet fun graph => (graph.scopes, { graph with scopes := graph.scopes + 1 })
    let uses ← op.usesIn scopes body
    modifyGet fun graph =>
      let number := graph.nodes.size
      let uses := { uses with needs := uses.needs ||| 1 <<< number }
      (number, { graph with
        nodes := graph.nodes.push { op, scopes, uses, body }
        numbers := graph.numbers.insert (scopes.headD 0, address op) number })

  private partial def Op.usesIn
      {Γ : Context}
      {outs : List Ty}
      (scopes : List Nat)
      (body : Nat)
    : Op Term Terms Γ outs → Walk Uses
    | .branch flag ifNonzero ifZero => do
      let ifNonzero ← ifNonzero.uses scopes
      let ifZero ← ifZero.uses scopes
      let either := { ifNonzero.both ifZero with needs := ifNonzero.needs &&& ifZero.needs }
      return (← flag.uses scopes).both either
    | .loop _ init step => do
      let inside ← step.uses (body :: scopes)
      let next := { needs := ← step.needsNext (body :: scopes)
                    reads := inside.reads % 1 <<< scopes.length }
      return (← init.uses scopes).both next
    | op => do
      let operand {ty : Ty} (t : Term Γ ty) : StateT Uses Walk Unit := do
        let uses ← t.uses scopes
        modify (·.both uses)
      let (_, uses) ← (op.mapM (E' := fun _ _ => Unit) (B' := fun _ _ => Unit) (Δ := Γ) operand
        (fun _ => pure ()) (fun loops init _ => return .loop loops (← init.mapM operand) ())).run {}
      return uses
end

--
-- Blocks
--

/--
What is bound where a block is being built, each by its level: how many binders are around the one
that binds it.
-/
private structure Bound where
  /-- The op of each number that is bound. -/
  ops : Std.HashMap Nat Nat := {}
  /-- Each binder of the scope of the terms, innermost first. -/
  binders : List Nat
  /-- The numbers of that scope and of each around it. -/
  scopes : List Nat

/-- `bound`, for the operands of `node`, which are terms of the scope that it is written in. -/
private def Bound.for (bound : Bound) (node : Node) : Bound :=
  let shared := bound.binders.drop (bound.binders.length - node.depth)
  -- It reads no binder further in than these.
  let unread := List.replicate (node.scopes.length - 1 - shared.length) 0
  { bound with binders := unread ++ shared, scopes := node.scopes }

private def binderAt : (Γ : Context) → (position : Nat) → Option ((frame : Frame) × Member frame Γ)
  | [], _ => none
  | frame :: _, 0 => some ⟨frame, .head⟩
  | _ :: Γ, position + 1 => (binderAt Γ position).map fun ⟨frame, binder⟩ => ⟨frame, .tail binder⟩

/-- What `view` reads of `out` of what the binder at `level` brings into scope. -/
private def varAt
    (Γ : Context)
    (level : Nat)
    {tys : List Ty}
    {d : DType}
    {raw shape : Shape}
    (out : Member (.tensor d raw) tys)
    (view : View shape)
    (inRange : view.InRange raw)
  : Option (Var Γ (.tensor d shape)) := do
  let ⟨frame, binder⟩ ← binderAt Γ (Γ.length - 1 - level)
  if same : tys = frame.tys then some (.read binder (same ▸ out) view inRange) else none

private def Graph.var
    (graph : Graph)
    (bound : Bound)
    (Δ : Context)
    {Γ : Context}
    {ty : Ty}
  : Term Γ ty → Option (Var Δ ty)
  | .var (.read binder out view inRange) => do
    varAt Δ (← bound.binders[binder.position]?) out view inRange
  | .read op index out view inRange => do
    let number ← graph.number? (bound.scopes.drop index.position) op
    varAt Δ (← bound.ops[number]?) out view inRange

/-- The ops that `terms` need whichever way the flags go. -/
private def Graph.needsOf (graph : Graph) (scopes : List Nat) {Γ : Context} {tys : List Ty}
  : Terms Γ tys → Nat
  | .nil => 0
  | .cons (.var _) rest => graph.needsOf scopes rest
  | .cons (.read op index ..) rest =>
    let node := (graph.number? (scopes.drop index.position) op).bind (graph.nodes[·]?)
    (node.map (·.uses.needs)).getD 0 ||| graph.needsOf scopes rest

mutual
  /-- The block in the scope `Δ` that computes what `results` need and is not `bound` yet. -/
  private partial def Graph.block
      (graph : Graph)
      (bound : Bound)
      (Δ : Context)
      {Γ : Context}
      {outs : List Ty}
      (results : Terms Γ outs)
    : Option (Block Δ outs) :=
    let needs := graph.needsOf bound.scopes results
    let missing := graph.nodes.zipIdx.filter fun (node, number) =>
      needs.testBit number && !bound.ops.contains number && bound.scopes.contains node.home
    graph.bind bound Δ missing.toList results

  /-- `results`, after a `let_` for each op of `missing`. -/
  private partial def Graph.bind
      (graph : Graph)
      (bound : Bound)
      (Δ : Context)
      {Γ : Context}
      {outs : List Ty}
      (missing : List (Node × Nat))
      (results : Terms Γ outs)
    : Option (Block Δ outs) :=
    match missing with
    | [] => return .return (← results.mapM (graph.var bound Δ))
    | (node, number) :: rest => do
      let op ← graph.op (bound.for node) Δ node
      let bound := { bound with ops := bound.ops.insert number Δ.length }
      return .let_ op (← graph.bind bound ({ tys := node.outs } :: Δ) rest results)

  /-- `node`, whose operands are `bound`, in the scope `Δ`. -/
  private partial def Graph.op (graph : Graph) (bound : Bound) (Δ : Context) (node : Node)
    : Option (Op Var Block Δ node.outs) :=
    node.op.mapM (graph.var bound Δ) (graph.block bound Δ) fun _ init body => do
      let inside := { bound with
        binders := Δ.length :: bound.binders, scopes := node.body :: bound.scopes }
      if loops : Δ.loops then
        return .loop loops (← init.mapM (graph.var bound Δ)) (← graph.block inside (_ :: Δ) body)
      else none
end

/-- The graph of what `results` need. It is `none` only if this pass is wrong. -/
def Terms.block {frame : Frame} {outs : List Ty} (results : Terms [frame] outs)
  : Option (Block [frame] outs) :=
  let results := ShareCommon.shareCommon' results
  -- What reads no input is in the scope `[]`, and is computed with the rest.
  let (_, graph) := (results.uses [0, 0]).run {}
  graph.block { binders := [0], scopes := [0, 0] } [frame] results

/-- The scope of a program whose inputs are `I`. -/
abbrev ProgramScope (I : (DType → Shape → Type) → Type) [PyTree I] : Context :=
  [{ tys := PyTree.tys I }]

/-- The graph of the program `f`. -/
def graphOf
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (f : I (Tensor (ProgramScope I)) → O (Tensor (ProgramScope I)))
  : Option (Block (ProgramScope I) (PyTree.tys O)) :=
  Terms.block (.ofHList (PyTree.leaves (f (PyTree.ofLeaves (F := Tensor _) bound))))

end Glean

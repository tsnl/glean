import Std.Data.HashMap
import Glean.Basic

namespace Glean

universe u

/-!
From terms to a `Block`: finds the terms that hold one op, and binds each op once, in the innermost
block around all that reads it, but in no loop whose state it does not read. If that block is sure
to need it, the block computes it. If not, it is `lazy`, and computed when something first needs it,
with whatever else that block binds for the same readers. So an arm that is not taken computes
nothing, and no op is computed twice.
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

/-- What some terms read. -/
private structure Reads where
  /-- The number of each op. -/
  ops : List Nat := []
  /--
  The binders, by way of those ops too: a bit for how many there are from each outwards, itself
  counted.
  -/
  binders : Nat := 0
deriving Inhabited

private def Reads.both (a b : Reads) : Reads :=
  { ops := a.ops.union b.ops, binders := a.binders ||| b.binders }

/--
An op, whose number in the graph is above those of the ops that it reads. `scopes` has a number for
the scope that it is written in and for each around that one: the program is 0, and a loop's body
has one of its own.
-/
private structure Node where
  {scope : Context}
  {outs : List Ty}
  op : Op Term Terms scope outs
  scopes : List Nat
  /-- What its operands read, and by way of its arms or its body, which binders. -/
  reads : Reads
  /-- The ops that each arm reads, or that the body does. -/
  inner : List (List Nat)
  /-- The number of the body of the loop that it is, if it is one. -/
  body : Nat

/-- How many binders are around `node` where it is computed: out from the last that it reads. -/
private def Node.depth (node : Node) : Nat :=
  node.reads.binders.log2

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

private abbrev Walk := StateM Graph

mutual
  /-- What `t` reads, once each op has a number. -/
  private partial def Term.reads {Γ : Context} {ty : Ty} (scopes : List Nat) : Term Γ ty → Walk Reads
    | .var (.read binder ..) => return { binders := 1 <<< (scopes.length - 1 - binder.position) }
    | .read op index .. => do
      let number ← op.number (scopes.drop index.position)
      let binders := ((← get).nodes[number]?.map (·.reads.binders)).getD 0
      return { ops := [number], binders }

  private partial def Operands.reads {Γ : Context} {tys : List Ty} (scopes : List Nat)
    : Terms Γ tys → Walk Reads
    | .nil => return {}
    | .cons head tail => return (← head.reads scopes).both (← tail.reads scopes)

  private partial def Op.number
      {Γ : Context}
      {outs : List Ty}
      (scopes : List Nat)
      (op : Op Term Terms Γ outs)
    : Walk Nat := do
    if let some number := (← get).number? scopes op then
      return number
    let body ← modifyGet fun graph => (graph.scopes, { graph with scopes := graph.scopes + 1 })
    let operands ← op.operands.foldlM (init := ({} : Reads)) fun reads ⟨_, t⟩ =>
      return reads.both (← t.reads scopes)
    let inner ← match op with
      | .branch _ ifNonzero ifZero => pure [← ifNonzero.reads scopes, ← ifZero.reads scopes]
      | .loop _ _ step => do
        let reads ← step.reads (body :: scopes)
        -- But for the state of the loop itself.
        pure [{ reads with binders := reads.binders % 1 <<< scopes.length }]
      | _ => pure []
    let binders := inner.foldl (· ||| ·.binders) operands.binders
    let node := { op, scopes, reads := { operands with binders }, inner := inner.map (·.ops), body }
    modifyGet fun graph =>
      let number := graph.nodes.size
      (number, { graph with
        nodes := graph.nodes.push node
        numbers := graph.numbers.insert (scopes.headD 0, address op) number })
end

--
-- Where an op is computed
--

/-- When a region runs. -/
private inductive Role where
  | program
  /-- Whenever the loop that it is the body of does. -/
  | body
  /-- When a branch takes it, and not the region `other`. -/
  | arm (other : Nat)
  /-- When one of `readers` first does, each of which needs all that it makes. -/
  | lazy (readers : List Nat)
deriving Inhabited

/-- What a block binds: an op, or what a lazy region makes. -/
private inductive Binding where
  | op (number : Nat) (node : Node)
  | lazy (region : Nat)

/-- What becomes a block. -/
private structure Region where
  role : Role
  /-- The region around it, and how many there are. -/
  outer : Nat
  depth : Nat
  /-- The number of the scope that it is in. -/
  scope : Nat
  /-- What it binds, in an order that it can be computed in. -/
  binds : List Binding := []
  /-- The ops among those that others read, if it is lazy, each with its number. -/
  makes : List (Nat × Node) := []
deriving Inhabited

private structure Layout where
  regions : Array Region := #[{ role := .program, outer := 0, depth := 0, scope := 0 }]
  /-- The regions that read each op. -/
  readers : Array (List Nat)
  /-- The region of the first arm of each op, with that of the other after it, or of its body. -/
  inner : Array Nat
  /-- The first of the lazy regions that a region binds for the same readers. -/
  lazies : Std.HashMap (Nat × List Nat) Nat := {}

/-- The innermost region around `a` and `b`. -/
private partial def Layout.around (layout : Layout) (a b : Nat) : Nat :=
  if a == b then a
  else if layout.regions[a]!.depth < layout.regions[b]!.depth then
    layout.around a layout.regions[b]!.outer
  else layout.around layout.regions[a]!.outer b

/-- The innermost region around `region` that is in `scope`. -/
private partial def Layout.outTo (layout : Layout) (scope region : Nat) : Nat :=
  let { outer, scope := found, .. } := layout.regions[region]!
  if found == scope || outer == region then region else layout.outTo scope outer

/-- `readers`, and all else that cannot run without one of them. -/
private partial def Layout.sureToRead (layout : Layout) (readers : List Nat) : List Nat :=
  let further := readers.flatMap fun reader =>
    let { role, outer, .. } := layout.regions[reader]!
    match role with
    | .program => []
    | .body => [outer]
    | .arm other => if readers.contains other then [outer] else []
    | .lazy readers => readers
  let all := (readers ++ further).eraseDups
  if all.length == readers.length then readers else layout.sureToRead all

/-- `regions` in order, but for the lazy ones, and those inside another. -/
private def Layout.outermost (layout : Layout) (regions : List Nat) : List Nat :=
  let eager := regions.filter fun region => !layout.regions[region]!.role matches .lazy _
  let outermost := eager.filter fun region =>
    eager.all fun other => region == other || layout.around region other != other
  outermost.mergeSort

/-- A new region, in `outer`, that reads `ops`. -/
private def Layout.enter
    (layout : Layout)
    (role : Role)
    (outer scope : Nat)
    (ops : List Nat)
  : Layout :=
  let region := layout.regions.size
  let depth := layout.regions[outer]!.depth + 1
  { layout with
    regions := layout.regions.push { role, outer, depth, scope }
    readers := ops.foldl (·.modify · (·.insert region)) layout.readers }

private def Layout.bind (layout : Layout) (region : Nat) (binding : Binding) : Layout :=
  { layout with
    regions := layout.regions.modify region fun found =>
      { found with binds := binding :: found.binds } }

/--
The lazy region of `outer` for an op that `readers` read, directly or by way of lazy regions, and
that `direct` read: one there for the same readers, if no lazy region before it is of `direct`.
-/
private def Layout.lazyFor (layout : Layout) (outer : Nat) (readers direct : List Nat)
  : Nat × Layout :=
  -- The last region that `outer` binds is the first to be made.
  let isBefore (region reader : Nat) : Bool :=
    let { role, outer := found, .. } := layout.regions[reader]!
    role matches .lazy _ && found == outer && region < reader
  match layout.lazies[(outer, readers)]?.filter fun region => !direct.any (isBefore region) with
  | some region => (region, layout)
  | none =>
    let region := layout.regions.size
    let layout := layout.enter (.lazy readers) outer layout.regions[outer]!.scope []
    (region, { layout.bind outer (.lazy region) with
      lazies := layout.lazies.insert (outer, readers) region })

/-- A literal is a constant, which nothing computes. -/
private def Op.isLiteral {Γ : Context} {outs : List Ty} : Op Term Terms Γ outs → Bool
  | .literal _ => true
  | _ => false

/-- `layout`, with a place for `node`, which every op that reads it has one before. -/
private def Layout.place (layout : Layout) (node : Node) (number : Nat) : Layout :=
  let direct := layout.readers[number]!
  let outer := layout.outTo node.home (direct.foldl layout.around (direct.headD 0))
  let readers := layout.sureToRead direct
  let (region, layout) :=
    if node.op.isLiteral || readers.contains outer then (outer, layout)
    else layout.lazyFor outer (layout.outermost readers) direct
  let layout := layout.bind region (.op number node)
  let isRead := direct.any fun reader => layout.around region reader != region
  let layout := { layout with
    regions := if !isRead then layout.regions else layout.regions.modify region fun found =>
      { found with makes := (number, node) :: found.makes }
    readers := node.reads.ops.foldl (·.modify · (·.insert region)) layout.readers
    inner := layout.inner.set! number layout.regions.size }
  let scope := layout.regions[region]!.scope
  match node.inner with
  | [body] => layout.enter .body region node.body body
  | [ifNonzero, ifZero] =>
    let first := layout.regions.size
    (layout.enter (.arm (first + 1)) region scope ifNonzero).enter (.arm first) region scope ifZero
  | _ => layout

/-- The layout of `graph`, where the program reads the ops `results`. -/
private def Graph.layout (graph : Graph) (results : List Nat) : Layout :=
  let count := graph.nodes.size
  let readers := results.foldl (·.modify · (·.insert 0)) (Array.replicate count [])
  graph.nodes.zipIdx.foldr (init := { readers, inner := Array.replicate count 0 })
    fun (node, number) layout => layout.place node number

--
-- Blocks
--

/--
What is bound where a block is being built, each by its level: how many binders are around the one
that binds it.
-/
private structure Bound where
  /-- By its number, each op that is bound, with how many tensors its binder has before its own. -/
  ops : Std.HashMap Nat (Nat × Nat) := {}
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

/-- `bound`, once a binder at `level` binds what `ops` make. -/
private def Bound.with (bound : Bound) (level : Nat) (ops : List (Nat × Node)) : Bound :=
  let (ops, _) := ops.foldl (init := (bound.ops, 0)) fun (ops, before) (number, node) =>
    (ops.insert number (level, before), before + node.outs.length)
  { bound with ops }

private def memberAt {α : Type} : (xs : List α) → (position : Nat) → Option ((x : α) × Member x xs)
  | [], _ => none
  | x :: _, 0 => some ⟨x, .head⟩
  | _ :: xs, position + 1 => (memberAt xs position).map fun ⟨x, member⟩ => ⟨x, .tail member⟩

/-- What `view` reads of the tensor at `position` of those that the binder at `level` binds. -/
private def varAt
    (Γ : Context)
    (level position : Nat)
    {d : DType}
    {raw shape : Shape}
    (view : View shape)
    (inRange : view.InRange raw)
  : Option (Var Γ (.tensor d shape)) := do
  let ⟨frame, binder⟩ ← memberAt Γ (Γ.length - 1 - level)
  let ⟨ty, out⟩ ← memberAt frame.tys position
  if same : ty = .tensor d raw then some (.read binder (same ▸ out) view inRange) else none

private def Graph.var
    (graph : Graph)
    (bound : Bound)
    (Δ : Context)
    {Γ : Context}
    {ty : Ty}
  : Term Γ ty → Option (Var Δ ty)
  | .var (.read binder out view inRange) => do
    varAt Δ (← bound.binders[binder.position]?) out.position view inRange
  | .read op index out view inRange => do
    let number ← graph.number? (bound.scopes.drop index.position) op
    let (level, before) ← bound.ops[number]?
    varAt Δ level (before + out.position) view inRange

/-- What a block makes, given what is bound at its end. -/
private abbrev Results (outs : List Ty) : Type :=
  Bound → (Δ : Context) → Option (HList (Var Δ) outs)

private def Graph.results
    (graph : Graph)
    {Γ : Context}
    {outs : List Ty}
    (terms : Terms Γ outs)
  : Results outs :=
  fun bound Δ => terms.toHList.mapM (graph.var bound Δ)

/-- All that each of `ops` makes. -/
private def Graph.resultsOf (graph : Graph)
  : (ops : List (Nat × Node)) → Results (ops.flatMap (·.2.outs))
  | [], _, _ => some .nil
  | (_, node) :: rest, bound, Δ => do
    let made ← node.op.results.mapM (graph.var (bound.for node) Δ)
    return made.append (← graph.resultsOf rest bound Δ)

mutual
  /-- A block in the scope `Δ`, which binds `binds`, and makes `results`. -/
  private partial def Graph.block
      (graph : Graph)
      (layout : Layout)
      (binds : List Binding)
      (bound : Bound)
      (Δ : Context)
      {outs : List Ty}
      (results : Results outs)
    : Option (Block Δ outs) :=
    match binds with
    | [] => return .return (.ofHList (← results bound Δ))
    | .op number node :: rest => do
      let op ← graph.op layout layout.inner[number]! (bound.for node) Δ node
      let bound := bound.with Δ.length [(number, node)]
      return .let_ op (← graph.block layout rest bound ({ tys := node.outs } :: Δ) results)
    | .lazy region :: rest => do
      let { binds, makes, .. } := layout.regions[region]!
      let value ← graph.block layout binds bound Δ (graph.resultsOf makes)
      let bound := bound.with Δ.length makes
      return .lazy value (← graph.block layout rest bound ({ tys := _ } :: Δ) results)

  /-- `node`, whose arms or whose body are from the region `inner` on, in the scope `Δ`. -/
  private partial def Graph.op
      (graph : Graph)
      (layout : Layout)
      (inner : Nat)
      (bound : Bound)
      (Δ : Context)
      (node : Node)
    : Option (Op Var Block Δ node.outs) :=
    let block {Γ : Context} {outs : List Ty} (region : Nat) (bound : Bound) (Δ : Context)
        (terms : Terms Γ outs) : Option (Block Δ outs) :=
      graph.block layout layout.regions[region]!.binds bound Δ (graph.results terms)
    match node.op with
    | .branch flag ifNonzero ifZero =>
      return .branch (← graph.var bound Δ flag) (← block inner bound Δ ifNonzero)
        (← block (inner + 1) bound Δ ifZero)
    | op => op.mapM (graph.var bound Δ) (fun _ => none) fun _ init body => do
      let inside := { bound with
        binders := Δ.length :: bound.binders, scopes := node.body :: bound.scopes }
      if loops : Δ.loops then
        return .loop loops (← init.mapM (graph.var bound Δ)) (← block inner inside (_ :: Δ) body)
      else none
end

/-- The graph of what `results` need. It is `none` only if this pass is wrong. -/
def Terms.block {frame : Frame} {outs : List Ty} (results : Terms [frame] outs)
  : Option (Block [frame] outs) :=
  let results := ShareCommon.shareCommon' results
  -- What reads no input is in the scope `[]`, and is computed with the rest.
  let (reads, graph) := (results.reads [0, 0]).run {}
  let layout := graph.layout reads.ops
  graph.block layout layout.regions[0]!.binds { binders := [0], scopes := [0, 0] } [frame]
    (graph.results results)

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

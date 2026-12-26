import Lean.Util.ShareCommon
import Std.Data.HashMap
import Std.Data.HashSet
import Glean.Basic

namespace Glean

universe u

/-!
From terms to a `Block`, in four steps:

- Each op gets a number, the same one wherever it is written with the same operands.
- What the results need is marked, which may be only some of what a branch or a loop makes.
- Each op that is needed gets a region: the innermost around all that reads it, but outside each
  loop whose state it does not read. If running that is not sure to need the op, it is lazy there,
  with whatever else the same readers need.
- The regions become blocks.

So an arm that is not taken computes nothing, and an op is computed once however often it is
written, but for loops, of which only some equal ones are found.
-/

--
-- The ops of a graph
--

/-- What holds a tensor: an op or a scope, by its number, and the place of the tensor in that. -/
private inductive Source where
  | op (number place : Nat)
  | var (scope place : Nat)
deriving BEq, Hashable

/-- A term, whatever scope it is written in. -/
private structure Operand (ty : Ty) where
  source : Source
  {raw : Shape}
  view : View ty.shape
  inRange : view.InRange raw

private instance {ty : Ty} : Inhabited (Operand ty) :=
  ⟨{ source := .op 0 0, view := .id _, inRange := .id _ }⟩

private abbrev AnyOperand : Type :=
  (ty : Ty) × Operand ty

/-- An op, whatever scope it is written in, with what its arms or its body make. -/
private abbrev AnyOp : List Ty → Type :=
  Op (fun _ => Operand) (fun _ => HList Operand) []

/--
What `op` needs to make the tensors at `places` of all that it can make: its operands, and what each
of its arms makes, or its body.
-/
private def Op.needs {outs : List Ty} (op : AnyOp outs) (places : List Nat)
  : List AnyOperand × List (List AnyOperand) :=
  let those {tys : List Ty} (all : HList Operand tys) : List AnyOperand :=
    let all := (all.toList (Sigma.mk _)).toArray
    places.filterMap (all[·]?)
  match op with
  | .branch flag ifNonzero ifZero => ([⟨_, flag⟩], [those ifNonzero, those ifZero])
  | .loop _ init body =>
    let (flag, next) := body.uncons
    (those init.toHList, [⟨_, flag⟩ :: those next])
  | op => (op.operands, [])

/-- An op, whose number in the graph is above those of the ops that it reads. -/
private structure Node where
  {outs : List Ty}
  op : AnyOp outs
  /-- The number of the scope of its body, if it is a loop. -/
  body : Nat

private structure Graph where
  nodes : Array Node := #[]
  /-- The number of each op, by the scope that it is written in and its address. -/
  written : Std.HashMap (Nat × USize) Nat := {}
  /-- The number of each op, by its address in `shared`. -/
  numbers : Std.HashMap USize Nat := {}
  /-- What makes equal ones of the ops in `nodes` one object. -/
  shared : ShareCommon.State.{0} Lean.ShareCommon.objectFactory := default
  /-- For each scope, the number of the loop whose body it is. The program is the first. -/
  loops : Array Nat := #[0]

/-- Where `x` is in memory. -/
@[implemented_by ptrAddrUnsafe]
private opaque address {α : Type u} (x : @& α) : USize

private abbrev Walk := StateM Graph

mutual
  /-- `t`, which is written in the first of `scopes`, the others being those around it. -/
  private partial def Term.operand {Γ : Context} {ty : Ty} (scopes : List Nat)
    : Term Γ ty → Walk (Operand ty)
    | .var (.read binder out view inRange) =>
      return { source := .var (scopes.getD binder.position 0) out.position, view, inRange }
    | .read op index out view inRange => do
      let number ← op.number (scopes.drop index.position)
      return { source := .op number out.position, view, inRange }

  private partial def Op.number
      {Γ : Context}
      {outs : List Ty}
      (scopes : List Nat)
      (op : Op Term Terms Γ outs)
    : Walk Nat := do
    let key := (scopes.headD 0, address op)
    if let some number := (← get).written[key]? then
      return number
    let body ← modifyGet fun graph => (graph.loops.size, { graph with loops := graph.loops.push 0 })
    let op : AnyOp outs ← op.mapM (·.operand scopes) (·.toHList.mapM (·.operand scopes))
      fun _ init step => do
        let step ← step.toHList.mapM (·.operand (body :: scopes))
        return .loop rfl (← init.mapM (·.operand scopes)) step
    modifyGet fun { nodes, written, numbers, shared, loops } =>
      let (op, shared) := shared.shareCommon op
      match numbers[address op]? with
      | some number =>
        (number, { nodes, written := written.insert key number, numbers, shared, loops })
      | none =>
        let number := nodes.size
        (number, {
          nodes := nodes.push { op, body }
          written := written.insert key number
          numbers := numbers.insert (address op) number
          shared
          loops := loops.set! body number })
end

/-- `marked`, with `sources` and all that it takes to make them. -/
private partial def Graph.mark (graph : Graph) (marked : Std.HashSet Source)
  : (sources : List Source) → Std.HashSet Source
  | [] => marked
  | source :: rest =>
    if marked.contains source then graph.mark marked rest else
    let needed : List Source := match source with
      | .var 0 _ => []
      -- What an iteration reads of the state, the one before makes.
      | .var scope place => [.op graph.loops[scope]! place]
      | .op number place => match graph.nodes[number]? with
        | none => []
        | some node =>
          let (operands, inner) := node.op.needs [place]
          (operands ++ inner.flatten).map (·.2.source)
    graph.mark (marked.insert source) (needed ++ rest)

/-- The places of what is `marked` among all that the op `number` makes. -/
private def Node.places (node : Node) (marked : Std.HashSet Source) (number : Nat) : List Nat :=
  (List.range node.outs.length).filter fun place => marked.contains (.op number place)

/-- For each op, the scopes that it reads, if only by way of others, to make what is `marked`. -/
private def Graph.scopes (graph : Graph) (marked : Std.HashSet Source) : Array (List Nat) :=
  graph.nodes.zipIdx.foldl (init := #[]) fun scopes (node, number) =>
    let (operands, inner) := node.op.needs (node.places marked number)
    let read := (operands ++ inner.flatten).foldl (init := []) fun read ⟨_, operand⟩ =>
      read.union <| match operand.source with
        | .var scope _ => [scope]
        | .op number _ => scopes[number]!
    scopes.push (read.erase node.body)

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

/-- What a region binds. -/
private inductive Binding where
  /-- What the op `number` makes at `places`. The regions of its arms or of its body are `inner`. -/
  | op (number : Nat) (places inner : List Nat)
  /-- What a lazy region makes. -/
  | lazy (region : Nat)

/-- What becomes a block. -/
private structure Region where
  role : Role
  /-- The regions around it, the innermost first. -/
  around : List Nat
  /-- The number of the scope that it is in. -/
  scope : Nat
  /-- In an order that they can be computed in. -/
  binds : List Binding := []
  /-- What it makes, or if it is lazy, what others read of that. -/
  makes : List AnyOperand
deriving Inhabited

private structure Layout where
  regions : Array Region := #[]
  /-- The regions that read each tensor. -/
  readers : Std.HashMap Source (List Nat) := {}
  /-- The first of the lazy regions that a region binds for the same readers. -/
  lazies : Std.HashMap (Nat × List Nat) Nat := {}

/-- `region`, and those around it, the innermost first. -/
private def Layout.outwards (layout : Layout) (region : Nat) : List Nat :=
  region :: layout.regions[region]!.around

/-- The innermost region around `a` and `b`. -/
private def Layout.around (layout : Layout) (a b : Nat) : Nat :=
  let (a, b) := (layout.outwards a, layout.outwards b)
  let (a, b) := (a.drop (a.length - b.length), b.drop (b.length - a.length))
  ((a.zip b).find? fun (a, b) => a == b).elim 0 (·.1)

/-- `sure`, with `readers` and all else that cannot run without one of them. -/
private partial def Layout.sureToRead (layout : Layout) (sure : Std.HashSet Nat)
  : (readers : List Nat) → Std.HashSet Nat
  | [] => sure
  | reader :: rest =>
    if sure.contains reader then layout.sureToRead sure rest else
    let { role, around, .. } := layout.regions[reader]!
    let further := match role with
      | .program => []
      | .body => around.take 1
      | .arm other => if sure.contains other then around.take 1 else []
      | .lazy readers => readers
    layout.sureToRead (sure.insert reader) (further ++ rest)

/-- `regions` in order, but for the lazy ones, and those inside another. -/
private def Layout.outermost (layout : Layout) (regions : Std.HashSet Nat) : List Nat :=
  let outermost := regions.toList.filter fun region =>
    let { role, around, .. } := layout.regions[region]!
    !(role matches .lazy _ || around.any regions.contains)
  outermost.mergeSort

/-- `layout`, where `region` reads `operands`. -/
private def Layout.read (layout : Layout) (region : Nat) (operands : List AnyOperand) : Layout :=
  { layout with
    readers := operands.foldl (init := layout.readers) fun readers ⟨_, operand⟩ =>
      readers.alter operand.source fun found => some ((found.getD []).insert region) }

/-- A new region in `outer`, which makes `makes`. -/
private def Layout.enter
    (layout : Layout)
    (role : Role)
    (outer scope : Nat)
    (makes : List AnyOperand)
  : Layout :=
  let region := layout.regions.size
  let around := (layout.regions[outer]?.map (outer :: ·.around)).getD []
  { layout with regions := layout.regions.push { role, around, scope, makes } }.read region makes

/--
The lazy region of `outer` for what the regions of `sure` read: one there for the same, but for the
lazy ones, if none of those is before it.
-/
private def Layout.lazyFor (layout : Layout) (outer : Nat) (sure : Std.HashSet Nat)
  : Nat × Layout :=
  let readers := layout.outermost sure
  -- The last region that `outer` binds is the first to be made.
  let isBefore (region reader : Nat) : Bool :=
    let { role, around, .. } := layout.regions[reader]!
    role matches .lazy _ && around.head? == some outer && region < reader
  match layout.lazies[(outer, readers)]?.filter fun region => !sure.any (isBefore region) with
  | some region => (region, layout)
  | none =>
    let region := layout.regions.size
    let { regions, readers := read, lazies } :=
      layout.enter (.lazy readers) outer layout.regions[outer]!.scope []
    -- The ops in front, which read nothing lazy, stay together, so that they can be one kernel.
    let regions := regions.modify outer fun found =>
      let (front, rest) := found.binds.span (· matches .op _ _ [])
      { found with binds := front ++ .lazy region :: rest }
    (region, { regions, readers := read, lazies := lazies.insert (outer, readers) region })

/-- A literal is a constant, which nothing computes. -/
private def Op.isLiteral {outs : List Ty} : AnyOp outs → Bool
  | .literal _ => true
  | _ => false

/--
The region in the scope `home` that computes `node`, which `readers` read: one that they are in, or
a lazy one.
-/
private def Layout.regionFor (layout : Layout) (node : Node) (home : Nat) (readers : List Nat)
  : Nat × Layout :=
  let around := layout.outwards (readers.foldl layout.around (readers.headD 0))
  let outer := (around.find? (layout.regions[·]!.scope == home)).getD 0
  let sure := layout.sureToRead {} readers
  if node.op.isLiteral || sure.contains outer then (outer, layout) else layout.lazyFor outer sure

/-- `layout`, with a region for `node` in the scope `home`, which all that reads it has. -/
private def Layout.place
    (marked : Std.HashSet Source)
    (layout : Layout)
    (node : Node)
    (home number : Nat)
  : Layout :=
  let places := node.places marked number
  if places.isEmpty then layout else
  let read := places.map fun place => (place, layout.readers.getD (.op number place) [])
  let (region, layout) := layout.regionFor node home (read.flatMap (·.2))
  let makes : List AnyOperand := read.filterMap fun (place, readers) => do
    guard (readers.any fun reader => layout.around region reader != region)
    return ⟨← node.outs[place]?,
      { source := .op number place, view := .id _, inRange := .id _ }⟩
  let (operands, inner) := node.op.needs places
  let first := layout.regions.size
  let binding := .op number places (List.range' first inner.length)
  let layout := { layout with
    regions := layout.regions.modify region fun found =>
      { found with binds := binding :: found.binds, makes := makes ++ found.makes } }.read region
    operands
  let scope := layout.regions[region]!.scope
  match inner with
  | [body] => layout.enter .body region node.body body
  | [ifNonzero, ifZero] =>
    (layout.enter (.arm (first + 1)) region scope ifNonzero).enter (.arm first) region scope ifZero
  | _ => layout

/-- The layout of `graph`, where the program makes `results`. -/
private def Graph.layout (graph : Graph) (results : List AnyOperand) : Layout :=
  let marked := graph.mark {} (results.map (·.2.source))
  -- The number of a scope is above those of the ones around it.
  let homes := (graph.scopes marked).map (·.foldl max 0)
  (graph.nodes.zip homes).zipIdx.foldr (init := ({} : Layout).enter .program 0 0 results)
    fun ((node, home), number) layout => layout.place marked node home number

--
-- Blocks
--

/-- Where each tensor in scope is: how many binders are around its own, and its place in that. -/
private abbrev Bound := Std.HashMap Source (Nat × Nat)

private def Bound.with (bound : Bound) (level : Nat) (sources : List Source) : Bound :=
  sources.zipIdx.foldl (init := bound) fun bound (source, place) =>
    bound.insert source (level, place)

private def memberAt {α : Type} : (xs : List α) → (position : Nat) → Option ((x : α) × Member x xs)
  | [], _ => none
  | x :: _, 0 => some ⟨x, .head⟩
  | _ :: xs, position + 1 => (memberAt xs position).map fun ⟨x, member⟩ => ⟨x, .tail member⟩

private def Bound.var (bound : Bound) (Δ : Context) {ty : Ty} (operand : Operand ty)
  : Option (Var Δ ty) := do
  let (level, place) ← bound[operand.source]?
  let ⟨frame, binder⟩ ← memberAt Δ (Δ.length - 1 - level)
  let ⟨held, out⟩ ← memberAt frame.tys place
  if same : held = .tensor ty.dtype operand.raw then
    some (.read binder (same ▸ out) operand.view operand.inRange)
  else none

private def Bound.vars (bound : Bound) (Δ : Context)
  : (operands : List AnyOperand) → Option (Vars Δ (operands.map (·.1)))
  | [] => some .nil
  | ⟨_, operand⟩ :: rest => return .cons (← bound.var Δ operand) (← bound.vars Δ rest)

mutual
  /-- A block in the scope `Δ`, which binds `binds` and makes `makes`. -/
  private partial def Graph.block
      (graph : Graph)
      (layout : Layout)
      (bound : Bound)
      (Δ : Context)
      (makes : List AnyOperand)
    : (binds : List Binding) → Option (Block Δ (makes.map (·.1)))
    | [] => return .return (← bound.vars Δ makes)
    | .op number places inner :: rest => do
      let ⟨made, op⟩ ← graph.op layout bound Δ number places inner
      let bound := bound.with Δ.length (places.map (.op number))
      return .let_ op (← graph.block layout bound ({ tys := made } :: Δ) makes rest)
    | .lazy region :: rest => do
      let { binds, makes := made, .. } := layout.regions[region]!
      let value ← graph.block layout bound Δ made binds
      let bound := bound.with Δ.length (made.map (·.2.source))
      return .lazy value (← graph.block layout bound ({ tys := made.map (·.1) } :: Δ) makes rest)

  /-- What the op `number` makes at `places`, in the scope `Δ`. -/
  private partial def Graph.op
      (graph : Graph)
      (layout : Layout)
      (bound : Bound)
      (Δ : Context)
      (number : Nat)
      (places inner : List Nat)
    : Option ((made : List Ty) × Op Var Block Δ made) := do
    let { op, body, .. } ← graph.nodes[number]?
    let block (bound : Bound) (Δ : Context) (region : Nat)
      : Option ((made : List Ty) × Block Δ made) := do
      let { binds, makes, .. } := layout.regions[region]!
      return ⟨_, ← graph.block layout bound Δ makes binds⟩
    let (operands, _) := op.needs places
    match op, inner with
    | .branch flag _ _, [ifNonzero, ifZero] => do
      let ⟨made, ifNonzero⟩ ← block bound Δ ifNonzero
      let ⟨other, ifZero⟩ ← block bound Δ ifZero
      if same : other = made then
        return ⟨made, .branch (← bound.var Δ flag) ifNonzero (same ▸ ifZero)⟩
      else none
    | .loop .., [step] => do
      let state := operands.map (·.1)
      let inside := bound.with Δ.length (places.map (.var body))
      let ⟨made, step⟩ ← block inside ({ tys := state } :: Δ) step
      if same : Δ.loops ∧ made = .tensor .i32 #[] :: state then
        return ⟨state, .loop same.1 (← bound.vars Δ operands) (same.2 ▸ step)⟩
      else none
    | op, _ => return ⟨_, ← op.mapM (bound.var Δ) (fun _ => none) (fun _ _ _ => none)⟩
end

/-- The graph of what `results` need. It is `none` only if this pass is wrong. -/
def Terms.block {frame : Frame} {outs : List Ty} (results : Terms [frame] outs)
  : Option (Block [frame] outs) := do
  -- Loops that are equal in one scope are one object then.
  let results := ShareCommon.shareCommon' results
  -- What reads no input is in the scope `[]`, and is computed with the rest.
  let walk : Walk (HList Operand outs) := results.toHList.mapM (·.operand [0, 0])
  let (results, graph) := walk.run {}
  let results := results.toList (Sigma.mk _)
  let layout := graph.layout results
  let inputs := Bound.with {} 0 ((List.range frame.tys.length).map (.var 0))
  let block ← graph.block layout inputs [frame] results layout.regions[0]!.binds
  if same : results.map (·.1) = outs then some (same ▸ block) else none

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

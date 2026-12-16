import Glean.Tensor.Backend
import Glean.Tensor.Dense

namespace Glean.Tensor

--
-- Graph
--

abbrev NodeId := Nat

/-- The buffer that node `id` of a graph over inputs `In` writes. -/
structure Sym (In : Shape → Type) (DType : Type) (shape : Shape) where
  id : NodeId

/-- A graph input, or a primitive whose operands view earlier nodes. -/
inductive Node (In : Shape → Type) (DType : Type) : Shape → Type where
  | input {shape : Shape} (name : In shape) : Node In DType shape
  | prim {shape : Shape} (p : Prim DType (Sym In DType) shape) : Node In DType shape

/-- Nodes in the order they were built, so every operand views an earlier node. -/
structure Graph (In : Shape → Type) (DType : Type) where
  nodes : Array ((shape : Shape) × Node In DType shape)

/-- Appends nodes to a graph; a pass that can fail throws in `Except String`. -/
abbrev Build (In : Shape → Type) (DType : Type) :=
  StateT (Graph In DType) (Except String)

private def emit
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (node : Node In DType shape)
  : Build In DType (Sym In DType shape) :=
  modifyGet fun graph => (⟨graph.nodes.size⟩, { nodes := graph.nodes.push ⟨shape, node⟩ })

def Graph.input
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (name : In shape)
  : Build In DType (Sym In DType shape) :=
  emit (.input name)

/-- Lazy evaluation: each primitive appends a node, to run later in any backend. -/
instance {In : Shape → Type} {DType : Type} : Backend (Sym In DType) DType where
  Run := Build In DType
  prim p := emit (.prim p)

--
-- Replay
--

/-- The buffer of every replayed node, by node id. -/
abbrev Buffers (S : Shape → Type) := Array (Option ((shape : Shape) × S shape))

def Buffers.read
    {S : Shape → Type}
    {DType : Type}
    [Backend S DType]
    {In : Shape → Type}
    {shape : Shape}
    (buffers : Buffers S)
    (sym : Sym In DType shape)
  : Backend.Run S (S shape) :=
  match buffers[sym.id]? with
  | some (some ⟨bufferShape, buffer⟩) =>
    if h : bufferShape = shape then pure (h ▸ buffer)
    else throw s!"node {sym.id} has shape {bufferShape}, not {shape}"
  | _ => throw s!"node {sym.id} was not replayed"

/-- Which nodes `roots` depend on, marked in one sweep down from the last node. -/
private def demanded
    {In : Shape → Type}
    {DType : Type}
    (graph : Graph In DType)
    (roots : List NodeId)
  : Array Bool :=
  let mark (marked : Array Bool) (id : NodeId) := marked.set! id true
  let marked := roots.foldl mark (Array.replicate graph.nodes.size false)
  graph.nodes.zipIdx.foldr (init := marked) fun (⟨_, node⟩, id) marked =>
    match node with
    | .input _ => marked
    | .prim p => if marked[id]! then (p.operands (·.id)).foldl mark marked else marked

/-- Run, in one sweep, each node that `roots` depend on, as primitives of backend `S`. -/
def Graph.replay
    {S : Shape → Type}
    {DType : Type}
    [Backend S DType]
    {In : Shape → Type}
    (graph : Graph In DType)
    (inputs : {shape : Shape} → In shape → S shape)
    (roots : List NodeId)
  : Backend.Run S (Buffers S) :=
  let demand := demanded graph roots
  graph.nodes.foldlM (init := #[]) fun buffers ⟨shape, node⟩ =>
    if demand[buffers.size]! then do
      let buffer ← match node with
        | .input name => pure (inputs name)
        | .prim p => do Backend.prim (← p.mapM buffers.read)
      pure (buffers.push (some ⟨shape, buffer⟩))
    else
      pure (buffers.push none)

--
-- Checks
--

private def reluBias
    {S : Shape → Type}
    [Backend S Int]
    (x : Tensor S #[2, 2])
    (b : Tensor S #[2])
  : Backend.Run S (Tensor S #[2, 2]) := do
  let b : Tensor S #[2, 2] := b.broadcast #[2]
  (← x + b).relu

/-- Reducing `max` over an empty axis fails, but only if something demands it. -/
private def failingMax
    {S : Shape → Type}
    [Backend S Int]
  : Backend.Run S (Tensor S (Shape.eraseAxis #[0] 0)) := do
  let empty : Tensor S #[0] ← Tensor.literal ⟨#[], rfl⟩
  empty.reduce .max 0

private inductive ReluBiasInput : Shape → Type where
  | x : ReluBiasInput #[2, 2]
  | b : ReluBiasInput #[2]

private def reluBiasEnv : {shape : Shape} → ReluBiasInput shape → Value Int shape
  | _, .x => ⟨#[1, -3, 2, 0], rfl⟩
  | _, .b => ⟨#[-1, 2], rfl⟩

private abbrev ReluBiasSym := Sym ReluBiasInput Int

/-- Trace `build`, then replay what its output needs on the eager backend. -/
private def replayArray
    {shape : Shape}
    (build : Build ReluBiasInput Int (Tensor ReluBiasSym shape))
  : Option (Array Int) :=
  let result : Except String (Array Int) := do
    let (out, graph) ← build.run { nodes := #[] }
    let buffers ← graph.replay reluBiasEnv [out.storage.id]
    let buffer ← buffers.read out.storage
    pure (out.withStorage buffer).value.toArray
  result.toOption

private def tracedReluBias : Build ReluBiasInput Int (Tensor ReluBiasSym #[2, 2]) := do
  reluBias (.ofStorage (← Graph.input .x)) (.ofStorage (← Graph.input .b))

#guard replayArray tracedReluBias == some #[0, 0, 1, 2]
#guard replayArray (failingMax (S := ReluBiasSym)) == none
#guard replayArray (do let _ ← failingMax (S := ReluBiasSym); tracedReluBias) ==
  some #[0, 0, 1, 2]

end Glean.Tensor

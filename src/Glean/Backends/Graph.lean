import Glean.Tensor.Backend

namespace Glean.Backends

open Glean.Tensor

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
instance {In : Shape → Type} {DType : Type} : Backend (Sym In DType) DType (Except String) where
  State := Graph In DType
  prim p := emit (.prim p)

--
-- Replay
--

/-- The buffer of every replayed node, by node id. -/
abbrev Buffers (S : Shape → Type) := Array (Option ((shape : Shape) × S shape))

def Buffers.read
    {S : Shape → Type}
    {DType : Type}
    {M : Type → Type}
    [Backend S DType M]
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
    {M : Type → Type}
    [Backend S DType M]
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

end Glean.Backends

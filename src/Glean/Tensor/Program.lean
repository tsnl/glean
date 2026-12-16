import Glean.Tensor.Backend
import Glean.Tensor.Graph
import Glean.Tensor.Pytree

namespace Glean.Tensor

--
-- Program
--

/--
A function from the buffers of pytree `I` to the tensors of pytree `O`, traced once as a graph
and replayed on many inputs. Each leaf of `I` is one graph input, named by its position.
-/
structure Program (DType : Type) (I O : (Shape → Type) → Type) [Pytree I] where
  graph : Graph (Pytree.Pos I) DType
  outputs : O (Tensor (Sym (Pytree.Pos I) DType))

def Program.stage
    {DType : Type}
    {I O : (Shape → Type) → Type}
    [Pytree I]
    (f :
      I (Sym (Pytree.Pos I) DType) →
        Build (Pytree.Pos I) DType (O (Tensor (Sym (Pytree.Pos I) DType))))
  : Except String (Program DType I O) := do
  let build : Build (Pytree.Pos I) DType _ := do
    f (← Pytree.generateM fun _ pos => Graph.input pos)
  let (outputs, graph) ← build.run { nodes := #[] }
  pure { graph, outputs }

private def nodeIds
    {In : Shape → Type}
    {DType : Type}
    {O : (Shape → Type) → Type}
    [Pytree O]
    (tensors : O (Tensor (Sym In DType)))
  : List NodeId :=
  let collect : StateM (List NodeId) (O fun _ => Unit) :=
    Pytree.mapM (fun _ t => modify (t.storage.id :: ·)) tensors
  (Id.run (collect.run [])).2

/-- Replay on backend `S`: one sweep over the nodes the outputs need. -/
def Program.run
    {S : Shape → Type}
    {DType : Type}
    [Backend S DType]
    {I O : (Shape → Type) → Type}
    [Pytree I]
    [Pytree O]
    (program : Program DType I O)
    (inputs : I S)
  : Backend.Run S (O (Tensor S)) := do
  let buffers ← program.graph.replay (Pytree.get inputs) (nodeIds program.outputs)
  Pytree.mapM (fun _ t => t.withStorage <$> buffers.read t.storage) program.outputs

end Glean.Tensor

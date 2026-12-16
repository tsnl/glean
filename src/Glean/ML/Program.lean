import Glean.Tensor.Basic
import Glean.Tensor.Eval
import Glean.ML.Pytree

namespace Glean.ML.Program

open Glean.Tensor.Basic Glean.Tensor.Eval Glean.ML.Pytree

--
-- Program
--

/--
A function from pytree `I` to pytree `O`, staged once as a graph and run on many inputs. Each
leaf of `I` is one graph input, named by its position.
-/
structure Program
    (DType : Type)
    [Datatype DType]
    (I O : (Shape → Type) → Type)
    [Pytree I]
  where
  graph : Graph (Pytree.Pos I) DType
  outputs : O (Tensor DType)

def Program.stage
    {DType : Type}
    [Datatype DType]
    {I O : (Shape → Type) → Type}
    [Pytree I]
    (f : I (Tensor DType) → Build (Pytree.Pos I) DType (O (Tensor DType)))
  : Except String (Program DType I O) := do
  let build : Build (Pytree.Pos I) DType (O (Tensor DType)) := do
    f (← Pytree.generateM fun _ pos => emit (.input pos))
  let (outputs, graph) ← build.run { nodes := #[] }
  pure { graph, outputs }

private def nodeIds
    {DType : Type}
    {O : (Shape → Type) → Type}
    [Pytree O]
    (tensors : O (Tensor DType))
  : List NodeId :=
  let collect : StateM (List NodeId) (O fun _ => Unit) :=
    Pytree.mapM (fun _ t => modify (t.id :: ·)) tensors
  (Id.run (collect.run [])).2

/-- Run on the CPU evaluator: one sweep over the nodes the outputs need. -/
def Program.run
    {DType : Type}
    [Datatype DType]
    {I O : (Shape → Type) → Type}
    [Pytree I]
    [Pytree O]
    (program : Program DType I O)
    (inputs : I (Value DType))
  : Except String (O (Value DType)) := do
  let values ← eval program.graph (Pytree.get inputs) (nodeIds program.outputs)
  Pytree.mapM (fun _ t => values.read t) program.outputs

end Glean.ML.Program

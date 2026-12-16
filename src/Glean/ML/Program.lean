import Glean.Tensor.Basic
import Glean.Tensor.Eval
import Glean.ML.Pytree

namespace Glean.ML.Program

open Glean.Tensor.Basic Glean.Tensor.Eval Glean.ML.Pytree

--
-- Graph inputs
--

/-- The id of the graph input that stands at a leaf. -/
abbrev InputId (_ : Shape) := Nat

/-- Number every leaf of `P` as a graph input, from 0 in traversal order. -/
def numberInputs {P : (Shape → Type) → Type} [Pytree P] : P InputId :=
  let next : StateM Nat (P InputId) :=
    Pytree.generateM fun _ _ => modifyGet fun id => (id, id + 1)
  Id.run (next.run' 0)

def inputTensors
    {DType : Type}
    [Datatype DType]
    {P : (Shape → Type) → Type}
    [Pytree P]
    (ids : P InputId)
  : P (Tensor DType) :=
  Pytree.map (fun shape id => .input shape id) ids

private def bindInputs
    {DType : Type}
    [Datatype DType]
    {P : (Shape → Type) → Type}
    [Pytree P]
    (ids : P InputId)
    (values : P (Value DType))
  : Env DType :=
  let insert : StateM (Env DType) (P fun _ => Unit) :=
    Pytree.zipWithM (fun _ id value => modify (·.insert id value.toArray)) ids values
  (Id.run (insert.run ∅)).2

--
-- Program
--

/-- A function from pytree `I` to pytree `O`, staged once as a graph and run on many inputs. -/
structure Program (DType : Type) [Datatype DType] (I O : (Shape → Type) → Type) where
  inputIds : I InputId
  outputs : O (Tensor DType)

def Program.stage
    {DType : Type}
    [Datatype DType]
    {I O : (Shape → Type) → Type}
    [Pytree I]
    (f : I (Tensor DType) → O (Tensor DType))
  : Program DType I O :=
  let inputIds := numberInputs
  { inputIds, outputs := f (inputTensors inputIds) }

/-- Run on the CPU evaluator. Each output leaf is evaluated on its own. -/
def Program.run
    {DType : Type}
    [Datatype DType]
    {I O : (Shape → Type) → Type}
    [Pytree I]
    [Pytree O]
    (program : Program DType I O)
    (inputs : I (Value DType))
  : Except String (O (Value DType)) :=
  let env := bindInputs program.inputIds inputs
  Pytree.mapM (fun _ t => eval env t) program.outputs

end Glean.ML.Program

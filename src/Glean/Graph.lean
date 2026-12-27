import Lean.Util.ShareCommon
import Std.Data.HashMap
import Glean.Basic

namespace Glean

universe u

/-- Where `x` is in memory. -/
@[implemented_by ptrAddrUnsafe]
private opaque address {α : Type u} (x : @& α) : USize

/--
Some ops, each once and after all that it reads. A tensor holds the ops it is made of as a tree, in
which one that is read twice is there twice, so whatever goes through them goes through a graph.
-/
structure Graph where
  ops : Array AnyOp := #[]
  /-- The number of each of `ops`, by its address. -/
  private numbers : Std.HashMap USize Nat := {}

/--
The number of `op` in `graph`, which has it: this very one, and no copy. A function that takes an op
apart by a `match` may put a copy together where it names the op again.
-/
def Graph.number (graph : Graph) {d : DType} {shape : Shape} (op : Op d shape) : Nat :=
  graph.numbers[address op]?.getD (panic! "graph: an op is not in it")

private def Graph.push (graph : Graph) (op : AnyOp) : Graph where
  ops := graph.ops.push op
  numbers := graph.numbers.insert (address op.op) graph.ops.size

private def Graph.has (graph : Graph) (op : AnyOp) : Bool :=
  graph.numbers.contains (address op.op)

private partial def Graph.add (graph : Graph) (op : AnyOp) : Graph :=
  if graph.has op then graph else (op.op.reads.foldl Graph.add graph).push op

/--
The graph of `roots`, which goes no further back than `leaves`, with the ops of both as it has them:
those that are equal are one.
-/
def Graph.of (roots : List AnyOp) (leaves : List AnyOp := []) : Graph × List AnyOp × List AnyOp :=
  let (roots, leaves) := ShareCommon.shareCommon' (roots, leaves)
  let start := leaves.foldl (init := ({} : Graph)) fun graph leaf =>
    if graph.has leaf then graph else graph.push leaf
  (roots.foldl Graph.add start, roots, leaves)

end Glean

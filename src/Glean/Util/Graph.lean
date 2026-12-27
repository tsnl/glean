import Lean.Util.ShareCommon
import Std.Data.HashMap
import Glean.Core

namespace Glean

universe u

/-- Where `x` is in memory. -/
@[implemented_by ptrAddrUnsafe]
private opaque address {α : Type u} (x : @& α) : USize

/--
Some `Fn`s, each once and after all that it reads. A tensor holds what it is made of as a tree, in
which one that is read twice is there twice, so whatever goes through a program goes through a
graph.
-/
structure Graph where
  fns : Array AnyFn := #[]
  /-- The number of each of `fns`, by its address. -/
  private numbers : Std.HashMap USize Nat := {}

/--
The number of `fn` in `graph`, which has it: this very one, and no copy. Code that takes a `Fn`
apart by a `match` may put a copy together where it names it again.
-/
def Graph.number (graph : Graph) {d : DType} {shape : Shape} (fn : Fn d shape) : Nat :=
  graph.numbers[address fn]?.getD (panic! "graph: a function is not in it")

private def Graph.push (graph : Graph) (fn : AnyFn) : Graph :=
  -- Asked for before the push, which would copy an array that is still needed.
  let number := graph.fns.size
  { fns := graph.fns.push fn, numbers := graph.numbers.insert (address fn.fn) number }

private def Graph.has (graph : Graph) (fn : AnyFn) : Bool :=
  graph.numbers.contains (address fn.fn)

private partial def Graph.add (graph : Graph) (fn : AnyFn) : Graph :=
  if graph.has fn then graph else (fn.fn.reads.foldl Graph.add graph).push fn

/--
The graph of `roots`, which goes no further back than `leaves`, with both as it has them: those that
are equal are one.
-/
def Graph.of (roots : List AnyFn) (leaves : List AnyFn := []) : Graph × List AnyFn × List AnyFn :=
  let (roots, leaves) := ShareCommon.shareCommon' (roots, leaves)
  let start := leaves.foldl (init := ({} : Graph)) fun graph leaf =>
    if graph.has leaf then graph else graph.push leaf
  (roots.foldl Graph.add start, roots, leaves)

end Glean

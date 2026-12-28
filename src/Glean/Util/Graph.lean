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
  /-- The number of each `Fn` that the graph was made of, by its address. -/
  private numbers : Std.HashMap USize Nat := {}

/--
The number of `fn` in `graph`, which was made of it: this very one, and no copy. Code that takes a
`Fn` apart by a `match` may put a copy together where it names it again.
-/
def Graph.number (graph : Graph) {d : DType} {shape : Shape} (fn : Fn d shape) : Nat :=
  graph.numbers[address fn]?.getD (panic! "graph: a function is not in it")

/--
A graph as it is made of some `Fn`s, each next to its copy among copies in which those that are
equal are one: `ofShared` has the number of each by the address of that copy.
-/
private structure Numbered where
  graph : Graph := {}
  ofShared : Std.HashMap USize Nat := {}

/-- `fn` under the number of `shared`, its copy: the next one, if that has none yet. -/
private def Numbered.push (numbered : Numbered) : AnyFn × AnyFn → Numbered
  | (fn, shared) =>
    let { graph := { fns, numbers }, ofShared } := numbered
    -- The size is asked for before the push, which would copy an array that is still needed.
    let number := ofShared[address shared.fn]?.getD fns.size
    let fns := if number < fns.size then fns else fns.push fn
    { graph := { fns, numbers := numbers.insert (address fn.fn) number }
      ofShared := ofShared.insert (address shared.fn) number }

/-- `fn` with its copy, after all that it reads if it is new. -/
private partial def Numbered.add (numbered : Numbered) (fn : AnyFn × AnyFn) : Numbered :=
  let known := numbered.ofShared.contains (address fn.2.fn)
  let reads := if known then [] else fn.1.fn.reads.zip fn.2.fn.reads
  (reads.foldl Numbered.add numbered).push fn

/--
The graph of `roots`, which goes no further back than `leaves`. `Fn`s that are equal are one in it:
the first that it comes to, whose number the others have too. Which are equal, copies say in which
they are one object. The graph has the `Fn`s themselves, since what is built on a copy keeps it: a
loop that takes a gradient at each step would keep a copy of all its steps so far at each.
-/
def Graph.of (roots : List AnyFn) (leaves : List AnyFn := []) : Graph :=
  let (sharedRoots, sharedLeaves) := ShareCommon.shareCommon' (roots, leaves)
  let start := (leaves.zip sharedLeaves).foldl Numbered.push {}
  ((roots.zip sharedRoots).foldl Numbered.add start).graph

end Glean

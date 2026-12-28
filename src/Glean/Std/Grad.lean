import Glean.Basic
import Glean.Util.Graph

namespace Glean.Std

/-!
How fast does a number `y` that a program computes change with each value on the way to it? Say that
`g` holds that for what a `Fn` makes. Each rule then says what `g` means for what the `Fn` reads.

For a map this is calculus, at every place by itself. For a remap that adds, look at one move. It
took a value from its source to its target, so the slope at its target is its part of the slope at
its source. The slopes make the same moves, the other way:

    out         = remap .add x source target
    slopes of x = remap .add g target source

Where many moves started at one place, many now end, and they add up. So the gradient of a broadcast
is a sum, that of a sum is a broadcast, that of a slice is a padding, that of a gather is a scatter,
and that of a transpose is the transpose back. None of these is a rule. (As a matrix, a remap that
adds has a row for each place of `out`, a column for each of `x`, and an entry that counts the moves
from the one to the other. To make them the other way is to transpose it.)

With another fold, the slope that a move takes back also gets a factor. For `mul` it is the product
of the other values that meet at its target. For `max` and `min` it is 0 if the value lost, and an
even share if it tied with others.

A scan made each element `y` into the next, `a * y + b`. So `y` gets the slope of the next times
`a`, on top of its own, and that is a scan too, the other way: with the same `a`, and `g` in place
of `b`. What it leaves at each place is the slope of the next element, which is what `b` gets there,
and `a` gets that times `y`.

Every rule answers in the rules, so a gradient is a program like any other, and has gradients of its
own.
-/

--
-- What a function gives those that it reads
--

/-- A gradient of what `fn` makes, or a part of it. -/
private structure Pulled where
  {d : DType}
  {shape : Shape}
  fn : Fn d shape
  gradient : Tensor d shape

/-- `gradient`, of `x`, as one of what the `Fn` that `x` reads makes. -/
private def pull {d : DType} {shape : Shape} (x gradient : Tensor d shape) : Pulled :=
  ⟨x.fn, gradient.scatterAdd x.view x.inRange⟩

/-- What the gradient `g` of `f` at each place of `xs` gives each of `xs`. -/
private def pullMap {d : DType} {shape : Shape} (g : Tensor d shape)
  : {args : List DType} → ScalarFn args d → TensorsOfShape args shape → List Pulled
  | _, .neg, .cons x .nil => [pull x (-g)]
  | _, .exp, .cons x .nil => [pull x (g * x.exp)]
  | _, .sqrt, .cons x .nil => [pull x (g / (x.sqrt + x.sqrt))]
  | _, .add, .cons x (.cons y .nil) => [pull x g, pull y g]
  | _, .sub, .cons x (.cons y .nil) => [pull x g, pull y (-g)]
  | _, .mul, .cons x (.cons y .nil) => [pull x (g * y), pull y (g * x)]
  | _, .div, .cons x (.cons y .nil) => [pull x (g / y), pull y (g * -(x / y) / y)]
  | _, .select, .cons mask (.cons x (.cons y .nil)) =>
    [pull x (mask.select g 0), pull y (mask.select 0 g)]
  -- A conversion between floats is the identity but for rounding; any other is flat.
  | _, .convert (source := source) .value d, .cons x .nil =>
    if source == d || source.isFloat && d.isFloat then [pull x (g.cast source)] else []
  | _, .const _, _ | _, .index, _ | _, .lt, _ | _, .convert .bits _, _ => []

/--
Whether each move of a remap starts and ends inside, and what it moves if so, or else 1. A move that
does not moves nothing, and is kept out of every division below, so that the slopes of these slopes
are numbers too.
-/
private def moves
    {d : DType}
    {held space : Shape}
    (x : Tensor d held)
    (source target : Tensor .i32 space)
    (shape : Shape)
  : Tensor .i32 space × Tensor d space :=
  let inside := (1 : Tensor .i32 held).gather source * (1 : Tensor .i32 shape).gather target
  (inside, inside.select (x.gather source) 1)

/--
What the gradient `g` of a remap by `max` or `min` gives each move to take back: those that the fold
picks for one place share its slope.
-/
private def pullPicked
    {d : DType}
    {held space shape : Shape}
    (f : Fold)
    (x : Tensor d held)
    (source target : Tensor .i32 space)
    (g : Tensor d shape)
  : Tensor d space :=
  let (inside, moved) := moves x source target shape
  let folded := (x.remap f source target shape).gather target
  let lost := if f == .max then moved.lt folded else folded.lt moved
  let picked : Tensor d space := inside.select (lost.select 0 1) 0
  picked * (g / (picked.scatter .add shape target).maximum 1).gather target

/--
What the gradient `g` of a remap by `mul` gives each move to take back: the slope at its target,
times the product of the others there. To divide the whole product by this one would fail at a 0, so
the zeros are apart: it is the product of the others that are not 0, times that of the others that
are. One other zero is the sum of them, which keeps its slope, and more come to 0, as their slopes
do. A move that ends outside takes back 0, the slope it gathers there, and what one that starts
outside takes back, the scatter by its source drops.
-/
private def pullProduct
    {d : DType}
    {held space shape : Shape}
    (x : Tensor d held)
    (source target : Tensor .i32 space)
    (g : Tensor d shape)
  : Tensor d space :=
  let (_, moved) := moves x source target shape
  let isZero := moved.equal 0
  let (zero, nonzero) := (isZero.select moved 0, isZero.select 1 moved)
  let otherZeros := (isZero.scatter .add shape target).gather target - isZero
  let otherZero := (zero.scatter .add shape target).gather target - zero
  let otherNonzeros := (nonzero.scatter .mul shape target).gather target / nonzero
  let ofOtherZeros := (otherZeros.equal 0).select 1 ((otherZeros.equal 1).select otherZero 0)
  g.gather target * otherNonzeros * ofOtherZeros

/-- What the gradient `g` of what `fn` makes gives each `Fn` that it reads. -/
private def pullback {d : DType} {shape : Shape} (fn : Fn d shape) (g : Tensor d shape)
  : List Pulled :=
  match fn, g with
  | .param _, _ => []
  | .map f xs, g => pullMap g f xs
  | .remap f x source target, g =>
    let back (each : Tensor d _) := each.scatter .add _ source
    [⟨x, match f with
      -- The same moves, the other way.
      | .add => g.remap .add target source _
      | .mul => back (pullProduct x.whole source target g)
      | .max | .min => back (pullPicked f x.whole source target g)⟩]
  | .scan a b axis backward _, g =>
    -- What the one that the walk made of each element gives it back: the same walk, the other way.
    let after := scan a g axis (DType.ofFloat 0) !backward
    [pull a (after * fn.whole), pull b after]

--
-- Reverse mode
--

/-- `pulled.gradient` as the type that its `Fn` has, which a table of them forgets. -/
private def Pulled.as (pulled : Pulled) (d : DType) (shape : Shape) : Tensor d shape :=
  if same : pulled.d = d ∧ pulled.shape = shape then same.1 ▸ same.2 ▸ pulled.gradient
  else panic! "grad: a gradient is not of the type of its function"

/-- The gradient of each `Fn` of a graph so far, by its number: none where it would be 0. -/
private abbrev Gradients := Array (Option Pulled)

private def Gradients.add (gradients : Gradients) (number : Nat) (pulled : Pulled) : Gradients :=
  gradients.modify number fun
    | none => some pulled
    | some sum => some { pulled with gradient := sum.as _ _ + pulled.gradient }

/--
`gradients` and what they give all that is read on the way to `leaves`, from the last `Fn` of
`graph` back. Nothing is given past a leaf.
-/
private def Gradients.pullAll (gradients : Gradients) (graph : Graph) (leaves : List Nat)
  : Gradients :=
  (List.range graph.fns.size).foldr (init := gradients) fun number gradients =>
    match graph.fns[number]!, gradients[number]! with
    | ⟨fn⟩, some pulled =>
      if leaves.contains number then gradients else
      (pullback fn (pulled.as _ _)).foldl (init := gradients) fun gradients pulled =>
        gradients.add (graph.number pulled.fn) pulled
    | _, none => gradients

/--
The gradient of `y` with respect to each leaf of `xs`: to what its `Fn` makes, read as the leaf
reads that, and 0 where `y` does not depend on it. It looks no further back than `xs`, so whatever
else `y` reads is a constant. Leaves that are equal are one tensor, and get one gradient.
-/
def _root_.Glean.Tensor.grad
    {d : DType}
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (y : Scalar d)
    (xs : P Tensor)
  : P Tensor :=
  let graph := Graph.of [⟨y.fn⟩] (PyTree.toList (fun _ _ x => ⟨x.fn⟩) xs)
  let leaves := PyTree.toList (fun _ _ x => graph.number x.fn) xs
  let none_ : Gradients := Array.replicate graph.fns.size none
  let start := none_.add (graph.number y.fn) (pull y 1)
  let gradients := start.pullAll graph leaves
  let ofLeaves : StateM (List Nat) (P Tensor) := PyTree.generateM fun d _ pos =>
    modifyGet fun leaves =>
      let x := PyTree.get xs pos
      let gradient := match gradients[leaves.headD 0]! with
        | some pulled => (pulled.as d x.raw).through x.view x.inRange
        | none => 0
      (gradient, leaves.tail)
  ofLeaves.run' leaves

end Glean.Std

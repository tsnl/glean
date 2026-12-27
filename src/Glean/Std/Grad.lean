import Glean.Basic
import Glean.Util.Graph

namespace Glean.Std

/-!
How fast does a number `y` that a program computes change with each value on the way to it? Say that
`g` holds that for what an op computes. Each rule then says what `g` means for what the op reads.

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
of the other values, worked out by a division, and so not for a value of 0. For `max` and `min` it
is 0 if the value lost, and an even share if it tied with others.

Every rule answers in maps and remaps, so a gradient is a program like any other, and has gradients
of its own.
-/

--
-- What an op gives those that it reads
--

/-- A gradient of what `op` computes, or a part of it. -/
private structure Pulled where
  {d : DType}
  {shape : Shape}
  op : Op d shape
  gradient : Tensor d shape

/-- `gradient`, of `x`, as one of what the op that `x` reads computes. -/
private def pull {d : DType} {shape : Shape} (x gradient : Tensor d shape) : Pulled :=
  ⟨x.op, gradient.scatterAdd x.view x.inRange⟩

/-- What the gradient `g` of `f` at each place of `xs` gives each of `xs`. -/
private def pullMap {d : DType} {shape : Shape} (g : Tensor d shape)
  : {args : List DType} → Fn args d → Operands args shape → List Pulled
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

/-- What the gradient `g` of what `op` computes gives each op that it reads. -/
private def pullback {d : DType} {shape : Shape} (op : Op d shape) (g : Tensor d shape)
  : List Pulled :=
  match op, g with
  | .param _, _ => []
  | .map f xs, g => pullMap g f xs
  -- The same remap, the other way.
  | .remap .add x source target, g => [⟨x, g.remap .add target source _⟩]
  | .remap (held := held) (shape := shape) f x source target, g =>
    -- Whether each move starts and ends inside. One that does not moves nothing.
    let inside := (1 : Tensor .i32 held).gather source * (1 : Tensor .i32 shape).gather target
    let read := inside.select (x.whole.gather source) 1
    let out := (x.whole.remap f source target shape).gather target
    -- Those that `max` or `min` picks for one place share its gradient.
    let share (others : Tensor .i32 _) :=
      let picked := inside.select (others.select 0 1) 0
      picked * (g / (picked.scatter .add shape target).maximum 1).gather target
    let each := match f with
      | .max => share (read.lt out)
      | .min => share (out.lt read)
      | _ => inside.select (g.gather target * out / read) 0
    [⟨x, each.scatter .add _ source⟩]

--
-- Reverse mode
--

/-- `pulled.gradient` as the type that its op has, which a table of them forgets. -/
private def Pulled.as (pulled : Pulled) (d : DType) (shape : Shape) : Tensor d shape :=
  if same : pulled.d = d ∧ pulled.shape = shape then same.1 ▸ same.2 ▸ pulled.gradient
  else panic! "grad: a gradient is not of the type of its op"

/-- The gradient of each op of a graph so far, by its number: none where it would be 0. -/
private abbrev Gradients := Array (Option Pulled)

private def Gradients.add (gradients : Gradients) (number : Nat) (pulled : Pulled) : Gradients :=
  gradients.modify number fun
    | none => some pulled
    | some sum => some { pulled with gradient := sum.as _ _ + pulled.gradient }

/-- For each op of `graph`, whether it is one of `leaves`, or reads one by way of others. -/
private def reach (graph : Graph) (leaves : List Nat) : Array Bool :=
  graph.ops.foldl (init := #[]) fun reaches ⟨op⟩ =>
    reaches.push (leaves.contains reaches.size ||
      op.reads.any fun read => reaches[graph.number read.op]!)

/--
The gradient of `y` with respect to each leaf of `xs`: to what its op computes, read as the leaf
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
  let (graph, roots, leaves) := Graph.of [⟨y.op⟩] (PyTree.toList (fun _ _ x => ⟨x.op⟩) xs)
  let leaves := leaves.map (graph.number ·.op)
  let reaches := reach graph leaves
  let start : Gradients := Array.replicate graph.ops.size none
  let start := roots.foldl (fun start root => start.add (graph.number root.op) (pull y 1)) start
  let gradients := (List.range graph.ops.size).foldr (init := start) fun number gradients =>
    match graph.ops[number]!, gradients[number]! with
    | ⟨op⟩, some pulled =>
      if leaves.contains number then gradients else
      (pullback op (pulled.as _ _)).foldl (init := gradients) fun gradients pulled =>
        let number := graph.number pulled.op
        if reaches[number]! then gradients.add number pulled else gradients
    | _, none => gradients
  let ofLeaves : StateM (List Nat) (P Tensor) := PyTree.generateM fun d _ pos =>
    modifyGet fun leaves =>
      let x := PyTree.get xs pos
      let gradient := match gradients[leaves.headD 0]! with
        | some pulled => (pulled.as d x.raw).through x.view x.inRange
        | none => 0
      (gradient, leaves.tail)
  ofLeaves.run' leaves

end Glean.Std

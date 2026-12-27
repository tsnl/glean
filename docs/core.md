# The core

What is the least that a language of tensor programs must have? This page works that out from what a tensor is, and finds three rules. The second part is about earlier work that found much of the same, and where Glean goes another way.

The definitions are in [`src/Glean/Core.lean`](../src/Glean/Core.lean).

## Three rules

### Values and places

A tensor has places, which its shape lists, and a value at each. A program makes tensors out of tensors. Follow a single value through one, and only two things ever happen to it: something is computed from it, or it goes somewhere else. The two are independent. Adding two numbers is the same wherever they are, and moving a number is the same whatever it is.

Circuits are made this way, of gates, which compute, and wires, which carry. A layer of gates that all compute one thing is the first rule, and a layer of wires is the second. The third is for what comes in from outside, since the first gates have to read something.

| Rule | Values | Places |
|---|---|---|
| `param` | from outside | from outside |
| `map` | new | the same |
| `remap` | the same | new |

### A layer of gates

A `map` computes a function `f` at every place, of the values that its operands have there:

```text
out[i] = f(a[i], b[i], ...)
```

How many operands there are is up to `f`: one for `exp`, two for `+`, three for the choice of one of two values by a mask. A function can also take no values. It then always gives the same one, so a constant needs no rule of its own. It is a map of nothing.

One more function takes no values. Every gate is somewhere, and `index` is the function that says where: how many places come before this one, in row-major order.

### A layer of wires

A wire has two ends. It starts at a place of the tensor that is read, and ends at a place of the tensor that is made. Give each wire a place too, in a shape of its own that we call the *space*. Then two tables over the space describe the whole layer: `source` says where each wire starts, and `target` where it ends.

```text
for each wire w:  x[source[w]]  goes to  out[target[w]]
```

That is a `remap`. Nothing limits how many wires a place has, and each case turns out to mean something.

- **Many wires start at one place.** Its value goes to all of their ends.
- **Many wires end at one place.** Their values have to become one, so a remap comes with a fold: `add`, `mul`, `max` or `min`. Wires have no order, so the fold cannot depend on one.
- **No wire ends at a place.** What is there is the fold of no values: 0 for `add`, 1 for `mul`, the least number there is for `max`, and the greatest for `min`.
- **A wire has an end outside its tensor.** It carries nothing.

### Places are values

`source` and `target` are tables of numbers, and a table of numbers is a tensor. So they are tensors like any other. `index` makes the first ones, and maps and remaps make others from those. There is no second language to describe places in. A remap does not ask whether its places were known when the program was written or came out of its data.

### Some layers of wires are free

Suppose that just one wire ends at each place, and that the places where they start follow a pattern: an offset, and a stride along each axis.

```text
source[i, j] = offset + i * strides[0] + j * strides[1]
```

Then nothing has to move. Whoever reads the result can read from there instead, since a processor has to work out an address anyway. Such a pattern is a `View`. Exchanging two strides is a transpose, a stride below 0 reads backwards, a larger offset or stride is a slice, and a stride of 0 repeats what is there along the whole axis. So what a program passes around is an op together with the view that it is read through, and that is what Glean calls a `Tensor`.

A view of `index` is a table of regular places, and that is how a remap gets them. In both of its tables, a stride of 0 means the most. In `source` it is *sharing*: every step along the axis reads the same value. In `target` it is *folding*: all that is along the axis goes to the same place.

### In Lean

With the implicit arguments left out:

```lean
inductive Operator : List DType → DType → Type where
  | const (value : d.Host) : Operator [] d
  | index : Operator [] .i32
  | exp : Operator [d] d
  | add : Operator [d, d] d
  | select : Operator [.i32, d, d] d
  ...

inductive Op : DType → Shape → Type where
  | param (number : Nat) : Op d shape
  | map (f : Operator args d) (xs : Operands args shape) : Op d shape
  | remap (f : ReduceOp) (x : Op d held) (source target : Tensor .i32 space) : Op d shape

inductive Tensor : DType → Shape → Type where
  | mk (op : Op d raw) (view : View shape) (inRange : view.InRange raw) : Tensor d shape
```

The types say what fits. An `Operator` lists the types of the values it takes, so a map has as many operands as it needs, all of one shape. The two tables of a remap have one space. A view comes with a proof that every address it reads is inside its op.

Nothing here has a name or a scope. A program is the tensors that it returns, and what they read, and what those read. Two ops that are equal are one op, wherever they were written.

### What needs no rule

| Operation | Where each wire starts | Where it ends |
|---|---|---|
| transpose, slice, reversal, broadcast | a view | its own place, so this is free |
| sum along an axis | its own place | a view with a stride of 0 along that axis |
| padding, spreading elements apart | its own place | a view with an offset or longer strides |
| gather, lookup in a table | where the data says | its own place |
| scatter, histogram | its own place | where the data says |

Longer operations are made of these. This is what Glean prints for the product of a 2 × 3 and a 3 × 4 matrix, where the brackets hold the offset and the strides of a view:

```text
%0 = param 0 :: f32[2, 3]
%1 = param 1 :: f32[3, 4]
%2 = mul %0[0; 3, 1, 0], %1[0; 0, 4, 1] :: f32[2, 3, 4]
%5 = remap(add) %2 over [2, 3, 4] from index to index[0; 4, 0, 1] :: f32[2, 4]
```

The multiplication reads the first matrix with a stride of 0 along the last axis, as all four columns of the result share each of its rows. The remap has a stride of 0 along the middle axis, so the three products along it add up in one place. Scans, sorts, convolutions and the layers of a neural network are ordinary Lean functions over the three rules, in `Glean.Std`.

Loops need no rule either, since Lean has them. A loop with a number of rounds that Lean knows builds each round into the program. One that the data ends is a loop on the host, around a program that does one round.

### Gradients

How fast does a number `y` that a program computes change with each value on the way to it? Say that `g` holds that for the tensor that an op makes. Each rule then has to say what `g` means for what the op read.

For a map this is calculus, at every place by itself. For a remap that adds, look at one wire. It took a value from its source to its target, so the slope at its target is its part of the slope at its source. The slopes go back along the same wires:

```text
out         = remap add x source target
slopes of x = remap add g target source
```

Where many wires started at one place, many now end, and they add up. So the gradient of a broadcast is a sum, that of a sum is a broadcast, that of a slice is a padding, that of a gather is a scatter, and that of a transpose is the transpose back. None of these is a rule. All of them are the line above. (As a matrix, a remap that adds has a row for each place of `out`, a column for each of `x`, and an entry that counts the wires between them. Exchanging the ends of the wires transposes it.)

With another fold, the slope that goes back along a wire also gets a factor. For `mul` it is the product of the other values, which Glean works out by a division, and so not for a value of 0. For `max` and `min` it is 0 if the value lost, and an even share if it tied with others.

Every rule answers in maps and remaps, so the gradient of a program is a program of the same kind. It can be compiled, printed and differentiated like any other. In Glean it is `y.grad xs`, with respect to any tensors `xs`, and all else that `y` reads is constant.

### What a compiler can see

- **Maps merge.** One thread computes a map of a map at its place, as one function, and looks nowhere else. So nothing between two maps needs memory. A value has to wait in a buffer only when something reads it at another place, and only a view or a remap does that.
- **A fold needs no atomics if its targets are a view.** The strides say which wires end at a place, so one thread can go over exactly those. Threads only have to fold into one place together if the targets are data. (Glean's lowering makes one exception so far, for a target with two axes that overlap, as those of a sliding window do. None of its own operations makes one.)
- **Strides show what is shared.** An axis with a stride of 0 in a source is one along which neighbouring threads can share a load, and one with a stride of 0 in the target is one along which a fold can be split. A [tiled matmul](tiled-matmul.html) follows from no more than that.

## Where it comes from

Much of this has been found before. Here is who found what, and where Glean differs.

### The paralation model

Gary Sabot's *The Paralation Model* (MIT Press, 1988) is the closest. It has one data structure, the field, and three operators. Fields that belong together have the same sites, and one of them is always an index field. *Elementwise evaluation* computes at every site of such fields at once. *Match* takes two fields of keys and makes a *mapping* between the sites that have equal ones. *Move* sends the values of a field along a mapping, with a function to combine those that meet and a default for a site that gets none. To sum a field is to move all of it to one site.

Elementwise evaluation is our map, and a move is our remap. The difference is what a mapping is. There, it is an object of its own kind, which match makes. Here, it is two tensors of places, so a program can compute them, a type can say that they fit, and exchanging them is the gradient.

### Loops written as maps between indices

Several systems describe a loop by what it reads and what it writes at each point of a space.

- **Σ-SPL** (Franchetti, Voronenko and Püschel, [Formal Loop Merging for Signal Transforms](https://www.spiral.net/doc/papers/Formal_Loop_Merging_pldi05.pdf), PLDI 2005) writes signal transforms with gather and scatter matrices, each given by an index mapping function. Merging two loops is composing their functions, and the gather and scatter matrix of one function are transposes, which is our gradient of a remap.
- **Polyhedral reductions** (Gautam and Rajopadhye, "Simplifying Reductions", POPL 2006, and [later work](https://arxiv.org/abs/2411.17498)) have a dependence function, which says what each point reads, and a projection function, which says where it accumulates. The directions that these ignore are the *reuse space* and the *accumulation space*. Our strides of 0 are those that lie along an axis.
- **Tile**, the language of [PlaidML](https://github.com/plaidml/plaidml/blob/master/docs/docs/edsl.md), splits a program into elementwise operations and *contractions*, which aggregate by a sum, a product, a maximum or a minimum everything that lands on one output.
- **`linalg.generic`**, of [MLIR](https://mlir.llvm.org/docs/Dialects/Linalg/), is one operation for any perfect nest of loops: a space, an affine map from it to each operand, and a body that computes at each point.

In all of these the maps are formulas, which the compiler reads. That is the main difference. Glean has formulas for the regular case alone, as views, and a tensor for any other, so one op covers both, and so does its gradient. MLIR's own documentation notes that its maps could even be evaluated dynamically. A tensor of places is just that.

The other difference is that a contraction or a `linalg.generic` both computes and moves, while a map or a remap does one of them. Keeping them apart is what makes the rules above so short. A compiler does want them together, so Glean's lowering joins them again: `Generic`, in [`src/Glean/Lower/IR.lean`](../src/Glean/Lower/IR.lean), is modelled on `linalg.generic`.

### Folding where the data says

[Futhark](https://www.futhark-lang.org/publications/sc20.pdf) (Henriksen, Hellfritzsch, Sadayappan and Oancea, "Compiling Generalized Histograms for GPU", SC 2020) scatters with any associative and commutative operator, and shows how a GPU can trade conflicts between threads for copies of the result. A remap whose targets are data is that operation. In Futhark it is one construct among several, next to `map`, `reduce` and `scan`, and it takes any function. Ours are few, but a sum along an axis and a histogram are one op.

*Pull arrays* and *push arrays*, of [Obsidian](https://research.chalmers.se/publication/156270) (Claessen, Sheeran and Svensson, DAMP 2012), are the two ends of our wires. A pull array says where to read each element, as `source` does, and a push array says where each one goes, as `target` does.

### The name

Climate models have a grid for the atmosphere and another for the ocean, and *remap* fields from one to the other. The inner loop of [SCRIP](https://github.com/SCRIP-Project/SCRIP) (Jones, 1999), over the links `n` between two grids, is

```fortran
dst_array(dst_add(n)) = dst_array(dst_add(n)) + src_array(src_add(n))*map_wts(1,n)
```

which is our remap, with a weight on each wire. For us that is a map between two remaps.

### Gradients and algebra

That a gradient runs the reads of a program backwards as sums is well known. JAX builds reverse mode by transposing a linear program (Radul and others, [You Only Linearize Once](https://arxiv.org/abs/2204.10923), POPL 2023), and Dex makes accumulation an effect, so that the gradient of a parallel loop is parallel (Paszke and others, [Getting to the Point](https://arxiv.org/abs/2104.05372), ICFP 2021). With both ends of each wire in the op, all that is left to do is to exchange them.

Mathematics has a name for the shape of this. Two maps out of one set are a [span](https://ncatlab.org/nlab/show/span). A span can be turned around, which is the gradient, and two spans compose: two remaps in a row with one fold are one remap, whose wires are the pairs that meet. Glean composes views that way, and no other remaps so far.

### What Glean gives up

- **It has to recognise what is regular.** A view of `index` is known to be a view. Places that a program works out by arithmetic are data to the compiler, even if they follow a pattern. The result is right, but takes a slower kernel.
- **Functions and folds are fixed lists.** There is no operator for a function of one's own, only maps of maps.
- **Every shape is known when the program is built.** An operation with a result as large as the data says, such as the places of all the nonzero elements, needs a bound on it.

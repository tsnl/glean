# Appendix: the Glean operations we used

These are the Glean operations that the book's code uses, and a few close relatives, each with
the module it comes from. All of them work on whole tensors. `grad` differentiates
through every one that has a slope to pass back. Those whose results are whole numbers, such as
`coordinate`, `argsort` and `nonzeroIndices`, have none.

## Building tensors

| Operation | What it gives | Module |
|---|---|---|
| `fill shape value` | `value` at every element | `Glean.Basic` |
| `coordinate shape axis` | at each element, its own position along `axis` | `Glean.Basic` |
| `stack parts axis` | the tensors of `parts`, side by side along a new axis | `Glean.Std.Index` |

## Element by element

| Operation | What it gives | Module |
|---|---|---|
| `+`, `-`, `*`, `/`, `%` | arithmetic; `%` is for integers | `Glean.Basic` |
| `x.exp`, `x.sqrt`, `x.abs` | the exponential, the square root, the absolute value | `Glean.Basic` |
| `x.sigmoid` | `1 / (1 + exp(−x))`, between 0 and 1 | `Glean.Std.NN` |
| `a.lt b` | 1 where `a < b`, and 0 elsewhere | `Glean.Basic` |
| `a.maximum b`, `a.minimum b` | the greater, or the lesser, of the two | `Glean.Basic` |
| `x.cast dtype` | the same values as another type of number | `Glean.Basic` |

## Changing shape

| Operation | What it gives | Module |
|---|---|---|
| `t.pick axis index` | one index along `axis`, which is then gone | `Glean.Basic` |
| `t.slice counts slices` | along each axis, that many indices, from the `start` and a `step` apart | `Glean.Basic` |
| `t.swapAxes a b` | `t` with two axes exchanged | `Glean.Basic` |
| `t.broadcast leading` | `t` repeated along new axes in front | `Glean.Basic` |
| `t.broadcastTrailing trailing` | `t` repeated along new axes behind | `Glean.Basic` |
| `t.insertBroadcast axis n` | `t` repeated `n` times along a new axis at `axis` | `Glean.Basic` |

## Along an axis

| Operation | What it gives | Module |
|---|---|---|
| `t.reduce f axis` | the sum, product, maximum or minimum along `axis` | `Glean.Basic` |
| `t.sum`, `t.mean` | the sum, or the mean, of every element | `Glean.Basic` |
| `t.sumBefore axis`, `t.productBefore axis` | the sum, or the product, of the elements before each one along `axis` | `Glean.Basic` |
| `scan a b axis start` | along `axis`, `start` and then each element from the one before it, `y`, as `a * y + b` | `Glean.Basic` |
| `t.convolve axis weights` | each element blended with its neighbours along `axis` | `Glean.Std.Image` |

## By index

| Operation | What it gives | Module |
|---|---|---|
| `t.gather indices` | for each index, that element of `t`, counting row by row | `Glean.Basic` |
| `t.scatter .add shape indices` | zeros of `shape`, with each element of `t` added at its index | `Glean.Basic` |
| `t.take indices` | for each index, that whole entry along the first axis of `t` | `Glean.Std.Index` |
| `mask.nonzeroIndices count` | for each row, where its first `count` nonzero elements are | `Glean.Std.Index` |
| `x.sortKey` | unsigned integers in the same order as the floats `x` | `Glean.Std.Sort` |
| `argsort keys` | the order that sorts `keys`: the index of the least, then of the next | `Glean.Std.Sort` |

## Matrices, images and training

| Operation | What it gives | Module |
|---|---|---|
| `matmul a b` | the matrix product | `Glean.Std.Matmul` |
| `bmatmul a b` | one matrix product for each entry of a batch | `Glean.Std.Matmul` |
| `ssim a b` | the structural similarity of two images | `Glean.Std.Image` |
| `y.grad xs` | the slope of `y`, one number, along every number of `xs` | `Glean.Std.Grad` |
| `adam rates` | the Adam optimizer, with a rate for each field | `Glean.Std.NN` |
| `device.compile f` | `f` as a compiled program, to call with buffers | `Glean.Lower.Compile` |
| `device.upload values` | a buffer on the GPU that holds the numbers of a Lean vector | `Glean.Lower.Compile` |
| `buffer.read` | the numbers of a buffer, as a Lean vector | `Glean.Lower.Compile` |

## How the scans and the sort work

A scan is one of the few things that Glean does not build out of smaller ones. Along an axis, each
element is made from the one before it, so a thread walks along a line of elements and carries one
number. Each line has a thread of its own. A long line is cut into parts, which threads walk at
once: each part first finds what it does to whatever number is carried into it, and a short walk
over the parts then gives each the number that it starts from.

`argsort` is written in Glean itself, out of the smaller operations above. It is a radix sort. It
sorts by the lowest 8 bits of the keys, then by the next 8, and so on, in four passes. Each pass
must keep the order of equal digits from the pass before. It counts how many elements have each
digit, with a `scatter` that adds. A `sumBefore` of the counts says where the elements of each
digit start, and a `sumBefore` along the elements says how many of its own digit come before each
one. An element reads both with `gather`, and goes to their sum by another `scatter`.

The sort is `src/Glean/Std/Sort.lean`, about 60 lines.

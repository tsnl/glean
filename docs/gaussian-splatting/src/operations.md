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
| `x.exp`, `x.log`, `x.sqrt`, `x.abs` | the exponential, the logarithm, the square root, the absolute value | `Glean.Basic` |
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
| `t.before f axis` | the running sum (or product, maximum, minimum) of the elements before each one | `Glean.Std.Scan` |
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
| `argsort keys bits` | the same by the lowest `bits` bits alone, which takes fewer passes | `Glean.Std.Sort` |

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

## How running sums and the sort work

`before` and `argsort` are written in Glean itself, out of the smaller operations above.

`before` cuts the elements into parts of 16. What comes before an element is what comes before its
part, and after that the elements before it in its part. For the second, every element asks all 16
of its part, and a mask keeps the earlier ones. The first is the same question about the parts, of
which there are 16 times fewer. So a million elements take five rounds, each of which is a few
whole-tensor operations, and that suits a GPU.

`argsort` is a radix sort. It sorts by the lowest 8 bits of the keys, then by the next 8, and so
on, in four passes. Each pass must keep the order of equal digits from the pass before. It counts
how often each digit occurs in each block of 256 elements. A running sum of those counts says where
the first of each digit in each block goes, and `scatter` moves every element there, or as many
places further as its digit comes before it in its block.

Their sources are `src/Glean/Std/Scan.lean` and `src/Glean/Std/Sort.lean`.

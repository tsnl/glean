# Appendix: the Glean operations we used

These are the Glean operations that the book's code uses, and a few close relatives, each with
the module it comes from. All of them work on whole tensors. `valueAndGrad` differentiates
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
| `t.slice axis start count` | `count` indices along `axis`, from `start` | `Glean.Basic` |
| `t.swapAxes a b` | `t` with two axes exchanged | `Glean.Basic` |
| `t.broadcast leading` | `t` repeated along new axes in front | `Glean.Basic` |
| `t.broadcastTrailing trailing` | `t` repeated along new axes behind | `Glean.Basic` |
| `t.insertBroadcast axis n` | `t` repeated `n` times along a new axis at `axis` | `Glean.Basic` |

## Along an axis

| Operation | What it gives | Module |
|---|---|---|
| `t.reduce op axis` | the sum, product, maximum or minimum along `axis` | `Glean.Basic` |
| `t.sum`, `t.mean` | the sum, or the mean, of every element | `Glean.Basic` |
| `t.scan op axis` | the running sum (or product, maximum, minimum) up to each element | `Glean.Std.Scan` |
| `t.scanBefore op axis start` | the same over the elements before each one, from `start` | `Glean.Std.Scan` |
| `t.convolve axis weights` | each element blended with its neighbours along `axis` | `Glean.Std.Image` |

## By index

| Operation | What it gives | Module |
|---|---|---|
| `t.gather indices` | for each index, that element of `t`, counting row by row | `Glean.Basic` |
| `t.scatterAddAt shape indices` | zeros of `shape`, with each element of `t` added at its index | `Glean.Basic` |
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
| `valueAndGrad f params rest` | `f params rest`, and its slope along every number of `params` | `Glean.Std.Grad` |
| `adam rates` | the Adam optimizer, with a rate for each field | `Glean.Std.NN` |
| `for_ count start body` | a loop on the device: `body` of the state, `count` times over | `Glean.Basic` |
| `branch flag args f g` | on the device, `f` of `args` if `flag` is not zero, and `g` of them if it is | `Glean.Basic` |
| `Stacked count P` | `count` of the structure `P` at once: one more axis in front of every leaf | `Glean.Std.Index` |
| `stacked.at index` | the one of them that `index` names | `Glean.Std.Index` |
| `backend.compile f` | `f` as a compiled program to call with numbers | `Glean.Lower.Backend` |
| `backend.put tree` | the numbers of `tree` on the device, to pass to many calls | `Glean.Lower.Backend` |
| `leaf.read`, `PyTree.read tree` | the numbers that a call returned, brought back from the device | `Glean.Lower.WebGPU` |

## How the scans and the sort work

`scan` and `argsort` are written in Glean itself, out of the smaller operations above.

`scan` is Blelloch's parallel prefix scan. It combines neighbours in pairs, which leaves half
as many elements, scans those the same way, and then fills in the elements in between. A scan
of `n` elements takes about `log₂ n` rounds, each of which is a few whole-tensor operations, so
it suits a GPU.

`argsort` is a radix sort. It sorts by the lowest 8 bits of the keys, then by the next 8, and so
on, in four passes. Each pass must keep the order of equal digits from the pass before. It
works out where every element goes with a `scan`, and moves it there with `scatterAddAt`, which
adds each element into the place its index names.

Their sources are `src/Glean/Std/Scan.lean` and `src/Glean/Std/Sort.lean`, about 60 lines each.

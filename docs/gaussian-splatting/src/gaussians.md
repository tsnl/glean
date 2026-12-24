# Gaussians

A Gaussian, here, is a soft blob: an ellipsoid that is densest at its centre and fades smoothly
with distance from it. Each one has

- a place: where its centre is,
- a size along each of its own three axes,
- an orientation: which way those axes point,
- an opacity, and
- a color.

That is 3 + 3 + 4 + 1 + 3 = 14 numbers. A scene is a table of them, with a row for each
Gaussian.

```lean
{{#include ../../../examples/Splat/Gaussians.lean:gaussians}}
```

A field like `means : F .f32 #[n, 3]` reads: `n` rows of 3 floats, held however `F` says. While
we build the renderer, `F` is `Sym.Tensor`, and `gaussians.means` is a value in the program. When
we make the first Gaussians, and when training returns better ones, `F` is `Buffer`, and the field
holds the numbers themselves, on the GPU.

## Numbers that are free to move

Training changes these numbers by adding small amounts to them. Nothing stops it from pushing a
size below zero or an opacity above one. So each field stores a number that may be anything, and
we map it into its legal range where we use it:

- a size is `exp` of what is stored, which is always positive;
- an opacity and a color are a sigmoid of what is stored, which is always between 0 and 1;
- an orientation is a quaternion, which we scale to length 1 before we use it.

That is why the fields are called `logScales`, and why their comments say "before a sigmoid".

## The shape of a blob

Think of a ball of radius 1. Stretch it along the three coordinate axes by the Gaussian's three
sizes, then rotate it. The result is the blob. As matrices, that is a rotation `R` times a
diagonal matrix `S` of the sizes:

```text
M = R · S
```

The three columns of `M` are the blob's own axes: each points along one of them, and is as long
as the blob reaches that way. (The covariance matrix that textbooks use to describe a Gaussian
is `M · Mᵀ`. We will not need it in 3D.)

A few helpers name the slicing and stacking that the rest of the code does over and over:

```lean
{{#include ../../../examples/Splat/Gaussians.lean:helpers}}
```

`pick` takes one index along an axis, `reduce .add` sums along one, and `stack` puts tensors
side by side along a new one. `matrix` uses `stack` twice, to build an `n`-row table of small
matrices from an expression for each entry.

With them, the rotation matrix of a quaternion is the textbook formula, written once for all
`n` Gaussians at a time:

```lean
{{#include ../../../examples/Splat/Gaussians.lean:rotation}}
```

And the blob's axes are that rotation with each column scaled by one of the sizes:

```lean
{{#include ../../../examples/Splat/Gaussians.lean:axes}}
```

`insertBroadcast 1 3` repeats each row of three sizes three times, as the rows of a 3 × 3
matrix. Multiplying by it element by element scales column `c` of the rotation by size `c`,
which is what `R · S` does.

Nothing here has run. `axes` describes how to compute `n` matrices from the table, and the next
chapter builds on that description.

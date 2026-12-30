# Gaussians

A Gaussian, here, is a soft blob: an ellipsoid that is densest at its centre and fades smoothly
with distance from it. Each one has

- a place: where its centre is,
- a size along each of its own three axes,
- an orientation: which way those axes point,
- an opacity, and
- a color.

That is 3 + 3 + 4 + 1 + 3 = 14 numbers.

```lean
{{#include ../../../examples/Splat/Gaussians.lean:gaussian}}
```

A `Vec3 α` has three numbers of type `α`, by axis. For a color they are its red, green and blue. In
the program that we are about to build `α` is `f32`. The same vectors hold ordinary numbers of Lean
where we read the photographs.

A scene is an array of Gaussians, `Arr n Gaussian`. But nearly everything in this chapter and the
next is about one of them.

## Numbers that are free to move

Training changes these numbers by adding small amounts to them. Nothing stops it from pushing a
size below zero or an opacity above one. So each field stores a number that may be anything, and
we map it into its legal range where we use it:

- a size is `exp` of what is stored, which is always positive;
- an opacity and a color are a sigmoid of what is stored, which is always between 0 and 1;
- an orientation is a quaternion, which we scale to length 1 before we use it.

That is why there is a field called `logScale`, and why their comments say "before a sigmoid".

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

A quaternion is four numbers that stand for a rotation. To turn a vector by one takes two cross
products:

```lean
{{#include ../../../examples/Splat/Gaussians.lean:quaternion}}
```

So we need no matrix for `R`. The blob's axes are the three coordinate axes, each turned, and made
as long as the Gaussian reaches along it:

```lean
{{#include ../../../examples/Splat/Gaussians.lean:axes}}
```

Nothing here has run. `axes` describes how to compute three vectors from a Gaussian, and the next
chapter builds on that description.

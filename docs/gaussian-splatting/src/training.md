# Training

We can draw Gaussians, and we can say how far a drawing is from a photograph. Training is a
loop around those two: draw, compare, and change the Gaussians a little so that the next drawing
is closer.

## A shot

A photograph is only useful with the camera that took it. We keep the two together.

```lean
{{#include ../../../examples/Splat/Train.lean:shot}}
```

The ray tracer of the first chapter fills one in for each pose:

```lean
{{#include ../../../examples/Splat.lean:shots}}
```

## The loss of a shot

Given some Gaussians and a shot, the loss is one line of work: project the Gaussians through the
shot's camera, draw the splats, and compare the image with the shot's photograph.

```lean
{{#include ../../../examples/Splat/Train.lean:shotLoss}}
```

A `Renderer` is any function from a table of splats to an image. We have two: `render lens`,
and `renderTiles lens tiles`.

## The gradient

To improve the Gaussians we need to know, for each of their numbers, which way to move it: does
the loss go up or down when this number goes up, and how fast? The answers, one per number, are
the *gradient* of the loss.

In Glean that is one call. This is the one in our training step:

```lean
{{#include ../../../examples/Splat/Train.lean:gradient}}
```

`valueAndGrad f params rest` gives back the value `f params rest`, and a second structure of the
same type as `params`, here a `Gaussians`. Where `params` holds a number, the second structure
holds the slope of the loss along that number. So `gradient.means` has three slopes for each
Gaussian: how fast the loss changes as its centre moves along x, along y and along z.

It can do this because the loss is not a black box to Glean. Calling `shotLoss` built a program:
a long list of small tensor operations, from the table of Gaussians down to one number.
`valueAndGrad` walks that list backward. For each operation it adds the operations that carry
slopes from its result back to its inputs, by a rule it knows for that kind of operation. The
rule for a sum hands the slope to every element that was summed. The rule for picking rows out
of a table adds the slopes back into the rows that were picked. The result is one larger
program that computes the loss and its gradient together.

Glean has such rules for a small set of basic operations. Everything else in this book, such as
`matmul`, `scanBefore`, `take`, `stack` and `ssim`, is written in terms of those, so it needs no
rule of its own. Neither do our renderers.

### Whole numbers have no slope

Some of what a renderer computes is whole numbers: the order that `argsort` returns, and each
tile's list of splats. A whole number has no slope, and does not need one. A small enough
change to the Gaussians changes neither which splat is nearest nor which tiles a splat reaches.
So for the gradient's purposes the order and the lists are fixed. The slopes pass through `take` and
`gather`, which moved numbers by those indices, back to where the numbers were read from.

### Checking it

A slope is easy to check: move the numbers a little, and watch the loss. The test suite does
that on a small scene with the simple renderer. It moves the Gaussians a small step along
random directions, and the loss changes at the rate that the gradient says: to within 3%, and
what rounding the loss to a 32-bit float can add.

The tiled renderer leaves out the little that a splat adds outside its box, so its gradient is
slightly different. The same test checks that the two gradients agree to within 1%.

## The optimizer

The simplest way to use a gradient is to move each number a small step against its slope. We
use *Adam*, the standard refinement. It keeps a running average of each slope and of its
square, and steps along the first divided by the root of the second. The effect is that every
number moves by about its *rate* each step, whether its slopes are large or tiny.

```lean
{{#include ../../../examples/Splat/Train.lean:optimizer}}
```

`rates` is a `Gaussians` once more. This time `F` ignores the shape and is a plain `Float`, so
the structure holds one rate per field. Positions move slowly, and opacities fast.

## One step

```lean
{{#include ../../../examples/Splat/Train.lean:step}}
```

A step takes the Gaussians, the optimizer's running averages and one shot. It returns the loss,
the Gaussians after one move, and the new averages.

It also returns a `pull` for each Gaussian: the length of the three slopes along its centre.
That is how hard the loss is trying to move the Gaussian, whichever way. Training does not use
it. The [next chapter](density.md) does.

All of it is one function from tensors to tensors. Projection, sorting, the tiles' lists,
blending, the loss, its gradient and Adam's update together make one program for the GPU.

## Compiling it

```lean
{{#include ../../../examples/Splat.lean:compile}}
```

`backend.compile` runs `trainingStep` once, on placeholders, to build that program, and compiles
it. The other two programs belong to the [evaluation](evaluation.md).

This is the only place where the renderer is chosen. Writing `render lens` there would train
with the simple one, and no other line would change. In an implementation that is
differentiated by hand, the tiled renderer's lists, its indexed reads and its reassembly would
each need a backward twin, written and debugged. Here the gradient is derived again from
whatever renderer is passed in.

The sizes are fixed when the program is built:

```lean
{{#include ../../../examples/Splat.lean:setup}}
```

`density` holds the settings of the next chapter.

## The loop

The first Gaussians are small, faint, and scattered at random through a box around the scene:

```lean
{{#include ../../../examples/Splat.lean:random}}
```

Only the first `initial` rows hold a Gaussian. The rest are marked `unused`, and wait for the
next chapter.

Between steps, everything lives in ordinary Lean values:

```lean
{{#include ../../../examples/Splat.lean:training}}
```

and one step of the loop passes them through the compiled program:

```lean
{{#include ../../../examples/Splat.lean:advance}}
```

`advance` also adds up each Gaussian's pull, and runs density control when it is due. Both
belong to the next chapter.

`main` calls `advance` 3000 times, each time with the next of the 32 shots. On an NVIDIA RTX
5090 a step takes about 17 ms, which includes sending 4096 Gaussians to the GPU and reading them
back. Here is one of the held-out views after 0, 100, 300, 1000 and 3000 steps, and then the
photograph it should match:

![The image sharpens from random blobs to clean spheres](images/progress.png)

After 100 steps the blobs have found the spheres and their colors. By step 300 the spheres are
in place, but blurry: a thousand Gaussians are too few to draw sharp edges and thin stripes.
What happens between the third picture and the fourth is not more of the same training. It is
density control, the subject of the next chapter.

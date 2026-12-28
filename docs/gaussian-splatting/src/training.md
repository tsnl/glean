# Training

We can draw Gaussians, and we can say how far a drawing is from a photograph. Training is a
loop around those two: draw, compare, and change the Gaussians a little so that the next drawing
is closer.

## A shot

A photograph is only useful with the camera that took it. Loading the
[photographs](scene.md) kept the two together:

```lean
{{#include ../../../examples/Splat/Train.lean:shot}}
```

## The loss of a shot

Given some Gaussians and a shot, the loss is one line of work: project the Gaussians through the
shot's camera, draw the splats, and compare the image with the shot's photograph.

```lean
{{#include ../../../examples/Splat/Train.lean:shotLoss}}
```

A `Renderer` is any function from a table of splats to an image. We have two: `render imageSize`,
and `renderTiles imageSize blocks tiles`.

## The gradient

To improve the Gaussians we need to know, for each of their numbers, which way to move it: does
the loss go up or down when this number goes up, and how fast? The answers, one per number, are
the *gradient* of the loss.

In Glean that is one call. This is the one in our training step:

```lean
{{#include ../../../examples/Splat/Train.lean:gradient}}
```

`loss.grad gaussians` gives back a second structure of the same type as `gaussians`. Where the first
holds a number, the second holds the slope of the loss along that number. So `gradient.means` has
three slopes for each Gaussian: how fast the loss changes as its centre moves along x, along y and
along z. Whatever else the loss reads, such as the shot, is held fixed.

It can do this because the loss is not a black box to Glean. Calling `shotLoss` built a program:
a long list of small steps, from the table of Gaussians down to one number. `grad` walks that list
backward. For each step it adds the steps that carry slopes from its result back to its inputs, by a
rule it knows for that kind of step. The result is one larger program that computes the loss and its
gradient together.

There are only three kinds. A `map` computes something at every element, such as a product, and its
rule is calculus. A `remap` moves elements from one place to another, and adds up those that meet.
Its rule sends the slopes back the way that the elements came. So a sum hands its slope to every
element that was summed, and picking rows out of a table adds the slopes back into the rows that
were picked. A `scan` makes each element along an axis from the one before it, as `productBefore`
does, and its rule is a scan the other way. Everything in this book, such as `matmul`, `take`,
`stack` and `ssim`, is written in terms of those three, so it needs no rule of its own. Neither do
our renderers.
[`Core.lean`](https://github.com/tsnl/glean/blob/main/src/Glean/Core.lean) says why those three are enough.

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
what rounding the loss to a 32-bit float can add. The step has to be small. When one splat
passes behind another, the image jumps, and no slope describes a jump.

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

`rates` is a `Gaussians` once more. This time `F` ignores the shape and is a single number, so
the structure holds one rate per field. Positions move slowly, and opacities fast. The rate of
the positions is a length, in the units of the [photographs](scene.md) chapter, where the cameras
are at most 1 from the middle of the scene.

A rate is a `Scalar`: a number in the program, not one fixed when the program is built. So the
program can work it out, and for the positions it does. Early on, the Gaussians have far to go,
and long steps get them there sooner. Later, long steps only shake them about the right place. So
the rate of the positions starts at 0.001 and halves every 600 steps.

`halving` reads nothing but how many steps have been taken. It has no last step to count down
to, so training can go on for as long as we like. In one run of each, this scored 0.3 dB higher
on the held-out views than a single rate of 0.0003 did.

## One step

Each step starts from what the one before it left:

```lean
{{#include ../../../examples/Splat/Train.lean:model}}
```

That is the Gaussians, the optimizer's running averages, how many steps have been taken, and one
thing more. `pull` adds up how hard the loss is trying to move each Gaussian, whichever way, and
`pulls` counts the steps in the sum. The optimizer does not use it. The [next chapter](density.md)
does, to find where Gaussians are missing.

A step takes a model and one shot, and returns the loss and the next model:

```lean
{{#include ../../../examples/Splat/Train.lean:step}}
```

All of it is one function from tensors to tensors. Projection, sorting, the tiles' lists,
blending, the loss, its gradient and Adam's update together make one program for the GPU.

## Compiling it

```lean
{{#include ../../../examples/Splat.lean:compile}}
```

`device.compile` runs `trainingStep` once, on placeholders, to build that program, and compiles
it. `untrained` makes the model that training starts from. `densify` adds and removes Gaussians, and
is the subject of the [next chapter](density.md). The other two programs belong to the
[evaluation](evaluation.md).

This is the only place where the renderer is chosen. Writing `render imageSize` there would train
with the simple one, and no other line would change. In an implementation that is
differentiated by hand, the tiled renderer's lists, its indexed reads and its reassembly would
each need a backward twin, written and debugged. Here the gradient is derived again from
whatever renderer is passed in.

The sizes are fixed when the program is built:

```lean
{{#include ../../../examples/Splat.lean:setup}}
```

`density` holds the settings of the next chapter.

## Where to start

COLMAP found 136,029 points on the scene's surfaces, and each is a good place for a Gaussian.
We start with one at each of 8,192 of them, taken evenly from COLMAP's list. The table has rows
for three times as many, for the next chapter to fill.

```lean
{{#include ../../../examples/Splat.lean:initial}}
```

Each Gaussian takes its point's color, and starts faint: an opacity of 0.1. `logit` undoes the
sigmoid that will be applied to what is stored.

How large should it be? A Gaussian that looks smaller than a pixel is wasted, and one that
looks much larger smears over its neighbours. So each starts as large as a pixel or two looks
from the camera nearest to it: its reach is its distance from that camera times `initialReach`. A
far point gets a large Gaussian, and a near one a small one. The paper sizes each Gaussian by the
distance to its neighbouring points instead, which needs a search for neighbours.

The first `initial` rows hold a Gaussian. The rest are marked `unused`, and wait for the next
chapter. `uploadRows` takes a function that gives each row, and sends the table of them to the GPU.

## The loop

The photographs are on the GPU already, and so are the first Gaussians once `capture.gaussians` has
made them. `untrained` puts the rest of the model beside them, which is zeros and ones, and needs no
sending:

```lean
{{#include ../../../examples/Splat.lean:start}}
```

Then one step is one call:

```lean
{{#include ../../../examples/Splat.lean:advance}}
```

It picks a photograph at random and takes a step on it. After some of the steps it also runs density
control, and `density.due` says which.

What a call returns stays on the GPU until something reads it. So `after.model` goes from one call
into the next without its numbers ever coming back. There are a million of them, with the
optimizer's averages, and that is worth avoiding: a step takes 4.7 ms, and to bring everything
back after each step and send it again for the next took about 60 ms more when we tried it.

So the loop is an ordinary one:

```lean
{{#include ../../../examples/Splat.lean:loop}}
```

Every thousand steps is a checkpoint. `main` reads the opacities back to count the Gaussians, writes
all of their numbers to a file, and draws a picture of them.

On an NVIDIA RTX 5090, 3000 steps on the 219 training photographs take 13 seconds. Here is one of
the held-out views after 0, 1000, 2000 and 3000 steps, and then the photograph it should match:

![The image sharpens from a cloud of dots to a truck in a square](images/progress.png)

Most of the change is in the first thousand steps: the cloud of dots has become the truck, the
pavement and the trees, all a little soft. The two thousand after that sharpen the boards, the
wheels and the leaves. Along the way some Gaussians fade to nothing, and others are stretched over
more than one can show. Putting the first to work where the second are is density control, the
subject of the next chapter.

## Keeping the Gaussians

Each checkpoint is a file of its own: `out/step-1000.ply`, `out/step-2000.ply` and so on. A PLY
file is a short header that names the numbers each point has, and then the numbers. The original
implementation of Gaussian splatting writes its models this way, and many viewers of Gaussians
look for the names it chose:

```lean
{{#include ../../../examples/Splat/Ply.lean:columns}}
```

Our numbers are already the ones it wants, before their sigmoids and exponentials, but for the
colors. The format allows a color that changes with the direction it is seen from, as a sum of
*spherical harmonics*. Ours is the same from every side, which is the first of them alone.

Rows that hold no Gaussian are left out. The optimizer's running averages are not in the file
either, so it is for drawing the model, and not for training it further.

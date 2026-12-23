# Training

We can draw Gaussians, and we can say how far a drawing is from a photograph. Training is a
loop around those two: draw, compare, and change the Gaussians a little so that the next drawing
is closer.

## A shot

A photograph is only useful with the camera that took it. We keep the two together.

```lean
{{#include ../../../examples/Splat/Train.lean:shot}}
```

`Photograph.shot` of the [first chapter](scene.md) makes one from a photograph's bytes.

## The loss of a shot

Given some Gaussians and a shot, the loss is one line of work: project the Gaussians through the
shot's camera, draw the splats, and compare the image with the shot's photograph.

```lean
{{#include ../../../examples/Splat/Train.lean:shotLoss}}
```

A `Renderer` is any function from a table of splats to an image. We have two: `render frame`,
and `renderTiles frame tiles`.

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
the positions is a length, in the units of the [first chapter](scene.md), where the cameras
are at most 1 from the middle of the scene.

A rate is a `Scalar`: a number in the program, not one fixed when the program is built. So the
program can work it out, and for the positions it does. Early on, the Gaussians have far to go,
and long steps get them there sooner. Later, long steps only shake them about the right place.
So the rate of the positions starts at 0.001 and halves every 600 steps.

`halving` reads nothing but how many steps have been taken. It has no last step to count down
to, so training can go on for as long as we like. In one run of each, this scored 0.5 dB higher
on the held-out views than a single rate of 0.0003 did.

## One step

```lean
{{#include ../../../examples/Splat/Train.lean:step}}
```

A step takes the Gaussians, the optimizer's running averages, how many steps have been taken,
and one shot. It returns the loss, the Gaussians after one move, and the new averages.

It also returns a `pull` for each Gaussian, which says how hard the loss is trying to move it,
whichever way. The optimizer does not use it. The [next chapter](density.md) does, to find where
Gaussians are missing.

All of it is one function from tensors to tensors. Projection, sorting, the tiles' lists,
blending, the loss, its gradient and Adam's update together make one program for the GPU.

## Many steps at a time

We could compile that program and call it once for each step. What a call returns stays on the
device, and the next call starts from it. The Gaussians and the two running averages for each of
their numbers are a million numbers in all, and none of them has to come back between steps. Done
that way a step takes 12.4 ms. When we did bring everything back after each step, and sent it again
for the next, a step took 86 ms.

A loop can also go into the program, so that one call takes many steps. That is what we do here:

```lean
{{#include ../../../examples/Splat/Train.lean:run}}
```

`for_` is a loop that the device runs. It is given how many times to go round, what to start
from, and a function that takes what the last time round left and makes the next. `taken` is how
many times it has been round already. Here each time round is one more step. The Gaussians stay
on the device from the first step to the last.

The photographs are there too, all of them. `Stacked photographs (Shot frame)` is a `Shot` with
one more axis in front of every leaf, so it holds every shot at once. `order` says which of them
each step is on, and `shots.at` reads that one.

The loop also adds up the `pull`s of its steps, and counts on from the steps taken `before` it,
which the rate of the positions depends on.

Nothing was written again for the loop. `trainingStep` is the same function, and the gradient
is still taken inside it.

## Compiling it

```lean
{{#include ../../../examples/Splat.lean:compile}}
```

`backend.compile` runs `trainingRounds` once, on placeholders, to build that program, and compiles
it. `trainingRounds` is one more loop, around `trainingRun`. After each run of a hundred steps it
adds and removes Gaussians, and the [next chapter](density.md) shows how. The other two programs
belong to the [evaluation](evaluation.md).

This is the only place where the renderer is chosen. Writing `render frame` there would train
with the simple one, and no other line would change. In an implementation that is
differentiated by hand, the tiled renderer's lists, its indexed reads and its reassembly would
each need a backward twin, written and debugged. Here the gradient is derived again from
whatever renderer is passed in.

The sizes are fixed when the program is built:

```lean
{{#include ../../../examples/Splat.lean:setup}}
```

`density` holds the settings of the next chapter. One call of the program takes `rounds` runs of
`density.every` steps, which is a thousand steps.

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
from the camera nearest to it: its reach is its distance from that camera times `initialReach`.
`distance` gets that from the camera itself, as the length of the point in the camera's
coordinates. A far point gets a large Gaussian, and a near one a small one. The paper sizes
each Gaussian by the distance to its neighbouring points instead, which needs a search for
neighbours.

The first `initial` rows hold a Gaussian. The rest are marked `unused`, and wait for the next
chapter. `withRows` builds a table from a function that gives each row.

## The loop

Between calls, training is an ordinary Lean value:

```lean
{{#include ../../../examples/Splat.lean:training}}
```

and one call takes them a thousand steps on:

```lean
{{#include ../../../examples/Splat.lean:advance}}
```

`advance` draws the number of a training photograph for each step, with the generator of random
numbers that `Training` holds. Its Gaussians and the optimizer's state are `Data`, so they pass from
call to call on the device, and `number` reads only the loss. The shots are 24 million numbers, and
every call needs them all, so `main` sends them once, before the first:

```lean
{{#include ../../../examples/Splat.lean:put}}
```

A thousand steps is also how often the Gaussians come back. Each time is a checkpoint: `main`
draws a picture from it, and writes the Gaussians to a file.

`main` calls `advance` 3 times with the 219 training photographs, which makes 3000 steps. On
an NVIDIA RTX 5090 they take 38 seconds. Here is one of the held-out views after 0, 1000,
2000 and 3000 steps, and then the photograph it should match:

![The image sharpens from a cloud of dots to a truck in a square](images/progress.png)

Most of the change is in the first thousand steps: the cloud of dots has become the truck, the
pavement and the trees, all a little soft. The two thousand after that sharpen the boards, the
wheels and the leaves. Along the way some Gaussians fade to nothing, and others are stretched over
more than one can show. Putting the first to work where the second are is density control, the
subject of the next chapter.

## Keeping the Gaussians

Each checkpoint is a file of its own: `out/step-1000.ply`, `out/step-2000.ply` and so on. A PLY
file is a short header that names the numbers each point has, and then the numbers. The original
implementation of Gaussian splatting writes its models this way, and other programs that draw
Gaussians read them by the names it chose:

```lean
{{#include ../../../examples/Splat/Ply.lean:columns}}
```

Our numbers are already the ones it wants, before their sigmoids and exponentials, but for the
colors. The format allows a color that changes with the direction it is seen from, as a sum of
*spherical harmonics*. Ours is the same from every side, which is the first of them alone.

Rows that hold no Gaussian are left out. The optimizer's running averages are not in the file
either, so it is for drawing the model, and not for training it further.

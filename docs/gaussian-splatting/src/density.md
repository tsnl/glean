# Adding and removing Gaussians

Training so far can move a Gaussian, reshape it and recolor it. It cannot make a new one, and
every one it starts with is at a point that COLMAP found. COLMAP finds points where photographs
have corners and texture to match. The even pavement and the flat sides of the truck have few,
and they need Gaussians all the same. Some of its points are mistakes, off in empty space, where
a Gaussian can only fade away.

*Density control* fixes both. Every hundred steps it looks at each Gaussian and does one of four
things: keep it, drop it, clone it, or split it in two.

## Where are more needed?

Dropping is easy to decide: a Gaussian whose opacity has fallen to almost nothing is doing no
work.

Where to add is subtler. The original paper's answer is to watch how hard the loss *pulls* on
each Gaussian's position. Where the image is already right, there is nowhere better for a
Gaussian to be, and the pull on it is small. Where the image is not yet right, training keeps
trying to move the Gaussians that are there. That happens in two kinds of place: where detail
has too few Gaussians near it, and where one big Gaussian covers more than it can draw. So a
strong pull that does not let up, step after step, marks a place that needs more Gaussians.

The training step already measures this. Its `pull` is the length of the three slopes along
the Gaussian's centre: `(dot gradient.means gradient.means).sqrt`. A length has no direction,
and that matters. One photograph may pull a blob left and the next may pull it right. Averaging
the slopes themselves would let those cancel. Averaging their lengths keeps how hard the
Gaussian was pulled each time.

This costs nothing extra. The slopes along the centres are part of the gradient that the step
computes anyway.

## A fixed number of rows

Shapes are fixed, so the GPU's table has `capacity` rows from the start, 24,576 of them, whether
or not they all hold a Gaussian. A row that holds none is marked by an opacity so low that
nothing could see it:

```lean
{{#include ../../../examples/Splat/Density.lean:unused}}
```

The projection does not draw a Gaussian that faint, so an unused row never shows, never gets a
slope, and never moves. Adding a Gaussian means writing one into an unused row. Dropping one
means marking its row unused.

## What becomes of each Gaussian

```lean
{{#include ../../../examples/Splat/Density.lean:knobs}}
```

A Gaussian under a strong pull is cloned if it is small, and split if it is large:

- A small one is in the right place but is not enough on its own. A **clone** adds a second
  Gaussian just like it, and training moves the two apart.
- A large one covers too much. A **split** replaces it with two Gaussians, each 1.6 times
  smaller, one on either side of its centre.

`large` is a length: a hundredth of the way from the middle of the scene to its farthest
camera, which is close to the paper's. `pull` depends on the size of the photographs and on
how the loss is weighted, and we set ours by trial.

The paper puts the two halves of a split at random points inside the Gaussian they replace. We
put them at fixed ones, so that the program needs no random numbers. We tried both, starting
from 8,192 Gaussians, and one run of each scored 21.8 dB.

## Pairing them up

Each Gaussian that grows needs a free row for its copy, or for its second half. On a CPU we
would walk down the table with a list of free rows and take one whenever we need it. A program
for the GPU works on all rows at once, so each has to find out on its own what it will hold.

Counting does it. A row that is free asks how many free rows come before it. If the answer is
4, it is the fifth, and it is for the fifth Gaussian that grows. `scanBefore` gives every row
its count, and `nonzeroIndices`, which the [tiles](tiles.md) used to list their splats, lists
the Gaussians that grow.

```lean
{{#include ../../../examples/Splat/Density.lean:plan}}
```

Reading down:

- `free` marks the rows with an opacity below `faint`. An unused row is one of them, and so is
  one whose Gaussian has faded, so dropping a Gaussian needs no step of its own.
- `growing` marks the Gaussians that are pulled hard.
- `parent` is the Gaussian that each free row is for, or -1 where there are more free rows than
  Gaussians to put in them. `copy` marks the free rows that get one.
- `copied` marks the Gaussians that find a free row. If the free rows run out, the rest of the
  growing ones stay as they are.
- `source` is the row that each row will copy. For most it is their own.

The masks are 0 and 1, so `*` means *and*, and `+` means *or* where both cannot hold at once.

## Moving the rows

Everything about a Gaussian moves together, so `take` for a table becomes `take` for all five:

```lean
{{#include ../../../examples/Splat/Gaussians.lean:take}}
```

and then the plan is carried out:

```lean
{{#include ../../../examples/Splat/Density.lean:densify}}
```

Every row takes its source's Gaussian. The two halves of a split step aside, one each way, and
shrink. A row that ends up with nothing is marked `unused`.

The optimizer's running averages move the same way, but a new Gaussian should not inherit the
history of the one it came from. `take` gives 0 where an index names no row, so asking for row
-1 clears it.

## When

```lean
{{#include ../../../examples/Splat/Train.lean:rounds}}
```

Each time round is a run of the [last chapter](training.md), and then density control if it is
due. A run adds up each Gaussian's pull over its hundred steps, and dividing by a hundred gives
the mean. Rounds start once the first Gaussians have settled, and stop two thirds of the way
through, so that the last thousand steps polish a fixed set.

`branch` runs one of two functions, by whether a number is zero, and `id` is the one that
changes nothing. Both loops and the branch are on the device, so the Gaussians do not leave it.

## What it is worth

To watch density control work, start it short. With `initial := 8192`, a third of the rows, the
log of a run shows the number of Gaussians growing:

```text
step 1000: loss 0.122255, 12070 Gaussians (13791 ms)
step 2000: loss 0.085249, 16958 Gaussians (27340 ms)
step 3000: loss 0.072130, 16958 Gaussians (40650 ms)
```

There is a round after each of steps 400, 500 and so on up to 1900. Each drops the Gaussians that
have faded, and clones or splits those under a strong pull. The balance is about five hundred
more each time, and the sixteen rounds double what training started with.

Those rounds are worth 0.4 dB. In one run each from 8,192 Gaussians, the held-out views of the
[next chapter](evaluation.md) scored 21.8 dB with density control and 21.4 dB without.

We do not start short, though. COLMAP found 136,029 points, and there are rows for 24,576
Gaussians, so there are more good places to start than rows to fill. Starting with every row
full scored 22.7 dB, and there the log shows 24,576 Gaussians on every line: a round can add
only as many as it drops. It still moves rows from Gaussians that have faded to places under a
strong pull, but in one run with it and one without, the scores differed by less than two runs
of the same settings do.

So at this size, a good start does the work of density control. It is the other way round at
the paper's size. The paper starts from these same points and ends with millions of Gaussians,
and nearly all of them come from cloning and splitting.

Another run prints slightly different numbers. A Gaussian collects slopes from every tile it
reaches, the GPU adds them in whatever order they arrive, and floats round differently in a
different order.

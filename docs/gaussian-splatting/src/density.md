# Adding and removing Gaussians

Training so far can move a Gaussian, reshape it and recolor it. It cannot make a new one. We
start with 8,192, a third of what there is room for, and each is at a point that COLMAP found.
COLMAP finds points where photographs have corners and texture to match. The even pavement and
the flat sides of the truck have few, and they need Gaussians all the same. Some of its points
are mistakes, off in empty space, where a Gaussian can only fade away.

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

So the gradient has a second use. The optimizer reads it to learn which way to move each
Gaussian, and density control reads the same numbers to learn where Gaussians are missing. The
step computes the gradient anyway, so this costs next to nothing:

```lean
{{#include ../../../examples/Splat/Train.lean:pull}}
```

The square root is the length of the three slopes along the Gaussian's centre, and each step
adds its own to those before it. A length has no direction, and that matters. One photograph may
pull a blob left and the next may pull it right. Averaging the slopes themselves would let those
cancel. Averaging their lengths keeps how hard the Gaussian was pulled each time.

`ahead` is how far the Gaussian is from the camera. Move a distant Gaussian by a little, and its
splat hardly moves on the image, so its slope is small however wrong the image is there. The
splat of one twice as far moves half as much, so multiplying by the distance makes up for it.
What is left is how hard the loss pulls the splat across the image. Without `ahead`, the trees
and buildings at the back would get fewer Gaussians than they need.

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
- `growing` marks the Gaussians that are pulled hard. `meanPull` is the mean over the steps since
  the last round, or since training began if there has been none.
- `parent` is the Gaussian that each free row is for, or -1 where there are more free rows than
  Gaussians to put in them. `copy` marks the free rows that get one.
- `copied` marks the Gaussians that find a free row. Each one that grows counts those that grow
  before it, and finds a row if that is fewer than there are free rows. So if the rows run out,
  the first in the table have been served, and the rest stay as they are.
- `source` is the row that each row will copy. For most it is their own.
- `forgotten` marks the rows that end up with a new Gaussian or none: the free rows, and the
  Gaussians that are split.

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

The optimizer's running averages stay in their rows, except that a new Gaussian should not
inherit a history. `take` gives 0 where an index names no row, so asking for row -1 clears the
rows that are `forgotten`. The pulls start from 0 again for every row.

## When

```lean
{{#include ../../../examples/Splat/Density.lean:due}}
```

Rounds start once the first Gaussians have settled, and stop at step 2000, so that the steps after
that polish a fixed set. `density.apply` is compiled into a program of its own, and `advance` of the
[last chapter](training.md) calls it on the model when a round is due. The model stays on the GPU,
as it does from step to step.

## What it is worth

The log of a run shows the number of Gaussians growing from the 8,192 it starts with:

```text
step 1000: loss 0.112414, 24576 Gaussians (15138 ms)
step 2000: loss 0.073067, 24576 Gaussians (27609 ms)
step 3000: loss 0.059316, 24576 Gaussians (40089 ms)
```

There is a round after each of steps 400, 500 and so on up to 1900. A round can at most double the
Gaussians there are, and every row is full within the first thousand steps. From then on a round
adds as many as it drops: it moves rows from Gaussians that have faded to places under a strong
pull.

These are the scores on the held-out views of the [next chapter](evaluation.md). The first is
from two runs, the second from the best of six settings of `pull` and `first`, and the others from
one run each:

| Start | Density control | PSNR |
|---|---|---|
| 8,192 | on | 22.6 dB |
| 8,192 | on, without `ahead` | 22.0 dB |
| 8,192 | off | 21.4 dB |
| 24,576 | on | 22.7 dB |

From 8,192 Gaussians, density control is worth 1.2 dB, and half of that is `ahead`. The last row
starts with every row full, and there it has little to do. COLMAP found 136,029 points here, more
than we have rows for, so we could start that way. A scene with fewer points, or a model with
more Gaussians than points, could not. The paper starts from these same points and ends with
millions of Gaussians, and nearly all of them come from cloning and splitting.

Room alone does not make the model grow well. With 49,152 rows, a start from 8,192 ended at
22.6 dB again, and one with every row full at 23.1. The settings above are those that worked best
for 24,576 rows, and we have not tuned them for more.

A program's shapes are fixed, so a step takes as long with 8,192 Gaussians as with all the rows
full. Starting with few saves no time.

Another run prints slightly different numbers. A Gaussian collects slopes from every tile it
reaches, the GPU adds them in whatever order they arrive, and floats round differently in a
different order.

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

Memory is set aside when the program is built, so there are `capacity` rows from the start, 24,576
of them, whether or not they all hold a Gaussian. A row that holds none is marked by an opacity so
low that nothing could see it:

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
from 8,192 Gaussians, and one run of each gave the same score.

## Pairing them up

Each Gaussian that grows needs a free row for its copy, or for its second half. On a CPU we
would walk down the table with a list of free rows and take one whenever we need it. A program
for the GPU works on all rows at once, so each has to find out on its own what it will hold.

Counting does it. A row that is free asks how many free rows come before it. If the answer is
4, it is the fifth, and it is for the fifth Gaussian that grows. `sumsBefore` gives every row its
counts, of the free rows and of those that grow at once:

```lean
{{#include ../../../examples/Splat/Density.lean:marks}}
```

```lean
{{#include ../../../examples/Splat/Density.lean:plan}}
```

- `free` marks the rows with an opacity below `faint`. An unused row is one of them, and so is
  one whose Gaussian has faded, so dropping a Gaussian needs no step of its own.
- `growing` marks the Gaussians that are pulled hard: on average over the steps since the last
  round, or since training began if there has been none.
- `growers` lists the rows that grow. Each puts its number at the place that says how many grow
  before it. Those that do not grow put theirs at -1, where there is no place.

The marks are 0 and 1, so `*` means *and*.

## Moving the rows

With that, each row works out what it holds next:

```lean
{{#include ../../../examples/Splat/Density.lean:densify}}
```

`isCopy` marks a free row that gets a Gaussian, and it takes that of the grower with its number.
Any other row keeps its own. `isCopied` marks a Gaussian that finds a free row. If the rows run
out, the first ones have been served, and the rest stay as they are.

The two halves of a split step aside, one each way, and shrink. A row that ends up with nothing is
marked `unused`. The optimizer's running averages stay in their rows, except that a new Gaussian
should not inherit a history, so there they start from nothing. The pulls start from 0 again for
every row.

## When

```lean
{{#include ../../../examples/Splat/Density.lean:due}}
```

Rounds start once the first Gaussians have settled, and stop at step 2000, so that the steps after
that polish a fixed set. `density.apply` is compiled into a program of its own, and `advance` of
the [last chapter](training.md) calls it on the model when a round is due. The model stays on the
GPU, as it does from step to step.

## What it is worth

The log of a run shows the number of Gaussians growing from the 8,192 it starts with:

```text
step 1000: loss 0.098244, 24576 Gaussians (2357 ms)
step 2000: loss 0.063453, 24576 Gaussians (4494 ms)
step 3000: loss 0.054612, 24576 Gaussians (6589 ms)
```

There is a round after each of steps 400, 500 and so on up to 1900. A round can at most double the
Gaussians there are, and every row is full within the first thousand steps. From then on a round
adds as many as it drops: it moves rows from Gaussians that have faded to places under a strong
pull.

These are the scores on the held-out views of the [next chapter](evaluation.md), from an earlier
version of this program, which trained the same way and scored the same. The first is
from two runs, the second is the best of six settings of `pull`, and the others are from one run
each:

| Start | Density control | PSNR |
|---|---|---|
| 8,192 | on | 23.63 dB |
| 8,192 | on, without `ahead` | 23.45 dB |
| 8,192 | off | 22.40 dB |
| 24,576 | on | 23.65 dB |

From 8,192 Gaussians, density control is worth 1.2 dB, and 0.2 of that is `ahead`. The last row
starts with every row full, and there it has little to do. COLMAP found 136,029 points here, more
than we have rows for, so we could start that way. A scene with fewer points, or a model with
more Gaussians than points, could not. The paper starts from these same points and ends with
millions of Gaussians, and nearly all of them come from cloning and splitting.

Room alone does not make the model grow well. With 49,152 rows, a start from 8,192 ended at
23.6 dB again, and one with every row full at 24.0. The settings above are those that worked best
for 24,576 rows, and we have not tuned them for more.

Another run prints slightly different numbers. A Gaussian collects slopes from every tile it
reaches, the GPU adds them in whatever order they arrive, and floats round differently in a
different order.

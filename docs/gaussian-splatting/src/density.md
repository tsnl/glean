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

```lean
{{#include ../../../examples/Splat/Density.lean:fate}}
```

A Gaussian under a strong pull is cloned if it is small, and split if it is large:

- A small one is in the right place but is not enough on its own. A **clone** adds a second
  Gaussian just like it, and training moves the two apart.
- A large one covers too much. A **split** replaces it with two Gaussians, each 1.6 times
  smaller, at random points inside the one they replace.

`large` is a length: a hundredth of the way from the middle of the scene to its farthest
camera, which is close to the paper's. `pull` depends on the size of the photographs and on
how the loss is weighted, and we set ours by trial.

## Doing it

Density control is full of decisions made one row at a time, and it runs only sixteen times in
our 3000 steps. So it is written in plain Lean, on the CPU, on the numbers that the training
loop holds between steps anyway.

First a plan: what will each row hold afterwards?

```lean
{{#include ../../../examples/Splat/Density.lean:plan}}
```

`free` lists the rows that are unused or about to be dropped, and `growing` the Gaussians that
will be cloned or split. Each growing Gaussian is paired with a free row for its copy or its
second half. If the free rows run out, the remaining ones simply stay as they are.

Then the plan is carried out:

```lean
{{#include ../../../examples/Splat/Density.lean:densify}}
```

`rowOf` reads one row of a table as plain floats and `withRows` builds a table from a function
that gives each row. With those, `Density.apply`

1. decides the fate of every row and makes the plan,
2. draws a random offset for each half of a split, from the shape of the Gaussian being split,
3. builds the new table: every row copies its source, the halves are moved and shrunk, and the
   rows that hold nothing are marked unused,
4. clears the optimizer's running averages for every new Gaussian, which should not inherit the
   history of the one it came from.

The same `PyTree.map` that Glean uses to walk a structure of tensors walks the structure of
tables here, so one line moves the rows of all five fields.

## When

```lean
{{#include ../../../examples/Splat.lean:control}}
```

A run of the [last chapter](training.md) adds up each Gaussian's pull over its hundred steps.
That is why a run is a hundred steps long: density control works on the host, between runs, so
the Gaussians have to come back for it. A round divides the sums by a hundred, which gives the
mean pull over the run. Rounds start once the first Gaussians have settled, and stop two thirds
of the way through, so that the last thousand steps polish a fixed set.

## What it is worth

To watch density control work, start it short. With `initial := 8192`, a third of the rows, the
log of a run shows the number of Gaussians growing:

```text
step 300: loss 0.223603, 8192 Gaussians (5281 ms)
step 400: loss 0.209187, 8832 Gaussians (7053 ms)
step 500: loss 0.121306, 9379 Gaussians (8807 ms)
step 600: loss 0.134522, 9899 Gaussians (10563 ms)
...
step 1800: loss 0.073323, 16169 Gaussians (31693 ms)
step 1900: loss 0.101381, 16721 Gaussians (33459 ms)
step 2000: loss 0.096778, 16721 Gaussians (35151 ms)
```

Each round drops the Gaussians that have faded, and clones or splits those under a strong pull.
The balance is about five hundred more each time, and the sixteen rounds double what training
started with. The loss jumps about from line to line because each is the loss of one
photograph, and some photographs are harder than others.

Those rounds are worth 0.4 dB. In one run each from 8,192 Gaussians, the held-out views of the
[next chapter](evaluation.md) scored 21.8 dB with density control and 21.4 dB without.

We do not start short, though. COLMAP found 136,029 points, and there are rows for 24,576
Gaussians, so there are more good places to start than rows to fill. Starting with every row
full scored 22.7 dB, and there the log shows 24,576 Gaussians on every line: a round can add
only as many as it drops. It still moves rows from Gaussians that have faded to places under a
strong pull, but in one run with it and one without, the scores were the same to within
0.05 dB.

So at this size, a good start does the work of density control. It is the other way round at
the paper's size. The paper starts from these same points and ends with millions of Gaussians,
and nearly all of them come from cloning and splitting.

Another run prints slightly different numbers. A Gaussian collects slopes from every tile it
reaches, the GPU adds them in whatever order they arrive, and floats round differently in a
different order.

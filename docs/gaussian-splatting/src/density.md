# Adding and removing Gaussians

Training so far can move a Gaussian, reshape it and recolor it. It cannot make a new one, and it
starts with 1024 of them at random places. Many sit in empty space, where they can only fade
away. The spheres, meanwhile, need far more Gaussians than land on them by chance, to draw sharp
edges and thin stripes.

*Density control* fixes both. Every hundred steps it looks at each Gaussian and does one of four
things: keep it, drop it, clone it, or split it in two.

## Where are more needed?

Dropping is easy to decide: a Gaussian whose opacity has fallen to almost nothing is doing no
work.

Where to add is subtler. The idea of the original paper is to watch how hard the loss *pulls*
on each Gaussian's position. A Gaussian that sits in the right place, among enough neighbours,
is pulled only a little, because the image around it is nearly right. Now picture one large
blob over a region that should hold a sharp edge. Every photograph asks it to move, one this
way and the next that way, and nowhere it could go would draw the edge. A strong pull that does
not let up, step after step, marks a place where one Gaussian is being asked to do the work of
several.

The training step already measures this. Its `pull` is the length of the three slopes along
the Gaussian's centre: `(dot gradient.means gradient.means).sqrt`. A length has no direction,
and that matters. One photograph may pull a blob left and the next may pull it right. Averaging
the slopes themselves would let those cancel. Averaging their lengths keeps how hard the
Gaussian was pulled each time.

This costs nothing extra. The slopes along the centres are part of the gradient that the step
computes anyway.

## A fixed number of rows

Shapes are fixed, so the GPU's table has `capacity` rows from the start, 4096 of them, whether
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

The training loop of the [last chapter](training.md) adds up each Gaussian's pull step by step,
and starts the sums again every hundred steps. A round of density control divides them by a
hundred, which gives the mean pull since the round before. Rounds start once the first
Gaussians have settled, and stop two thirds of the way through, so that the last thousand steps
polish a fixed set.

The log of a run shows the table filling up:

```text
step 300: loss 0.046145, 1024 Gaussians (5190 ms)
step 400: loss 0.035963, 409 Gaussians (6942 ms)
step 500: loss 0.025696, 744 Gaussians (8634 ms)
step 600: loss 0.012071, 1406 Gaussians (10369 ms)
step 700: loss 0.010022, 2582 Gaussians (12020 ms)
step 800: loss 0.007547, 4071 Gaussians (13690 ms)
step 900: loss 0.007751, 4096 Gaussians (15434 ms)
```

The first round, at step 400, drops the Gaussians that had faded in empty space, which was more
than half of them. After that their number nearly doubles each round, until every row is in use.

Another run prints slightly different numbers. A Gaussian collects slopes from every tile it
reaches, the GPU adds them in whatever order they arrive, and floats round differently in a
different order.

In the [training](training.md) chapter's strip of pictures, this is what happens between the
third picture and the fourth.

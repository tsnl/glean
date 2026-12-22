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

Where to add is subtler. The original paper's answer is to watch how hard the loss *pulls each
splat across the screen*. Picture one large blob covering a region that should hold an edge.
The pixels on one side want it to move left, and those on the other want it to move right. The
blob cannot do both, so it stays, with a large slope on its position step after step. A blob
that sits in the right place, among enough neighbours, feels only a small pull. So a large pull,
averaged over many steps, marks a place where the model needs more pieces.

That pull is the slope of the loss along the splat's position on screen: its `x` and `y`
columns in the splat table.

## Slopes along things that are not parameters

Here is a problem. `valueAndGrad` gives slopes along the *parameters*: the numbers of the
Gaussians. A splat's place on the screen is not one of them. It is computed along the way,
inside `project`.

The fix is to add zero. This is the structure from the [training](training.md) chapter:

```lean
{{#include ../../../examples/Splat/Train.lean:probed}}
```

`shotLoss` adds `nudge` to the splat table before it draws, and `trainingStep` always passes a
`nudge` of zeros. Adding zeros changes no image. But `nudge` is a parameter, so `valueAndGrad`
reports the slope of the loss along each of its entries. Moving an entry of `nudge` is the same
as moving the splat number it is added to. So the slope along the zero *is* the slope along the
splat's number.

`trainingStep` reads the `x` and `y` columns of that gradient, and the pull is their length:

```lean
{{#include ../../../examples/Splat/Train.lean:pull}}
```

`Column.x.ctorIdx` is the position of `x` among the columns, and `slice` takes two columns from
there: `x` and `y`.

This costs nothing extra. Those slopes were on the way back to the Gaussians anyway.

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

Between rounds, the training loop adds up each Gaussian's pull, and a round uses the average.
Rounds start once the first Gaussians have settled, and stop two thirds of the way through, so
that the last thousand steps polish a fixed set.

The log of a run shows the table filling up:

```text
step 300: loss 0.044390, 1024 Gaussians (5029 ms)
step 400: loss 0.036455, 480 Gaussians (6684 ms)
step 500: loss 0.021663, 861 Gaussians (8317 ms)
step 600: loss 0.011189, 1644 Gaussians (10015 ms)
step 700: loss 0.009013, 2900 Gaussians (11688 ms)
step 800: loss 0.007300, 4096 Gaussians (13423 ms)
```

The first round, at step 400, drops the Gaussians that had faded in empty space, which was more
than half of them. After that their number nearly doubles each round, until every row is in use.

In the [training](training.md) chapter's strip of pictures, this is what happens between the
third picture and the fourth.

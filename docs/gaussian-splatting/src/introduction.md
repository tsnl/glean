# Introduction

*3D Gaussian splatting* turns photographs of a scene into a model of it that can be drawn from
any viewpoint. The model is a cloud of soft, colored blobs called Gaussians. Training starts
from a rough cloud of them. It moves, stretches and recolors them, adds some and removes
others, until pictures of the blobs look like the photographs.

This book builds all of it, step by step, in Lean with Glean: the renderer, the training, and
the evaluation. Here is where we will end up.

![Four views of a truck drawn by the trained model](images/held-out.png)
![The same four views, as photographs](images/held-out-truth.png)

The top row is drawn by the model this book trains, from four viewpoints it was never shown.
The bottom row is the photographs that were taken from those viewpoints. They are from
[Tanks and Temples](https://www.tanksandtemples.org) by Knapitsch, Park, Zhou and Koltun (2017,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), made smaller. The pictures of the truck
in this book, photographs and drawings alike, are under that licence too. The
[first chapter](scene.md) says more about them.

## What we will build

1. [Photographs](scene.md) of a real scene, and where each was taken from.
2. [The model](gaussians.md): a table of numbers, one row per Gaussian.
3. A renderer that [projects](projection.md) each Gaussian onto the screen as a *splat*, and
   [blends](rendering.md) the splats into an image.
4. [Tiles](tiles.md), which make that renderer fast enough to train thousands of Gaussians.
5. A [loss](loss.md) that says how far an image is from a photograph, and a
   [training step](training.md) that changes the Gaussians to make it smaller.
6. [Density control](density.md), which adds Gaussians where there are too few and drops the
   ones that have faded.
7. An [evaluation](evaluation.md) on views held back from training.

## One forward pass

The usual implementations of Gaussian splatting write the renderer twice. One version turns
Gaussians into pixels. A second, written by hand to match the first line by line, turns the
error at the pixels back into a change for every number of every Gaussian. That second version
is most of the work, and the easiest part to get wrong.

We write only the way forward. Every function in this book computes forward: from Gaussians to
an image, and from an image to a loss. Glean's `valueAndGrad` derives the way back. The book
even has two renderers, a simple one and a fast one, and neither has a backward twin. The
[training](training.md) chapter takes the gradient of whichever one it is handed.

## Three things to know about Glean

**A tensor is a value in a program that has not run yet.** A `Tensor .f32 #[n, 3]` is a table of
`n` rows of 3 32-bit floats. Lean functions over tensors do not compute numbers when Lean runs
them. They build a program, which Glean later compiles for a GPU. The shape is part of the type,
so adding a `#[n, 3]` to a `#[n, 4]` is a type error, found before anything runs.

**A structure of tensors has a parameter `F`.** Our model is a structure, `Gaussians n F`, whose
fields are tables. With `F := Tensor` it is the model inside a program that is being built.
With `F := HostData` it is the same structure holding real numbers, and with `F := Data` it holds
numbers that may be on the GPU instead.
`deriving PyTree` is what lets Glean walk the fields either way.

**`compile` turns a function into something to call.** Given `f : I Tensor → O Tensor`,
`backend.compile f` builds the program once, compiles it, and gives back a function
`I Data → IO (O Data)`: numbers in, numbers out. Numbers go to the GPU by themselves, and what comes
out stays there, so that it can go into the next call as it is. `read` brings it back to look at.

## Running it

`nix-shell` at the root of the repository provides the tools. Then:

```sh
examples/fetch-truck.sh
lake build splat
.lake/build/bin/splat
```

The first line downloads the photographs, which the [first chapter](scene.md) describes. The
last trains for 3000 steps, prints its progress, and writes the pictures in this book to
`out/`. A first argument sets another number of steps, which is rounded up to a thousand, and
a second another directory. On an NVIDIA RTX 5090 the 3000 steps take 38 seconds, and the
model reaches a PSNR of 22.6 dB on the held-out views. The last chapters explain what that
means.

Every block of Lean in this book is included from the program that made these pictures:
`examples/Splat.lean`, and the modules under `examples/Splat/`. Most chapters cover one module.

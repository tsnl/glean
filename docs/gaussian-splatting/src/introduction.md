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
chapter on [photographs](scene.md) says more about them.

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

**A tensor is part of a program, and a buffer holds numbers.** A `Tensor Γ .f32 #[n, 3]` stands for
a table of `n` rows of 3 32-bit floats, in a program that has not run yet. It holds no numbers.
Lean functions over tensors build that program, which Glean later compiles for a GPU. A
`Buffer .f32 #[n, 3]` is such a table with its numbers, in the GPU's memory. The shape is part of
the type, so adding a `#[n, 3]` to a `#[n, 4]` is a type error, found before anything runs.

The `Γ` says where in the program the tensor is: inside which loops, for one. Our functions work
anywhere, so each file starts with `variable {Γ : Context}`, and Lean fills it in.

**A structure of tensors has a parameter `F`.** Our model is a structure, `Gaussians n F`, whose
fields are tables. With `F := Tensor Γ` it is the model inside a program that is being built. With
`F := Buffer` it is the same structure holding real numbers. `deriving PyTree` is what lets Glean
walk the fields either way.

**`compile` turns a function into something to call.** Given `f : I (Tensor Γ) → O (Tensor Γ)`,
`device.compile f` builds the program once, compiles it, and gives back a function `I Buffer → IO
(O Buffer)`: numbers in, numbers out. What comes out stays on the GPU, so that it can go into the
next call as it is. `device.upload` makes a buffer of an ordinary Lean vector, and `read` makes a
vector of a buffer.

The [next chapter](getting-started.md) gets the photographs and runs the whole program.

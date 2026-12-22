# From the world to the screen

A camera does not see a 3D blob. It sees a flat, fuzzy ellipse on its image: a *splat*. This
chapter computes the splat of every Gaussian: where its centre lands, what shape it has there,
and how far ahead of the camera it is.

## The camera

```lean
{{#include ../../../examples/Splat/Project.lean:camera}}
```

A camera is a rotation and a translation. Together they change coordinates, from the world's to
the camera's own: x to its right, y down, z the way it looks. A pose from the last chapter gives
both directly. The rows of the rotation are the camera's right, down and ahead, and the
translation moves the camera's position to the origin:

```lean
{{#include ../../../examples/Splat/Project.lean:poseCamera}}
```

## Where the centre lands

Once a point is in the camera's coordinates, at `(x, y, z)`, perspective is one division. Things
twice as far look half as big:

```text
pixel x = focal · x / z + width / 2
pixel y = focal · y / z + height / 2
```

Adding half the width and height puts the point the camera looks at in the middle of the image.

![A camera, its image, and a point ahead of it and to one side](images/perspective.svg)

The picture looks down on the camera from above. The image sits `focal` ahead of it. A point
that is `z` ahead and `x` to the side is seen along the blue line, which crosses the image
`focal · x / z` from its middle: the small triangle and the large one have the same shape.

## What shape it has

A blob has an extent, and perspective bends it. But a Gaussian is small, and up close
perspective is nearly a straight-line map. A small step `(dx, dy, dz)` away from the centre
moves the image by about `J · (dx, dy, dz)`, where `J` holds the slopes of the two formulas
above:

```text
J = [ focal / z      0        −focal · x / z² ]
    [    0        focal / z   −focal · y / z² ]
```

The last chapter gave each blob three axes, the columns of `M`. We turn them into the camera's
coordinates with its rotation `W`, and push them through `J`. That leaves three 2D vectors on
the screen, the columns of a 2 × 3 matrix:

```text
T = J · W · M
```

The splat is the flat blob that those three vectors span. Its spread is described by three
numbers, which come from the two rows of `T`:

```text
varianceX  = row₀ · row₀      how wide it is
varianceY  = row₁ · row₁      how tall it is
covariance = row₀ · row₁      how much it leans
```

To draw the splat we will ask, for a pixel `(dx, dy)` away from its centre, how far that is
*measured in the splat's own widths*. That takes the inverse of the 2 × 2 matrix
`[[varianceX, covariance], [covariance, varianceY]]`, which is simple enough to write by hand:

```text
determinant = varianceX · varianceY − covariance²
a =  varianceY  / determinant
b = −covariance / determinant
c =  varianceX  / determinant

distance = a · dx² + 2 · b · dx · dy + c · dy²
```

At `distance = 1` the pixel is one standard deviation from the centre, at 4 it is two, and at 9
it is three.

## The splat table

A splat is twelve numbers, and we name them:

```lean
{{#include ../../../examples/Splat/Project.lean:column}}
```

`splatTable` takes a function that gives the values of each column and stacks them into one
table with a row per splat. Keeping a splat's numbers in one row pays off later: sorting the
splats, or picking the ones a tile needs, moves whole rows at once.

Two small numbers decide whether a Gaussian is drawn at all:

```lean
{{#include ../../../examples/Splat/Project.lean:drawn}}
```

And here is the projection, start to finish:

```lean
{{#include ../../../examples/Splat/Project.lean:project}}
```

It follows the sections above in order, with three details added.

- **`+ 0.3`.** Each variance gets 0.3 added, so every splat is at least about a pixel wide. A
  Gaussian much smaller than a pixel could otherwise slip between pixel centres and vanish.
- **`depth`.** The divisions use the depth clamped to at least `near`, so that a Gaussian at or
  behind the camera cannot divide by zero. Such a Gaussian is not drawn: `drawn` is 0 for it,
  and so its opacity is 0. The same goes for one that is too faint to change a pixel.
- **`reachX` and `reachY`.** Three standard deviations from its centre, a splat has faded to 1%
  of its opacity, and we treat it as ending there. These two columns are the half-width and
  half-height of the box around that ellipse. Only the [tiles](tiles.md) chapter uses them.

`matmul` multiplies two matrices, and `bmatmul` multiplies a batch of them, here one per
Gaussian. `broadcast #[n]` repeats the camera's one rotation for every Gaussian.

We now have, for each Gaussian, where it is on screen, what shape it has there, how opaque and
what color it is, and how far away. The next chapter turns the table into an image.

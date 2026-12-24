# From the world to the screen

A camera does not see a 3D blob. It sees a flat, fuzzy ellipse on its image: a *splat*. This
chapter computes the splat of every Gaussian: where its centre lands, what shape it has there,
and how far ahead of the camera it is.

## Where the centre lands

We saw [what a camera does](scene.md#what-a-camera-is) to one point. A rotation and a translation
take it to the camera's own coordinates, `(x, y, z)`, and then perspective is one division:

```text
pixel x = focalX · x / z + centreX
pixel y = focalY · y / z + centreY
```

Here the points are the centres of the Gaussians, all at once: `n` rows of three numbers.

## What shape it has

A blob has an extent, and perspective bends it. But a Gaussian is small, and up close
perspective is nearly a straight-line map. A small step `(dx, dy, dz)` away from the centre
moves the image by about `J · (dx, dy, dz)`, where `J` holds the slopes of the two formulas
above:

```text
J = [ focalX / z      0         −focalX · x / z² ]
    [     0       focalY / z    −focalY · y / z² ]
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
{{#include ../../../examples/Splat/Project.lean:attribute}}
```

`splatTable` takes a function that gives the values of each attribute and stacks them into one
table, with a row per splat and a column per attribute. Keeping a splat's numbers in one row pays
off later: sorting the splats, or picking the ones a tile needs, moves whole rows at once.

Two small numbers decide whether a Gaussian is drawn at all:

```lean
{{#include ../../../examples/Splat/Project.lean:drawn}}
```

And here is the projection, start to finish:

```lean
{{#include ../../../examples/Splat/Project.lean:project}}
```

It follows the sections above in order, with four details added. `seenFrom` has a name of its own
because training asks for it too. `frame` is the size of the image in pixels, 256 by 144 here, and
only `held` uses it.

- **`+ 0.3`.** Each variance gets 0.3 added, so every splat is at least about a pixel wide. A
  Gaussian much smaller than a pixel could otherwise slip between pixel centres and vanish.
- **`depth`.** The divisions use the depth clamped to at least `near`, so that a Gaussian at or
  behind the camera cannot divide by zero. Such a Gaussian is not drawn: `drawn` is 0 for it,
  and so its opacity is 0. The same goes for one that is too faint to change a pixel.
- **`held`.** The straight-line map `J` is good for a Gaussian that the camera looks toward. For
  one far off to the side it is not: the last column of `J` grows without bound there, and
  stretches the splat across thousands of pixels, right over the image that its centre is
  nowhere near. So that column is computed as if the Gaussian were at most a little past the
  edge of the image: 1.3 times as far from the centre as the edge is, the same bound as the
  paper's implementation uses. Our cameras stand in the middle of the scene, with Gaussians on
  every side of them, so this matters.
- **`reachX` and `reachY`.** Three standard deviations from its centre, a splat has faded to 1%
  of its opacity, and we treat it as ending there. These two attributes are the half-width and
  half-height of the box around that ellipse. Only the [tiles](tiles.md) chapter uses them.

`matmul` multiplies two matrices, and `bmatmul` multiplies a batch of them, here one per
Gaussian. `broadcast #[n]` repeats the camera's one rotation for every Gaussian, and `ofEach`
does the same for one of its two focal lengths, or one coordinate of its centre.

We now have, for each Gaussian, where it is on screen, what shape it has there, how opaque and
what color it is, and how far away. The next chapter turns the table into an image.

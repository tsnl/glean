# Blending splats into an image

We have a table of splats. To make an image, each pixel asks every splat two questions: how
strongly do you cover me, and what is in front of you?

## Nearest first

What is in front matters, so we put the splats in order, the nearest to the camera first.

```lean
{{#include ../../../examples/Splat/Render.lean:sort}}
```

Three operations from Glean's standard library do the work:

- `sortKey` turns each depth, a float, into an unsigned integer, such that the integers are in
  the same order as the floats.
- `argsort` sorts those integers and returns the order, not the sorted values: the row of the
  nearest splat, then of the next, and so on.
- `take` picks rows of the table in that order.

## Front to back

Follow one pixel. Each splat covers it by some fraction, its *alpha*: the splat's opacity, times
how much the splat has faded at this pixel.

```text
alpha = opacity · exp(−½ · distance)
```

`distance` is the one from the last chapter: how far the pixel is from the splat's centre, in
the splat's own widths.

The nearest splat gives the pixel `alpha` of its color and lets `1 − alpha` of the light behind
it through. The next one can only color what the first let through, and so on back. So each
splat's share of the pixel is

```text
reaching = (1 − alpha) of every splat in front of this one, multiplied together
weight   = alpha · reaching
```

and the pixel's color is the sum of each splat's color times its weight. Whatever no splat
claimed shows the background.

For example, take three splats that each cover a pixel by half. The first gets a weight of 0.5.
The second gets half of the half that is left, 0.25. The third gets 0.125. The last 0.125 is
background.

![One pixel looking through three splats at the background](images/blending.svg)

```lean
{{#include ../../../examples/Splat/Render.lean:weights}}
```

`reaching` is the only part that needs care. For each splat we need a product over all the
splats before it, and there is one such product for every splat and every pixel. `before .add
axis` is that for a sum: along `axis`, each element becomes the sum of the ones before it. Along a
line of values `a, b, c` it gives `0, a, a + b`. A product is the exponential of a sum of
logarithms, and a sum has the simpler slopes: each value counts as much as any other, where in a
product each counts as much as all the others multiplied.

`minimum 0.99` keeps any one splat from blocking a pixel completely, so that what is behind it
always shows a little. That will matter when we train: a splat that is fully hidden has nothing
to learn from.

`weights` does not fix a shape. It works on any arrangement of splats and pixels, as long as it
is told which axis orders the splats. We will use it twice, in two arrangements.

## From weights to colors

```lean
{{#include ../../../examples/Splat/Render.lean:composite}}
```

`total` sums along the axis that orders the splats, which leaves one number per pixel. A pixel's
red is the total of each splat's red times its weight, plus the background's share: the part of
the pixel that no splat claimed, `1 − total weight`. Green and blue go the same way, and `stack`
puts the three side by side along a new last axis.

The background is white. That suits our photographs, whose sky is an even white: no Gaussian
has to paint it.

The result type says the same thing as a shape: the shape that came in, without the splats'
axis, and with a new last axis of length 3.

## Every pixel looks at every splat

The simplest arrangement is a block of `n × height × width` numbers: for each splat, a whole
image.

```lean
{{#include ../../../examples/Splat/Render.lean:render}}
```

`splat attr` takes one attribute of the sorted splats and repeats it across the image, so that
every pixel has every splat's numbers at hand. `coordinate shape axis` is a tensor in which
each element holds its own position along `axis`, which here gives each pixel its x and its y.
Adding 0.5 moves from a pixel's corner to its middle.

Then `weights` and `composite` run along axis 0, the splats, and what is left is an image.

Here is a first picture. It shows the Gaussians that training starts with, which the
[training](training.md) chapter makes: a small, faint one at each of 8,192 of the points that
COLMAP found.

![A truck as a cloud of faint dots](images/first.png)

This renderer is short, and it is correct. It is also wasteful, since most splats are nowhere
near most pixels. With room for 24,576 Gaussians and a 256 × 144 image it computes 900 million
weights, nearly all of them next to nothing. The next chapter fixes that.

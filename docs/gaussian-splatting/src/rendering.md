# Blending splats into an image

We have the splats. To make an image, each pixel asks every splat two questions: how
strongly do you cover me, and what is in front of you?

## Nearest first

What is in front matters, so we put the splats in order, the nearest to the camera first.

```lean
{{#include ../../../examples/Splat/Render.lean:sort}}
```

`argsort` sorts whole numbers and returns the order, not the sorted values: the number of the
nearest splat, then of the next, and so on. It wants the numbers below a power of two, here `2 ^
31`. The depths are floats, but floats that are not negative are in the same order as their bits,
read as whole numbers. `bitcast` reads them so. What is behind the camera is not drawn, and it
does not matter where it goes.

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

What one sees of some splats, then, is a color and how much light they let through. Call that a
*layer*. One layer in front of another makes a layer again:

```lean
{{#include ../../../examples/Splat/Render.lean:layer}}
```

A `Folding` says how to make one of two, and what is nothing at all: a clear layer, which adds no
color and lets all light through. It does not matter which neighbours are put together first, as
long as they stay in order. That lets Glean split a long list into parts, and work on these at
once.

A single splat, at one point of the image, is such a layer:

```lean
{{#include ../../../examples/Splat/Render.lean:at}}
```

`minimum _ 0.99` keeps any one splat from blocking a pixel completely, so that what is behind it
always shows a little. That will matter when we train: a splat that is fully hidden has nothing
to learn from.

The color of a pixel is the fold of the splats that it looks at, and the background by what light
is left:

```lean
{{#include ../../../examples/Splat/Render.lean:shade}}
```

`list` has the numbers of the splats, the nearest first. A `Seq` is a list that is as long as the
data says: here `map` makes one of layers of one of numbers, and `fold` puts them together.
`shade` does not ask where the list comes from. We will give it two different ones.

The background is white. That suits our photographs, whose sky is an even white: no Gaussian
has to paint it.

## Every pixel looks at every splat

The simplest list is that of all splats, in order:

```lean
{{#include ../../../examples/Splat/Render.lean:render}}
```

`for y x => ...` is the image: it says what the pixel in row `y` and column `x` is. Adding 0.5
moves from a pixel's corner to its middle.

Here is a first picture. It shows the Gaussians that training starts with, which the
[training](training.md) chapter makes: a small, faint one at each of 8,192 of the points that
COLMAP found.

![A truck as a cloud of faint dots](images/first.png)

This renderer is short, and it is correct. It is also wasteful, since most splats are nowhere
near most pixels. With room for 24,576 Gaussians and a 256 × 144 image it computes 900 million
layers, nearly all of them clear. The next chapter fixes that.

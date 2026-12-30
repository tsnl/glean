# Tiles

The renderer of the [last chapter](rendering.md) lets every pixel look at every splat. Most of
that work is wasted. A splat fades to nothing a few pixels from its centre, and the projection
already told us how far it reaches: `reachX` and `reachY`.

So we cut the image into small square *tiles*. For each tile we list the splats whose box
touches it, and then the pixels of a tile look only at the splats on their tile's list.

![A grid of tiles, one splat, and the box around it](images/tiles.svg)

The dashed box is how far the splat reaches. It goes on the lists of the six shaded tiles, and
no other tile looks at it.

```lean
{{#include ../../../examples/Splat/Tiles.lean:tiles}}
```

Tiles are numbered row by row. The remainder of a tile's number by the number of tiles across is
the tile's column, the quotient is its row, and each of them times the tile's size is an edge. Our
image has 32 × 18 tiles of 8 × 8 pixels.

## Which splats reach which tile

```lean
{{#include ../../../examples/Splat/Tiles.lean:lists}}
```

`Rows.of` asks a question for each tile and each splat, and gives each tile the list of those for
which the answer is 1. The splats are asked about in order, nearest first, so each list is nearest
first too.

- `left` and `top` are the tile's edges, and the right and bottom ones are one tile's size further.
- Two boxes overlap when each starts before the other ends, along x and along y. `lt` gives 1
  or 0, so multiplying the four comparisons is an "and".
- The last comparison drops the splats that the projection decided not to draw.

The lists have different lengths, which depend on the data. `Rows` keeps them one behind another
in one long array, with where each starts and how long it is. To make them, `Rows.of` counts: a
splat goes to the place that says how many answers before its own were 1, over all tiles. Those
counts are a running sum, which a GPU can work out in a few passes. `lists.row tile` is the list
of a tile again.

### How long a list can be

Memory is set aside when a program is built, so the long array has a fixed `room`: ours is for
262,144 pairs of a tile and a splat. What does not fit is left out. And a pixel looks at no more
than `most` splats of its tile's list, the nearest 512, so that a thread knows how much it may
have to remember when we train.

These are the settings of the tutorial that can fail visibly. With too few splats, those on a
crowded tile do not add up to an opaque surface, and the background shows through in tile-shaped
patches. In one trial on this scene, a tile was reached by about a hundred splats, and a crowded
one by several hundred. In another, with 256 of them at most, about one tile in ten had more, and
the held-out views scored 0.5 dB lower than with 512.

## Drawing the tiles

```lean
{{#include ../../../examples/Splat/Tiles.lean:renderTiles}}
```

`drawn` has the pixels tile by tile. A pixel is at its tile's corner plus its own place in the
tile, which comes from its number there: the remainder by the tile's size is how far across it is,
and the quotient is how far down. `shade` is the function of the last chapter, with a shorter
list.

An image is row by row, so the last two lines put it together: for the pixel in row `y` and column
`x`, they work out which tile it is in and where in that tile, and read it there.

`renderTiles size tiles` has the same type as `render size`: splats in, an image out. Whatever
draws with one can draw with the other.

The two do not draw exactly the same image. A splat still adds a little outside its box, and
the tiled renderer leaves that out. The test suite draws a small scene both ways, and no pixel
differs by more than 0.2% of the range from black to white.

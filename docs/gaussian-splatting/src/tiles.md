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

Tiles are numbered row by row. `corner` turns a tile's number into the pixel where that tile
starts. The remainder by the number of tiles across is the tile's column, the quotient is its
row, and each of them times the tile's size is an edge. It takes tile numbers in a tensor of
any shape, because we will ask for corners in two arrangements.

Our image has 32 × 18 tiles of 8 × 8 pixels, and each tile has room for 512 splats. Drawing
takes 576 tiles × 512 splats × 64 pixels, about 19 million weights, where the simple renderer
needed 900 million. And the tiled count does not grow when Gaussians are added.

## Which splats reach which tile

```lean
{{#include ../../../examples/Splat/Tiles.lean:lists}}
```

This builds a table with a row per tile and a column per splat, holding 1 where the splat's box
overlaps the tile and 0 where it does not.

- `coordinate` along axis 0 gives every entry of that table its row, which is its tile's number,
  and `corner` turns that into the tile's left and top edges. The right and bottom edges are
  one tile's size further.
- Two boxes overlap when each starts before the other ends, along x and along y. `lt` gives 1
  or 0, so multiplying the four comparisons is an "and".
- The last comparison drops the splats that the projection decided not to draw.

Then `nonzeroIndices` turns each row of ones and zeros into a list: the positions of its first
`capacity` ones, in order, followed by -1 where the list is shorter. The splats were already
sorted, nearest first, so each tile's list is nearest first too.

### Why a fixed capacity

The shapes in a Glean program are fixed when it is built. A tile cannot have a list "as long as
it needs", because that would be a shape that depends on the data. Instead every tile has
`capacity` slots. If more splats than that reach a tile, the farthest are left off its list.

This is the one setting of the tutorial that can fail visibly. With too small a capacity, the
splats on a crowded tile's list do not add up to an opaque surface, and the background shows
through in tile-shaped patches. In one trial on this scene, a tile was reached by about a
hundred splats, and a crowded one by several hundred. In another, with 256 slots, about one
tile in ten was overfull, and the held-out views scored 0.5 dB lower than with 512.
Implementations that are free to use lists of any length sort one long list of (tile, splat)
pairs instead, and have no such limit.

## Drawing the tiles

```lean
{{#include ../../../examples/Splat/Tiles.lean:draw}}
```

`sorted.take` with a table of indices gives a table of rows: for every tile, and every slot on
its list, the twelve numbers of that splat. A slot that holds -1 takes a row of zeros. That is a
splat with no opacity, which draws nothing.

From there it is the renderer we know, in a new arrangement: the tiles along axis 0, the splats
on a tile's list along axis 1, and the tile's pixels along axis 2. `splat attr` spreads an
attribute across a tile's pixels. A pixel is at its tile's corner plus its own place in the tile,
which comes from its number there: the remainder by the tile's size is how far across it is, and
the quotient is how far down. `weights` and `composite` are the functions of the last chapter,
told that the splats are along axis 1 this time.

## Putting the image back together

`drawTiles` gives the pixels tile by tile. An image is row by row.

```lean
{{#include ../../../examples/Splat/Tiles.lean:untile}}
```

For each element of the image, we work out which tile it is in and where in that tile, and
`gather` fetches it. `gather` reads one element for each index it is given, counting through
the source row by row.

The whole renderer is then three steps: sort, draw the tiles, reassemble.

```lean
{{#include ../../../examples/Splat/Tiles.lean:renderTiles}}
```

`renderTiles imageSize tiles` has the same type as `render imageSize`: a table of splats in, an
image out. Whatever draws with one can draw with the other.

The two do not draw exactly the same image. A splat still adds a little outside its box, and
the tiled renderer leaves that out. The test suite draws a small scene both ways, and no pixel
differs by more than 0.2% of the range from black to white.

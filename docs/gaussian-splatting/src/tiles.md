# Tiles

The renderer of the [blending](rendering.md) chapter lets every pixel look at every splat. Most
of that work is wasted. A splat fades to nothing a few pixels from its centre, and the
projection already told us how far it reaches: `reachX` and `reachY`.

So we cut the image into small square *tiles*. For each tile we list the splats whose box
touches it, and then the pixels of a tile look only at the splats on their tile's list.

```lean
{{#include ../../../examples/Splat/Tiles.lean:tiles}}
```

Our image has 16 × 16 tiles of 8 × 8 pixels, and each tile has room for 256 splats. Drawing
takes 256 tiles × 256 splats × 64 pixels, about 4 million weights, where the simple renderer
needed 67 million for 4096 Gaussians. And the tiled count does not grow when Gaussians are
added.

## Which splats reach which tile

```lean
{{#include ../../../examples/Splat/Tiles.lean:lists}}
```

This builds a table with a row per tile and a column per splat, holding 1 where the splat's box
overlaps the tile and 0 where it does not.

- `tile` is each tile's number. Dividing it by the number of tiles across gives the tile's row,
  and the remainder gives its column, and from those come its four edges in pixels.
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
through in tile-shaped patches. For this scene 96 slots were too few and 256 are plenty.
Implementations that are free to use lists of any length sort one long list of (tile, splat)
pairs instead, and have no such limit.

## Drawing the tiles

```lean
{{#include ../../../examples/Splat/Tiles.lean:draw}}
```

`sorted.take` with a table of indices gives a table of rows: for every tile, and every slot on
its list, the twelve numbers of that splat. A slot that holds -1 takes a row of zeros. That is a
splat with no opacity, which draws nothing.

From there it is the renderer we know. `splat column` spreads a column across a tile's pixels.
The pixel coordinates come from the tile's number and the pixel's number within it. `weights`
is the same function as before, called with the splats along axis 1 now, since axis 0 counts
tiles. Three sums over the list give each pixel's color.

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

## The gradient comes along

Look at what changed. The new renderer builds lists with a scan, fetches rows by computed
indices, and stitches its output together with another indexed read. In a hand-differentiated
renderer, each of those would need its backward twin written and debugged.

Here, `renderTiles lens tiles` has the same type as `render lens`, so it goes where the
[training](training.md) chapter's `Renderer` goes, and `valueAndGrad` differentiates it. The
lists are whole numbers and carry no slope. `take` and `gather` hand slopes back to the elements
they read.

The test suite checks this on a small scene. The tiled image is within 0.2% of the simple one
at every pixel. The difference is the little that a splat adds outside its box. The slopes that
`valueAndGrad` reports match what happens to the loss when the numbers are actually moved. And
the gradients through the two renderers agree to within 1%.

With tiles, one training step on 4096 Gaussians takes about 17 ms on an RTX 5090. That includes
sending the Gaussians to the GPU and reading them back each step.

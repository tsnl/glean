import Splat.Render

open Glean Glean.Std

namespace Splat

-- ANCHOR: tiles
/-- How an image is cut into square tiles, each of which draws only the splats that reach it. -/
structure Tiles where
  /-- The side of a tile, in pixels. -/
  size : Nat
  /-- How many splats a tile draws at most: the nearest ones. -/
  capacity : Nat

def Tiles.across (tiles : Tiles) (imageSize : ImageSize) : Nat :=
  (imageSize.width + tiles.size - 1) / tiles.size

def Tiles.count (tiles : Tiles) (imageSize : ImageSize) : Nat :=
  tiles.across imageSize * ((imageSize.height + tiles.size - 1) / tiles.size)

def Tiles.pixels (tiles : Tiles) : Nat :=
  tiles.size * tiles.size

/-- The left and the top edge, in pixels, of the tile that each element of `tile` numbers. -/
def Tiles.corner
    {shape : Shape}
    (tiles : Tiles)
    (imageSize : ImageSize)
    (tile : Tensor .i32 shape)
  : Tensor .f32 shape × Tensor .f32 shape :=
  let across := fill _ (tiles.across imageSize).toInt32
  let size := fill _ tiles.size.toInt32
  ((tile % across * size).cast .f32, (tile / across * size).cast .f32)
-- ANCHOR_END: tiles

-- ANCHOR: reached
/--
Which of the splats that it asks each tile draws: where in its row of them the first `capacity`
are that are drawn at all and whose box reaches the tile, in order, and then -1. `splat` gives
each attribute of each splat that each tile asks.
-/
def reached
    {asked : Nat}
    (imageSize : ImageSize)
    (tiles : Tiles)
    (splat : GaussianAttribute → Tensor .f32 #[tiles.count imageSize, asked])
  : Tensor .i32 #[tiles.count imageSize, tiles.capacity] :=
  let (left, top) := tiles.corner imageSize (coordinate #[tiles.count imageSize, asked] 0)
  let size := fill _ tiles.size.toFloat.toFloat32
  let right := left + size
  let bottom := top + size
  let reaches :=
    (splat .x - splat .reachX).lt right * left.lt (splat .x + splat .reachX) *
      ((splat .y - splat .reachY).lt bottom * top.lt (splat .y + splat .reachY))
  (reaches * Tensor.lt 0 (splat .opacity)).nonzeroIndices tiles.capacity
-- ANCHOR_END: reached

-- ANCHOR: blocks
/-- Larger tiles, each of `side` by `side` of the tiles that draw, which list what those ask. -/
structure Blocks where
  /-- How many tiles there are along a side of a block. -/
  side : Nat
  /-- How many splats a block lists at most: the nearest ones. -/
  capacity : Nat

/-- The blocks of `tiles`, as tiles of their own. -/
def Tiles.grouped (tiles : Tiles) (blocks : Blocks) : Tiles :=
  { size := tiles.size * blocks.side, capacity := blocks.capacity }
-- ANCHOR_END: blocks

-- ANCHOR: within
/-- The tile of `blocks` that the corner is in of each tile that `tile` numbers. -/
def Tiles.within
    {shape : Shape}
    (tiles blocks : Tiles)
    (imageSize : ImageSize)
    (tile : Tensor .i32 shape)
  : Tensor .i32 shape :=
  let (left, top) := tiles.corner imageSize tile
  let size := fill _ blocks.size.toFloat.toFloat32
  (top / size).cast .i32 * fill _ (blocks.across imageSize).toInt32 + (left / size).cast .i32
-- ANCHOR_END: within

-- ANCHOR: lists
/--
For each tile, which of `sorted` it draws: the rows of the first `capacity` splats that reach it,
in order, and then -1. Each block asks every splat, and a tile asks only the splats that reach
the block that it is in.
-/
def tileLists
    {n : Nat}
    (imageSize : ImageSize)
    (blocks : Blocks)
    (tiles : Tiles)
    (sorted : Tensor .f32 #[n, GaussianAttribute.count])
  : Tensor .i32 #[tiles.count imageSize, tiles.capacity] :=
  let blocks := tiles.grouped blocks
  let every (attr : GaussianAttribute) : Tensor .f32 #[blocks.count imageSize, n] :=
    (component sorted attr.index).broadcast #[blocks.count imageSize]
  let near := reached imageSize blocks every
  let asked : Tensor .i32 #[tiles.count imageSize, blocks.capacity] :=
    near.take (tiles.within blocks imageSize (coordinate #[tiles.count imageSize] 0))
  let drawn := reached imageSize tiles fun attr => (component sorted attr.index).take asked
  -- Where each that it draws is among those that it asked, and from that its row.
  let tile := coordinate #[tiles.count imageSize, tiles.capacity] 0
  Tensor.select (drawn.lt 0) (-1) (asked.gather (tile * fill _ blocks.capacity.toInt32 + drawn))
-- ANCHOR_END: lists

-- ANCHOR: draw
/-- Each tile's pixels, row by row: every pixel of a tile looks at every splat of its list. -/
def drawTiles
    {n : Nat}
    (imageSize : ImageSize)
    (tiles : Tiles)
    (sorted : Tensor .f32 #[n, GaussianAttribute.count])
    (lists : Tensor .i32 #[tiles.count imageSize, tiles.capacity])
  : Tensor .f32 #[tiles.count imageSize, tiles.pixels, 3] :=
  let listed : Tensor .f32 #[tiles.count imageSize, tiles.capacity, GaussianAttribute.count] :=
    sorted.take lists
  let splat (attr : GaussianAttribute)
    : Tensor .f32 #[tiles.count imageSize, tiles.capacity, tiles.pixels] :=
    let values : Tensor .f32 #[tiles.count imageSize, tiles.capacity] := listed.pick 2 attr.index
    values.broadcastTrailing #[tiles.pixels]
  let (left, top) :=
    tiles.corner imageSize (coordinate #[tiles.count imageSize, tiles.capacity, tiles.pixels] 0)
  let pixel := coordinate #[tiles.count imageSize, tiles.capacity, tiles.pixels] 2
  let size := fill _ tiles.size.toInt32
  let pixelX := left + (pixel % size).cast .f32 + 0.5
  let pixelY := top + (pixel / size).cast .f32 + 0.5
  composite splat (weights splat pixelX pixelY 1) 1
-- ANCHOR_END: draw

-- ANCHOR: untile
/-- The image whose tiles are `drawn`: each of its pixels, from its place in its tile. -/
def untile
    (imageSize : ImageSize)
    (tiles : Tiles)
    (drawn : Tensor .f32 #[tiles.count imageSize, tiles.pixels, 3])
  : Tensor .f32 #[imageSize.height, imageSize.width, 3] :=
  let y := coordinate #[imageSize.height, imageSize.width, 3] 0
  let x := coordinate #[imageSize.height, imageSize.width, 3] 1
  let channel := coordinate #[imageSize.height, imageSize.width, 3] 2
  let size := fill _ tiles.size.toInt32
  let tile := y / size * fill _ (tiles.across imageSize).toInt32 + x / size
  let pixel := y % size * size + x % size
  drawn.gather ((tile * fill _ tiles.pixels.toInt32 + pixel) * 3 + channel)
-- ANCHOR_END: untile

-- ANCHOR: renderTiles
/-- The image of `splats`, drawn tile by tile. -/
def renderTiles
    {n : Nat}
    (imageSize : ImageSize)
    (blocks : Blocks)
    (tiles : Tiles)
    (splats : Tensor .f32 #[n, GaussianAttribute.count])
  : Tensor .f32 #[imageSize.height, imageSize.width, 3] :=
  let sorted := nearestFirst splats
  let lists := tileLists imageSize blocks tiles sorted
  untile imageSize tiles (drawTiles imageSize tiles sorted lists)
-- ANCHOR_END: renderTiles

end Splat

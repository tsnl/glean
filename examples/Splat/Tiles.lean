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
    (tile : Sym.Tensor .i32 shape)
  : Sym.Tensor .f32 shape × Sym.Tensor .f32 shape :=
  let across := fill _ (tiles.across imageSize).toInt32
  let size := fill _ tiles.size.toInt32
  ((tile % across * size).cast .f32, (tile / across * size).cast .f32)
-- ANCHOR_END: tiles

-- ANCHOR: lists
/--
For each tile, which of `sorted` it draws: the rows of the first `capacity` splats that are
drawn at all and whose box reaches the tile, in order, and then -1.
-/
def tileLists
    {n : Nat}
    (imageSize : ImageSize)
    (tiles : Tiles)
    (sorted : Sym.Tensor .f32 #[n, GaussianAttribute.count])
  : Sym.Tensor .i32 #[tiles.count imageSize, tiles.capacity] :=
  let splat (attr : GaussianAttribute) : Sym.Tensor .f32 #[tiles.count imageSize, n] :=
    (component sorted attr.index).broadcast #[tiles.count imageSize]
  let (left, top) := tiles.corner imageSize (coordinate #[tiles.count imageSize, n] 0)
  let size := fill _ tiles.size.toFloat.toFloat32
  let right := left + size
  let bottom := top + size
  let reaches :=
    (splat .x - splat .reachX).lt right * left.lt (splat .x + splat .reachX) *
      ((splat .y - splat .reachY).lt bottom * top.lt (splat .y + splat .reachY))
  (reaches * Rep.lt 0 (splat .opacity)).nonzeroIndices tiles.capacity
-- ANCHOR_END: lists

-- ANCHOR: draw
/-- Each tile's pixels, row by row: every pixel of a tile looks at every splat of its list. -/
def drawTiles
    {n : Nat}
    (imageSize : ImageSize)
    (tiles : Tiles)
    (sorted : Sym.Tensor .f32 #[n, GaussianAttribute.count])
  : Sym.Tensor .f32 #[tiles.count imageSize, tiles.pixels, 3] :=
  let listed : Sym.Tensor .f32 #[tiles.count imageSize, tiles.capacity, GaussianAttribute.count] :=
    sorted.take (tileLists imageSize tiles sorted)
  let splat (attr : GaussianAttribute)
    : Sym.Tensor .f32 #[tiles.count imageSize, tiles.capacity, tiles.pixels] :=
    let values : Sym.Tensor .f32 #[tiles.count imageSize, tiles.capacity] :=
      listed.pick 2 attr.index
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
    (drawn : Sym.Tensor .f32 #[tiles.count imageSize, tiles.pixels, 3])
  : Sym.Tensor .f32 #[imageSize.height, imageSize.width, 3] :=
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
    (tiles : Tiles)
    (splats : Sym.Tensor .f32 #[n, GaussianAttribute.count])
  : Sym.Tensor .f32 #[imageSize.height, imageSize.width, 3] :=
  untile imageSize tiles (drawTiles imageSize tiles (nearestFirst splats))
-- ANCHOR_END: renderTiles

end Splat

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

def Tiles.across (tiles : Tiles) (lens : Lens) : Nat :=
  (lens.width + tiles.size - 1) / tiles.size

def Tiles.count (tiles : Tiles) (lens : Lens) : Nat :=
  tiles.across lens * ((lens.height + tiles.size - 1) / tiles.size)

def Tiles.pixels (tiles : Tiles) : Nat :=
  tiles.size * tiles.size
-- ANCHOR_END: tiles

-- ANCHOR: lists
/--
For each tile, which of `sorted` it draws: the rows of the first `capacity` splats that are
drawn at all and whose box reaches the tile, in order, and then -1.
-/
def tileLists
    {n : Nat}
    (lens : Lens)
    (tiles : Tiles)
    (sorted : Tensor .f32 #[n, Column.count])
  : Tensor .i32 #[tiles.count lens, tiles.capacity] :=
  let splat (column : Column) : Tensor .f32 #[tiles.count lens, n] :=
    (component sorted column.ctorIdx).broadcast #[tiles.count lens]
  let tile := coordinate #[tiles.count lens, n] 0
  let across := fill _ (tiles.across lens).toInt32
  let size := fill _ tiles.size.toInt32
  let left := (tile % across * size).cast .f32
  let top := (tile / across * size).cast .f32
  let right := left + size.cast .f32
  let bottom := top + size.cast .f32
  let reaches :=
    (splat .x - splat .reachX).lt right * left.lt (splat .x + splat .reachX) *
      ((splat .y - splat .reachY).lt bottom * top.lt (splat .y + splat .reachY))
  (reaches * Rep.lt 0 (splat .opacity)).nonzeroIndices tiles.capacity
-- ANCHOR_END: lists

-- ANCHOR: draw
/-- Each tile's pixels, row by row: every pixel of a tile looks at every splat of its list. -/
def drawTiles
    {n : Nat}
    (lens : Lens)
    (tiles : Tiles)
    (sorted : Tensor .f32 #[n, Column.count])
  : Tensor .f32 #[tiles.count lens, tiles.pixels, 3] :=
  let listed : Tensor .f32 #[tiles.count lens, tiles.capacity, Column.count] :=
    sorted.take (tileLists lens tiles sorted)
  let splat (column : Column) : Tensor .f32 #[tiles.count lens, tiles.capacity, tiles.pixels] :=
    let values : Tensor .f32 #[tiles.count lens, tiles.capacity] := listed.pick 2 column.ctorIdx
    values.broadcastTrailing #[tiles.pixels]
  let tile := coordinate #[tiles.count lens, tiles.capacity, tiles.pixels] 0
  let pixel := coordinate #[tiles.count lens, tiles.capacity, tiles.pixels] 2
  let across := fill _ (tiles.across lens).toInt32
  let size := fill _ tiles.size.toInt32
  let pixelX := (tile % across * size + pixel % size).cast .f32 + 0.5
  let pixelY := (tile / across * size + pixel / size).cast .f32 + 0.5
  let weight := weights splat pixelX pixelY 1
  let total (values : Tensor .f32 #[tiles.count lens, tiles.capacity, tiles.pixels])
    : Tensor .f32 #[tiles.count lens, tiles.pixels] :=
    values.reduce .add 1
  let uncovered := 1 - total weight
  let channel (column : Column) :=
    total (weight * splat column) + uncovered * fill _ background.toFloat32
  stack #v[channel .red, channel .green, channel .blue] 2
-- ANCHOR_END: draw

-- ANCHOR: untile
/-- The image whose tiles are `drawn`: each of its pixels, from its place in its tile. -/
def untile
    (lens : Lens)
    (tiles : Tiles)
    (drawn : Tensor .f32 #[tiles.count lens, tiles.pixels, 3])
  : Tensor .f32 #[lens.height, lens.width, 3] :=
  let y := coordinate #[lens.height, lens.width, 3] 0
  let x := coordinate #[lens.height, lens.width, 3] 1
  let channel := coordinate #[lens.height, lens.width, 3] 2
  let size := fill _ tiles.size.toInt32
  let tile := y / size * fill _ (tiles.across lens).toInt32 + x / size
  let pixel := y % size * size + x % size
  drawn.gather ((tile * fill _ tiles.pixels.toInt32 + pixel) * 3 + channel)
-- ANCHOR_END: untile

-- ANCHOR: renderTiles
/-- The image of `splats`, drawn tile by tile. -/
def renderTiles
    {n : Nat}
    (lens : Lens)
    (tiles : Tiles)
    (splats : Tensor .f32 #[n, Column.count])
  : Tensor .f32 #[lens.height, lens.width, 3] :=
  untile lens tiles (drawTiles lens tiles (nearestFirst splats))
-- ANCHOR_END: renderTiles

end Splat

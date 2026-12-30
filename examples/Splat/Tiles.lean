import Splat.Render

open Glean Glean.Next Glean.Next.Numbers

namespace Splat

-- ANCHOR: tiles
/-- How an image is cut into square tiles, each of which draws only the splats that reach it. -/
structure Tiles where
  /-- The side of a tile, in pixels. -/
  size : Nat
  /-- How many splats a tile draws at most: the nearest ones. -/
  most : Nat
  /-- How many all tiles draw at most. -/
  room : Nat

def Tiles.across (tiles : Tiles) (size : ImageSize) : Nat :=
  (size.width + tiles.size - 1) / tiles.size

def Tiles.count (tiles : Tiles) (size : ImageSize) : Nat :=
  tiles.across size * ((size.height + tiles.size - 1) / tiles.size)
-- ANCHOR_END: tiles

-- ANCHOR: lists
/-- For each tile, which of `splats` it draws, the nearest first: those whose box reaches it. -/
def tileLists {n : Nat} (size : ImageSize) (tiles : Tiles) (splats : Arr n Footprint)
  : Rows (tiles.count size) tiles.room i32 :=
  let order := nearestFirst splats
  let across := tiles.across size
  let lists : Rows (tiles.count size) tiles.room i32 := Rows.of (m := n) tiles.room fun tile k =>
    let splat := splats[order[k]]
    let left := cast .f32 (tile % across * tiles.size)
    let top := cast .f32 (tile / across * tiles.size)
    let side : f32 := .float tiles.size.toFloat
    lt (splat.x - splat.reachX) (left + side) * lt left (splat.x + splat.reachX) *
      (lt (splat.y - splat.reachY) (top + side) * lt top (splat.y + splat.reachY)) *
      lt 0 splat.opacity
  { lists with all := for p => order[lists.all[p]] }
-- ANCHOR_END: lists

-- ANCHOR: renderTiles
/-- The image of `splats`, drawn tile by tile: each pixel looks at the splats of its tile. -/
def renderTiles {n : Nat} (size : ImageSize) (tiles : Tiles) (splats : Arr n Footprint)
  : Image size :=
  let lists := tileLists size tiles splats
  let across := tiles.across size
  let drawn : Arr (tiles.count size) (Arr (tiles.size * tiles.size) (Vec3 f32)) :=
    for tile pixel =>
      let x := cast .f32 (tile % across * tiles.size + pixel % tiles.size) + 0.5
      let y := cast .f32 (tile / across * tiles.size + pixel / tiles.size) + 0.5
      shade splats (lists.row tile) tiles.most x y
  for y x =>
    drawn[y / tiles.size * across + x / tiles.size, y % tiles.size * tiles.size + x % tiles.size]
-- ANCHOR_END: renderTiles

end Splat

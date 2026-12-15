import Glean

namespace Glean.Raster

abbrev Point := Int × Int
abbrev Vec3 := Int × Int × Int

structure Pixel where
  color : Vec3
  normal : Vec3
  depth : Int
  deriving BEq, Repr

structure Triangle where
  a : Point
  b : Point
  c : Point
  surface : Pixel

-- Counterclockwise screen coordinates. Slots 0 and 1 hold the sample position.
def edge (a b : Point) : Expr Int :=
  let x := Expr.load 0
  let y := Expr.load 1
  .lit (b.1 - a.1) * (y + .lit (-a.2)) +
    .lit (a.2 - b.2) * (x + .lit (-a.1))

def depthTest (t : Triangle) : Expr Int :=
  let old := Expr.load 2
  let z := Expr.lit t.surface.depth
  let nearer := gpu_if Expr.lt z old then z else old
  [(t.a, t.b), (t.b, t.c), (t.c, t.a)].foldr (fun (a, b) inside =>
    gpu_if Expr.lt (edge a b) 0 then old else inside) nearer

-- Compile once per triangle, then reuse the code at every pixel.
def rasterize (size : Nat) (clear : Pixel) (triangles : List Triangle) :
    Option (List (List Pixel)) :=
  let draws := triangles.map fun t => (t.surface, (depthTest t).compile (σ := Unit))
  (List.range size).mapM fun y =>
    (List.range size).mapM fun x =>
      draws.foldlM (fun pixel (surface, code) => do
        let (z, _) ← code.run [x, y, pixel.depth] ()
        return if z < pixel.depth then surface else pixel) clear

def clear : Pixel := ⟨(0, 0, 0), (0, 0, 0), 100⟩
def red : Triangle := ⟨(-1, 0), (5, 0), (-1, 6), ⟨(1, 0, 0), (0, 0, 1), 8⟩⟩
def blue : Triangle := ⟨(1, 0), (6, 0), (1, 5), ⟨(0, 0, 1), (0, 1, 0), 2⟩⟩

#guard rasterize 6 clear [red, blue] == rasterize 6 clear [blue, red]

def sample (x y : Nat) : Option Pixel := do
  let image ← rasterize 6 clear [red, blue]
  let row ← image[y]?
  row[x]?

#guard sample 2 1 == some blue.surface
#guard sample 0 1 == some red.surface
#guard sample 5 5 == some clear

end Glean.Raster

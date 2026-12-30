import Glean.Next.Grad

open Glean Glean.Next Glean.Next.Numbers

namespace Five

/-!
Five kinds of program: on whole arrays, on lists as long as the data says, on sparse ones, one that
makes such lists, and one that goes on until the data says stop.
-/

variable {n m k c : Nat}

--
-- Whole arrays
--

def matmul (a : f32[n, k]) (b : f32[k, m]) : f32[n, m] :=
  for i j => sum for l => a[i, l] * b[l, j]

def largest : Folding f32 :=
  { empty := -1 / 0, both := maximum }

def softmax (scores : f32[n]) : f32[n] :=
  let top := fold largest scores
  let weights : f32[n] := for i => exp (scores[i] - top)
  let total := sum weights
  for i => weights[i] / total

def attention (queries : f32[n, k]) (keys : f32[m, k]) (values : f32[m, c]) : f32[n, c] :=
  for q =>
    let weights := softmax for i => sum for l => queries[q, l] * keys[i, l]
    for channel => sum for i => weights[i] * values[i, channel]

def blur (weights : f32[k, k]) (image : f32[n, m]) : f32[n, m] :=
  for y x => sum for dy => sum for dx =>
    weights[dy, dx] * image[y + dy - k / 2, x + dx - k / 2]

--
-- Lists as long as the data says
--

/-- A list for each of `n`, one behind another in one array, which has room for `room`. -/
structure Rows (n room : Nat) (α : Type) [Value α] where
  first : i32[n]
  count : i32[n]
  all : Arr room α
deriving Next.Value

def Rows.row {α : Type} [Value α] {room : Nat} (rows : Rows n room α) (i : i32) : Seq α :=
  slice rows.all rows.first[i] rows.count[i]

structure Color where
  red : f32
  green : f32
  blue : f32
deriving Next.Value

instance : Add Color := ⟨Value.plus⟩
instance : HMul f32 Color Color := ⟨Value.scale⟩

/-- What one sees of splats, one behind another: their color, and what light they let through. -/
structure Layer where
  color : Color
  light : f32
deriving Next.Value

/-- One layer in front of another. -/
def over : Folding Layer where
  empty := { color := ⟨0, 0, 0⟩, light := 1 }
  both front back :=
    { color := front.color + front.light * back.color, light := front.light * back.light }

structure Splat where
  x : f32
  y : f32
  a : f32
  b : f32
  c : f32
  opacity : f32
  color : Color
deriving Next.Value

/-- The splat as a pixel at `x` and `y` sees it: the less of it, the further its centre is away. -/
def Splat.at (splat : Splat) (x y : f32) : Layer :=
  let dx := x - splat.x
  let dy := y - splat.y
  let distance := splat.a * dx * dx + 2 * splat.b * dx * dy + splat.c * dy * dy
  let alpha := minimum (splat.opacity * exp (-0.5 * distance)) 0.99
  { color := alpha * splat.color, light := 1 - alpha }

/-- The pixels of each tile, `size` rows of `size`, where the image is `across` tiles wide. -/
def draw {down across size splats room : Nat} (splat : Arr splats Splat)
    (lists : Rows (down * across) room i32)
  : Arr (down * across) (Arr (size * size) Layer) :=
  for tile pixel =>
    let x := cast .f32 (tile % across * size + pixel % size) + 0.5
    let y := cast .f32 (tile / across * size + pixel / size) + 0.5
    fold over ((lists.row tile).map fun s => splat[s].at x y)

--
-- Sparse arrays
--

/-- An entry of a row of a sparse matrix. -/
structure Entry where
  column : i32
  value : f32
deriving Next.Value

def sparseTimes {room : Nat} (rows : Rows n room Entry) (x : f32[m]) : f32[n] :=
  for row => sum ((rows.row row).map fun e => e.value * x[e.column])

--
-- Making lists
--

/--
For each element, the sum of those before it: of its part of 16, and of all parts before that.
-/
partial def sumsBefore {n : Nat} (x : i32[n]) : i32[n] :=
  let part := 16
  if n ≤ part then for i => sum (slice x 0 i) else
    let parts : i32[(n + part - 1) / part] := for p => sum (slice x (p * part) part)
    let starts := sumsBefore parts
    for i => starts[i / part] + sum (slice x (i / part * part) (i % part))

/-- Where each key goes, so that those whose bit is 0 come first, and all else stays in order. -/
def split (isOne : i32[n]) : i32[n] :=
  let zerosBefore := sumsBefore for i => 1 - isOne[i]
  let zeros := sum for i => 1 - isOne[i]
  for i => choose isOne[i] (zeros + i - zerosBefore[i]) zerosBefore[i]

/-- The places of `keys`, which are below `2 ^ bits`, in the order of these: a bit at a time. -/
def argsort (bits : Nat) (keys : i32[n]) : i32[n] :=
  (List.range bits).foldl (init := for i => (i : i32)) fun order bit =>
    let place := split for i => keys[order[i]] / (2 ^ bit : Nat) % 2
    sum for i => oneHot place[i] order[i]

/-- The numbers of all that are in each cell, those of one cell together. -/
def cellLists {cells : Nat} (bits : Nat) (cellOf : i32[n]) : Rows cells n i32 :=
  let count := sum for i => oneHot cellOf[i] 1
  { first := sumsBefore count, count, all := argsort bits cellOf }

--
-- Until the data says stop
--

structure Vec3 where
  x : f32
  y : f32
  z : f32
deriving Next.Value

instance : Add Vec3 := ⟨Value.plus⟩
instance : HMul f32 Vec3 Vec3 := ⟨Value.scale⟩

def Vec3.length (v : Vec3) : f32 :=
  sqrt (v.x * v.x + v.y * v.y + v.z * v.z)

/--
How far one gets from `eye` along `ray` until there is a ball, one step of its distance at a time.
-/
def march (ball : Vec3) (radius : f32) (eye ray : Vec3) : f32 :=
  let distance (t : f32) : f32 := (eye + t * ray + (-1 : f32) * ball).length - radius
  loop (most := 64) t from 0 until lt (distance t) 0.001 => t + distance t

/-- Newton's square root, until it moves no more. -/
def root (x : f32) : f32 :=
  let next (y : f32) := 0.5 * (y + x / y)
  loop (most := 32) y from x until lt (y - next y) 0.000001 => next y

end Five

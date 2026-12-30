import Glean.Next.Std.Vec3

namespace Glean.Next

open Numbers

variable {height width : Nat}

--
-- Blurs
--

/-- `size` weights that sum to 1, falling off from the middle one as a Gaussian of `deviation`. -/
def gaussianWindow (size : Nat) (deviation : Float) : List Float :=
  let weights := (List.range size).map fun i =>
    let offset := i.toFloat - (size - 1).toFloat / 2
    Float.exp (-(offset * offset) / (2 * deviation * deviation))
  weights.map (· / weights.foldl (· + ·) 0)

/--
The sum of the elements of a row around each place, each times its weight in `weights`, whose middle
one is the element's own. Past either end there is 0.
-/
private def around {α : Type} [Value α] (weights : List Float) (element : i32 → α) (i : i32) : α :=
  let radius := weights.length / 2
  let terms := weights.zipIdx.map fun (weight, d) =>
    Value.scale (.float weight) (element (i + d - radius))
  terms.tail.foldl Value.plus (terms.headD (element i))

/-- `image`, blurred along both of its axes. -/
def blur {α : Type} [Value α] (weights : List Float) (image : Arr height (Arr width α))
  : Arr height (Arr width α) :=
  let rows : Arr height (Arr width α) := for y x => around weights (fun x => image[y, x]) x
  for y x => around weights (fun y => rows[y, x]) y

--
-- Structural similarity
--

/-- What the similarity of two images takes to know, at a pixel. -/
private structure Moments (α : Type) [Value α] where
  a : α
  b : α
  aa : α
  bb : α
  ab : α
deriving Next.Value

/-- `at_` each pixel, averaged over all of them and the channels. -/
def meanOf (at_ : Index height → Index width → Vec3 f32) : f32 :=
  sum (Arr.of fun y => sum (Arr.of fun x => at_ y x |>.sum)) / .float (3 * height * width).toFloat

/--
The mean structural similarity (SSIM) of images `a` and `b`, whose values are in [0, 1]: 1 if they
are the same. It compares the mean, the variance and the covariance of the two around each pixel,
under the Gaussian window of Wang et al. What is past the edges of an image counts as 0, as in the
reference implementation of Gaussian splatting, where Wang et al. leave such windows out.
-/
def ssim (a b : Arr height (Arr width (Vec3 f32))) : f32 :=
  let moments : Arr height (Arr width (Moments (Vec3 f32))) := for y x =>
    let (a, b) := (a[y, x], b[y, x])
    { a, b, aa := a * a, bb := b * b, ab := a * b }
  let blurred := blur (gaussianWindow 11 1.5) moments
  meanOf fun y x =>
    let m := blurred[y, x]
    let (varianceA, varianceB) := (m.aa - m.a * m.a, m.bb - m.b * m.b)
    let covariance := m.ab - m.a * m.b
    let (mean, spread) : Vec3 f32 × Vec3 f32 := (.all 0.0001, .all 0.0009)
    let luminance := ((2 : f32) * (m.a * m.b) + mean).zipWith (· / ·) (m.a * m.a + m.b * m.b + mean)
    let contrast :=
      ((2 : f32) * covariance + spread).zipWith (· / ·) (varianceA + varianceB + spread)
    luminance * contrast

end Glean.Next

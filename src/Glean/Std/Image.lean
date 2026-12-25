import Glean.Std.Index

namespace Glean.Std

variable {Γ : Context}

--
-- Convolution
--

/-- `size` weights that sum to 1, falling off from the middle one as a Gaussian of `deviation`. -/
def gaussianWindow (size : Nat) (deviation : Float) : Array Float :=
  let weights := Array.ofFn fun i : Fin size =>
    let offset := i.val.toFloat - (size - 1).toFloat / 2
    Float.exp (-(offset * offset) / (2 * deviation * deviation))
  weights.map (· / weights.foldl (· + ·) 0)

/--
At each element of `t`, the sum of the elements around it along `axis`, each times its weight in
`weights`, whose middle one is the element's own. What is past either end counts as 0.
-/
def _root_.Glean.Tensor.convolve
    {d : DType}
    {shape : Shape}
    (t : Tensor Γ d shape)
    (axis : Fin shape.size)
    (weights : Array Float)
  : Tensor Γ d shape :=
  let n := shape[axis]
  let radius := weights.size / 2
  let padded := Along.spread (Along.of t axis) (n + 2 * radius) radius 1
  let weighted (offset : Fin weights.size) :=
    fill _ (Datatype.ofFloat weights[offset]) * Along.every padded offset n 1
  Along.whole (Fin.foldl weights.size (fun sum offset => sum + weighted offset) 0)

--
-- Structural similarity
--

/--
The mean structural similarity (SSIM) of images `a` and `b`, whose values are in [0, 1]: 1 if they
are the same. It compares the mean, the variance and the covariance of the two around each pixel,
under the Gaussian window of Wang et al. What is past the edges of an image counts as 0, as in the
reference implementation of Gaussian splatting, where Wang et al. leave such windows out.
-/
def ssim
    {height width channels : Nat}
    (a b : Tensor Γ .f32 #[height, width, channels])
  : Scalar Γ .f32 :=
  let window := gaussianWindow 11 1.5
  -- One blur for all five moments.
  let moments : Tensor Γ .f32 #[5, height, width, channels] := stack #v[a, b, a * a, b * b, a * b] 0
  let blurred := (moments.convolve 1 window).convolve 2 window
  let meanA := blurred.pick 0 0
  let meanB := blurred.pick 0 1
  let varianceA := blurred.pick 0 2 - meanA * meanA
  let varianceB := blurred.pick 0 3 - meanB * meanB
  let covariance := blurred.pick 0 4 - meanA * meanB
  let luminance := (2 * meanA * meanB + 0.0001) / (meanA * meanA + meanB * meanB + 0.0001)
  let contrast := (2 * covariance + 0.0009) / (varianceA + varianceB + 0.0009)
  (luminance * contrast).mean

end Glean.Std

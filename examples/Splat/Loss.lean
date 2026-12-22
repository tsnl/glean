import Glean.Std.Image
import Splat.Render

open Glean Glean.Std

namespace Splat

-- ANCHOR: loss
/--
How far `image` is from `photograph`: mostly the mean difference of their pixels, and partly how
unlike they are in structure.
-/
def imageLoss
    {height width : Nat}
    (image photograph : Tensor .f32 #[height, width, 3])
  : Scalar .f32 :=
  0.8 * (image - photograph).abs.mean + 0.2 * (1 - ssim image photograph)
-- ANCHOR_END: loss

end Splat

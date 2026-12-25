import Glean.Std.Image

open Glean Glean.Std

namespace Splat

variable {Γ : Context}

-- ANCHOR: loss
/--
How far `image` is from `photograph`: mostly the mean difference of their pixels, and partly how
unlike they are in structure.
-/
def imageLoss
    {height width : Nat}
    (image photograph : Tensor Γ .f32 #[height, width, 3])
  : Scalar Γ .f32 :=
  0.8 * (image - photograph).abs.mean + 0.2 * (1 - ssim image photograph)
-- ANCHOR_END: loss

end Splat

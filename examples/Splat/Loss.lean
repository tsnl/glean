import Glean.Next.Std.Image
import Splat.Project

open Glean Glean.Next Glean.Next.Numbers

namespace Splat

-- ANCHOR: loss
/--
How far `image` is from `photograph`: mostly the mean difference of their pixels, and partly how
unlike they are in structure.
-/
def imageLoss {size : ImageSize} (image photograph : Image size) : f32 :=
  let difference := meanOf fun y x => (image[y, x] - photograph[y, x]).map abs
  0.8 * difference + 0.2 * (1 - ssim image photograph)
-- ANCHOR_END: loss

end Splat

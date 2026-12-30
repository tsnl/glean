# Where to go next

We have a complete, small Gaussian splatting system: a renderer, a training loop with density
control, and an evaluation. It leaves out several things that a full implementation has. Each
is a good next step.

## What we left out

**Color that depends on the viewing direction.** Our Gaussians have one color each. Real
surfaces shine: the truck's paint and its glass look different from different sides. The original
method gives each Gaussian a few *spherical harmonic* coefficients and computes its color from
the direction it is seen from. Here that would be more numbers in `color`, and a few more lines
at the end of `project`.

**Resetting opacities.** The original method sets every opacity back to a low value from time to
time. Gaussians that matter recover at once, and stray ones floating in empty space are dropped
at the next round of density control.

**The pull on screen.** The original method measures the pull on each splat's position in the
image, and averages it over the steps in which the Gaussian was in view. Ours works it out from
the pull on the Gaussian's centre in the scene and its distance, which is close to that near the
middle of the image, and averages it over every step. A splat's position in the image is not one of
the numbers that training changes. It is computed on the way. But `pull` gives the slope along
whatever a function is given, so one that starts from the splats has that along them.

**A background that is trained.** The sky in our photographs is white, and so is our background.
Under a blue sky the background should be learned too: three more numbers to train, or a color
that changes slowly with the direction a pixel looks in. Both are short: `shade` already knows how
much light the splats let through, and multiplies the background by it. We tried each once on the
truck, and neither raised the scores: its sky is close to white already.

**Lenses that bend straight lines.** Our loader reads only pinhole cameras, which is what the
truck comes with. For other photographs, COLMAP's `image_undistorter` straightens them first.

**Scale.** We shrink the photographs from 979 pixels wide to 256, and stop at 24,576 Gaussians.
The paper uses them whole, with millions of Gaussians. One of our simple choices would not survive
that: `Rows.of` asks about every tile and every splat, and that grows with their product. A large
scene needs the lists built by sorting (tile, splat) pairs instead.

## Things to try

- Set `tiles.most` to 64, train, and look at the tile-shaped holes described in the
  [tiles](tiles.md) chapter.
- Change the weights in `imageLoss` to use only the mean absolute difference, and compare the
  SSIM of the result.
- Give the positions one rate throughout, `mean := .all 0.0003`, and compare the scores.
- In `project`, use `across` and `down` where it uses `held` of them, and look at the held-out
  views. Gaussians beside a camera smear across its whole image.
- Halve `capacity`, and watch what the model spends its Gaussians on.
- Take `ahead` out of the pull, and look at the trees.

## What to remember

The renderer in this book was written twice, a simple one and a fast one, and never backward.
That was the point. With a library that differentiates the program you wrote, changing how an
image is drawn is an ordinary edit, and you can try a new idea in the time it takes to write it
forward.

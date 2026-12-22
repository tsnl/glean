# Where to go next

We have a complete, small Gaussian splatting system: a renderer, a training loop with density
control, and an evaluation. It leaves out several things that a full implementation has. Each
is a good next step.

## What we left out

**Color that depends on the viewing direction.** Our Gaussians have one color each, which suits
matte spheres. Real surfaces shine, and look different from different sides. The original
method gives each Gaussian a few *spherical harmonic* coefficients and computes its color from
the direction it is seen from. Here that would be a wider `colors` field, and a few more lines
at the end of `project`.

**Resetting opacities.** The original method sets every opacity back to a low value from time to
time. Gaussians that matter recover at once, and stray ones floating in empty space are dropped
at the next round of density control. Our scene has an empty background and did not need it.

**The pull on screen.** The original method measures the pull on each splat's position in the
image, and averages it over the steps in which the Gaussian was in view. Ours measures it on
the Gaussian's centre in the scene, which is the gradient we already had, and averages it over
every step. The two differ by the perspective: for the same step in the scene, a distant
Gaussian moves less far across the image, so ours adds fewer Gaussians far from the cameras. A
splat's position in the image is not a parameter. It is computed on the way, so `valueAndGrad`
reports no slope along it. One way to get one is to add a table of zeros to the splats and make
that table a parameter: the slope along a zero is the slope along the number it is added to.

**A schedule for the learning rates.** Positions should move in smaller steps as training
settles. Ours use one rate throughout.

**Real photographs.** A real capture needs camera poses, from a structure-from-motion tool such
as COLMAP, and usually starts its Gaussians from that tool's sparse points, not from random
ones. In our program, that replaces `Shot.take` and `randomGaussians`. Nothing in the renderer
or the training step would change.

**Scale.** Real scenes use millions of Gaussians. Three of our simple choices would not survive
that:

- The table that tests every tile against every splat grows with their product. A large scene
  needs the lists built by sorting (tile, splat) pairs instead.
- Each step sends every Gaussian to the GPU and reads every one back. They should stay there
  between steps, as `Optimizer.train` in Glean's standard library already keeps a simpler
  model.
- Density control copies whole tables on the CPU.

## Things to try

- Set `tiles.capacity` to 64, train, and look at the tile-shaped holes described in the
  [tiles](tiles.md) chapter.
- Change the weights in `imageLoss` to use only the mean absolute difference, and compare the
  SSIM of the result.
- Make `controlsDensity` always false and start with `initial := capacity`, and see how far
  4096 random Gaussians get on their own.
- Add a seventh sphere to `spheres` in `Scene.lean`. Nothing else needs to know.
- Halve `capacity`, and watch what the model spends its Gaussians on.

## What to remember

The renderer in this book was written twice, a simple one and a fast one, and never backward.
That was the point. With a library that differentiates the program you wrote, changing how an
image is drawn is an ordinary edit, and you can try a new idea in the time it takes to write it
forward.

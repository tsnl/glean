# Measuring the difference

We can draw an image of the Gaussians. Training needs one number that says how wrong that
image is, so that it can make the number smaller. Ours has two parts.

```lean
{{#include ../../../examples/Splat/Loss.lean:loss}}
```

**The mean absolute difference.** `difference` compares the two pixel by pixel, and `meanOf`
averages how far apart they are. It is 0 when the images are the same and 1 when one is black
where the other is white. It pulls every pixel toward the right color.

**Structural similarity.** A pixel-by-pixel difference has a blind spot. A slightly blurry image
is close to a sharp one at every pixel, so the first part barely objects to blur. `ssim` looks
at small neighbourhoods instead of single pixels. Around each pixel it compares the brightness,
the contrast, and whether the two images vary together, and it gives 1 when they agree
everywhere. A blurry image has too little contrast, and loses points for it.

The loss is 80% the first part and 20% how far the similarity is from 1. Those are the weights
of the original Gaussian splatting paper.

`ssim` comes from `Glean.Next.Std.Image`. It is not a special operation. Under the hood it makes a
few products of the two images at each pixel, blurs them along each axis, and combines the results
with ordinary arithmetic. That matters for the next chapter: because it is made of the same parts
as everything else, Glean can differentiate through it like everything else.

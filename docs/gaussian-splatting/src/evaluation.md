# Evaluation

A low training loss does not prove much. A model could match its 32 training photographs and
still be wrong from everywhere else. The honest test is to draw the scene from viewpoints that
training never used, and compare with what a camera sees from there. That is what the 8
held-out shots of the [first chapter](scene.md) are for.

## Drawing a view

```lean
{{#include ../../../examples/Splat.lean:view}}
```

`view` is the renderer with nothing after it: project the Gaussians through a camera, and draw.
There is no loss and no gradient, so the compiled program is much smaller than a training step.
A compiled program takes a structure and returns one, which is why the image is wrapped in a
one-field `Image`.

This is also all it takes to use a trained model. Any camera gives a picture.

## Scoring a view

```lean
{{#include ../../../examples/Splat.lean:score}}
```

Two numbers compare an image with a photograph.

**PSNR**, the peak signal-to-noise ratio, is the mean squared error on a logarithmic scale:

```text
PSNR = −10 · log₁₀(mean squared error)    in decibels
```

Higher is better. Every 10 dB means a mean squared error 10 times smaller. At 20 dB, a typical
pixel is off by 10% of the range from black to white. At 30 dB it is off by 3%, and at 40 dB by
1%.

**SSIM** is the structural similarity from the [loss](loss.md) chapter. It is 1 for identical
images.

```lean
{{#include ../../../examples/Splat.lean:evaluate}}
```

`evaluate` draws each held-out shot, scores it, and averages. The squared error comes back from
the GPU, and the logarithm is taken in plain Lean, since it is one number per image.

## Results

After 3000 steps, on the 8 views that training never saw:

| | |
|---|---|
| PSNR | 35.1 dB |
| SSIM | 0.993 |
| Gaussians | 4096 |
| Time to build and compile the three programs | 4 s |
| Time to train, on an NVIDIA RTX 5090 | 51 s |

At 35 dB a typical pixel is within 2% of the truth. Here are six of the held-out views as the
model draws them, and below them the photographs:

![Six views drawn by the trained model](images/held-out.png)
![The same six views, as a camera sees them](images/held-out-truth.png)

The stripes are the hardest part, and the place to look for differences.

## The whole program

Here is `main`, which ties the chapters together: take the photographs, compile the programs,
train, and evaluate.

```lean
{{#include ../../../examples/Splat.lean:main}}
```

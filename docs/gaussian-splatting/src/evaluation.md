# Evaluation

A low training loss does not prove much. A model could match its 219 training photographs and
still be wrong from everywhere else. The honest test is to draw the scene from viewpoints that
training never used, and compare with the photographs taken from there. That is what the 32
photographs that we [held back](scene.md#holding-some-back) are for.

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

`evaluate` draws each held-out view, scores it, and averages. The image goes from one program to the
other on the GPU. Only the two scores come back, and the logarithm is taken in plain Lean, since it
is one number per image.

## Results

After 3000 steps, on the 32 views that training never saw:

| | |
|---|---|
| PSNR | 23.6 dB |
| SSIM | 0.866 |
| Gaussians | 24,576, from 8,192 |
| Time to build and compile the five programs | 6 s |
| Time to train, on an NVIDIA RTX 5090 | 38 s |

At 23.6 dB a typical pixel is off by 7% of the range from black to white. Here are four of the
held-out views as the model draws them, and below them the photographs:

![Four views of a truck drawn by the trained model](images/held-out.png)
![The same four views, as photographs](images/held-out-truth.png)

The truck is right, and so is the pavement around it. The trees and the buildings behind are
soft. They are far away, and 24,576 Gaussians do not go far: one picture has 36,864 pixels.

The paper reports about 25 dB for this scene. It trains on the photographs as the archive has
them, 979 pixels wide to our 256, for ten times as many steps, and ends with millions of
Gaussians. Ours is the same method at a size that trains in under a minute. The two scores do not
compare directly: a small photograph has less fine detail to get wrong. Even the way it is shrunk
matters. With a sharper filter than the one we use, the same training scored 22.6 dB.

In one trial, training for 7000 steps instead of 3000 took a minute and a half and gained half a
decibel.

## The whole program

Here is `main`, which ties the chapters together: load the capture, compile the programs,
train, and evaluate.

```lean
{{#include ../../../examples/Splat.lean:main}}
```

# Glean

Glean is a work in progress. We’re exploring how to use Lean to generate efficient GPU kernels and prove that their per-thread code computes the intended tensor operations.

[The core](src/Glean/Core.lean) · [The next core](src/Glean/Next/Core.lean) · [Grokking indexed families](docs/grok-indexed-families.md) · [Project plan](docs/plan.md) · [Reading list](docs/reading-list.md) · [Gaussian splatting tutorial](docs/gaussian-splatting/src/SUMMARY.md)

## Build and test

`nix-shell` provides elan, Rust, the Vulkan loader that wgpu opens, and Mesa (`lavapipe`). Inside it:

```sh
lake build
lake test
```

Glean runs programs on WebGPU alone, as WGSL, through the Rust runtime in `runtime/`. `lake test` compiles small programs, runs them on the device, and compares what they give with what they should. On a host without a GPU, point Vulkan at Mesa's `lavapipe` ICD via `VK_DRIVER_FILES`, which runs the same shaders on the CPU.

## The next core

`src/Glean/Next/` is a new core that is to replace the one above. A program in it says what one element is, and arrays, lists, loops and structures are values that it is written with:

```lean
def matmul (a : f32[n, k]) (b : f32[k, m]) : f32[n, m] :=
  for i j => sum for l => a[i, l] * b[l, j]
```

The compiler works out what to keep in memory, which threads there are, and the gradient. [Five kinds of program](examples/Five.lean) are written in it so far. The examples below still use the first core.

## MNIST

`examples/Mnist.lean` trains a small MLP with `Glean.Std.NN`. The model, loss, differentiation, and optimizer are staged as one tensor computation, which `device.compile` compiles once.

```sh
examples/fetch-mnist.sh        # downloads into data/mnist
lake build mnist
.lake/build/bin/mnist          # 500 steps of 8192 images
```

The training loop is plain Lean that calls one compiled step at a time. The model and the optimizer's state stay on the device from step to step.

## Gaussian splatting

`docs/gaussian-splatting/` is a tutorial, written as an mdBook, that builds 3D Gaussian splatting step by step: photographs of a real scene with the cameras that COLMAP found for them, a renderer, training with density control, and evaluation on held-out views. Its code is `examples/Splat.lean` and `examples/Splat/`. The renderer is written forward only: a projection, a depth sort, a list of splats for each tile, and blending. `Tensor.grad` derives the gradient of the loss through it.

```sh
lake build splat
.lake/build/bin/splat                  # 3000 steps, pictures and models into out/
mdbook serve docs/gaussian-splatting   # read the book
```

The book's [first chapter](docs/gaussian-splatting/src/getting-started.md) says how to get the photographs, which have to be there first.

The photographs are the truck of the [Tanks and Temples](https://www.tanksandtemples.org) benchmark (Knapitsch, Park, Zhou and Koltun, 2017, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), made 256 × 144 pixels. The pictures of it in the book are under the same licence. On an NVIDIA RTX 5090, 3000 steps on 219 of them take 26 seconds and reach a PSNR of 23.6 dB and an SSIM of 0.87 on the 32 that are held out. Training starts with 8,192 Gaussians and grows them to 24,576, where the gradient says they are missing. The loop is plain Lean that calls one compiled step at a time, and the Gaussians stay on the device from step to step. They leave it only every thousand steps, when they are written as a PLY file, under the names that the original implementation uses.

The operations it needed are in the standard library, for any program to use: a prefix scan (`Glean.Std.Scan`), a radix sort (`Glean.Std.Sort`), `take`, `stack` and compaction (`Glean.Std.Index`), convolution and SSIM (`Glean.Std.Image`), and Adam (`Glean.Std.NN`).

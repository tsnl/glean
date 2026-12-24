# Glean

Glean is a work in progress. We’re exploring how to use Lean to generate efficient GPU kernels and prove that their per-thread code computes the intended tensor operations.

[Grokking indexed families](docs/grok-indexed-families.md) · [Project plan](docs/plan.md) · [Reading list](docs/reading-list.md) · [Gaussian splatting tutorial](docs/gaussian-splatting/src/SUMMARY.md)

## Build and test

`nix-shell` provides elan, Rust, the Vulkan loader that wgpu opens, and Mesa (`lavapipe`). Inside it:

```sh
lake build
lake test
```

`lake test` runs the pure CPU `#guard` checks and diffs the WebGPU backend (`Glean.Lower.WebGPU`, running WGSL through the Rust runtime in `runtime/`) against the CPU interpreter (`Glean.Lower.Interp`). On CPU-only hosts, point Vulkan at Mesa's `lavapipe` ICD via `VK_DRIVER_FILES`.

## MNIST

`examples/Mnist.lean` trains a small MLP with `Glean.Std.NN`. The model, loss, differentiation, and optimizer are staged as one tensor computation, which `Glean.Lower.Program.stage` lowers once into a `Program`.

```sh
examples/fetch-mnist.sh        # downloads into data/mnist
lake build mnist
.lake/build/bin/mnist          # one epoch on the CPU interpreter: 1875 steps of 32 images
.lake/build/bin/mnist device   # 500 steps of 8192 images in one run on a WebGPU device
```

On the CPU, `Glean.Lower.Interp.run` executes one training step for every batch. On a device, the training loop itself is staged (`Optimizer.train`): the model and the optimizer's state are uploaded once, every step updates them in place in buffers allocated before the first, and they are read back after the last.

## Gaussian splatting

`docs/gaussian-splatting/` is a tutorial, written as an mdBook, that builds 3D Gaussian splatting step by step: photographs of a real scene with the cameras that COLMAP found for them, a renderer, training with density control, and evaluation on held-out views. Its code is `examples/Splat.lean` and `examples/Splat/`. The renderer is written forward only: a projection, a depth sort, a list of splats for each tile, and blending. `valueAndGrad` derives the gradient of the loss through it.

```sh
lake build splat
.lake/build/bin/splat                  # 3000 steps on a WebGPU device, pictures and models into out/
mdbook serve docs/gaussian-splatting   # read the book
```

The book's [first chapter](docs/gaussian-splatting/src/getting-started.md) says how to get the photographs, which have to be there first.

The photographs are the truck of the [Tanks and Temples](https://www.tanksandtemples.org) benchmark (Knapitsch, Park, Zhou and Koltun, 2017, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), made 256 × 144 pixels. The pictures of it in the book are under the same licence. On an NVIDIA RTX 5090, 3000 steps on 219 of them take 40 seconds and reach a PSNR of 22.6 dB and an SSIM of 0.84 on the 32 that are held out. Training starts with 8,192 Gaussians and grows them to 24,576, where the gradient says they are missing. The loop is plain Lean that calls one compiled step at a time, and the Gaussians stay on the device from step to step. They leave it only every thousand steps, when they are written as a PLY file, under the names that the original implementation uses.

The operations it needed are in the standard library, for any program to use: a prefix scan (`Glean.Std.Scan`), a radix sort (`Glean.Std.Sort`), `take`, `stack` and compaction (`Glean.Std.Index`), convolution and SSIM (`Glean.Std.Image`), and Adam (`Glean.Std.NN`).

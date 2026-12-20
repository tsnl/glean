# Glean

Glean is a work in progress. We’re exploring how to use Lean to generate efficient GPU kernels and prove that their per-thread code computes the intended tensor operations.

[Grokking indexed families](docs/grok-indexed-families.md) · [Project plan](docs/plan.md) · [Reading list](docs/reading-list.md)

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

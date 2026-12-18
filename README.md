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

## MNIST on the CPU interpreter

`examples/Mnist.lean` trains a small MLP with `Glean.Std.NN`. The model, loss, differentiation, and optimizer are staged as one tensor computation, which `Glean.Lower.Program.stage` lowers once into a `Program` and `Glean.Lower.Interp.run` executes for every batch.

```sh
examples/fetch-mnist.sh  # downloads into data/mnist
lake build mnist
.lake/build/bin/mnist    # one epoch: 1875 steps of 32 images
```

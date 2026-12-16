# Glean

Glean is a work in progress. We’re exploring how to use Lean to generate efficient GPU kernels and prove that their per-thread code computes the intended tensor operations.

[Grokking indexed families](docs/grok-indexed-families.md) · [Project plan](docs/plan.md) · [Reading list](docs/reading-list.md)

## Build

`nix-shell` provides elan, which fetches the Lean that `lean-toolchain` pins. Inside it, run `lake build`.

## MNIST on the CPU evaluator

`examples/Mnist.lean` trains a small MLP with `Glean.ML`, running every step through the reference evaluator.

```sh
examples/fetch-mnist.sh      # downloads into data/mnist
lake build mnist
.lake/build/bin/mnist        # one epoch: 1875 steps of 32 images, about 4 minutes
```

# Glean

Glean is a work in progress. We’re exploring how to use Lean to generate efficient GPU kernels and prove that their per-thread code computes the intended tensor operations.

[Grokking indexed families](docs/grok-indexed-families.md) · [Project plan](docs/plan.md) · [Reading list](docs/reading-list.md)

## Build

`nix-shell` provides elan, which fetches the Lean that `lean-toolchain` pins. Inside it, run `lake build`.

## MNIST on the CPU backend

`examples/Mnist.lean` trains a small MLP with `Glean.ML`. The model, loss, and optimizer are written once against `Backend`. By default each step runs eagerly on the CPU backend. With `--lazy`, the step is traced once into a graph and then replayed on the CPU backend for every batch.

```sh
examples/fetch-mnist.sh      # downloads into data/mnist
lake build mnist
.lake/build/bin/mnist        # one epoch, eagerly: 1875 steps of 32 images, about 4 minutes
.lake/build/bin/mnist --lazy # the same epoch, traced once and replayed
```

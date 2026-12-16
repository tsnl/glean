# Glean

Glean is a work in progress. We’re exploring how to use Lean to generate efficient GPU kernels and prove that their per-thread code computes the intended tensor operations.

[Build the sketch](docs/sketch.md) · [Project plan](docs/plan.md) · [Reading list](docs/reading-list.md)

## Build

`nix-shell` provides the Lean that `lean-toolchain` pins. Inside it, run `lake build`.

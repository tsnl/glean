# Staging a branch

Run the following command from the repository root to build [Glean](../src/Glean.lean) and check the [compiler proof and five examples](../src/Glean/Checks.lean).

```sh
lake build
```

In `network`, Lean knows the activation flag while building the expression. Changing it generates a different program. In `relu`, the sign of a loaded value is unknown until execution. The `gpu_if` macro builds a typed branch node. Lean constructs both expressions, so both builders must be pure. The interpreter executes only the chosen arm. The same compiled guarded load succeeds with input [0] and fails with [1] because the second element is missing.

`compile_correct` proves agreement between expression evaluation and the structured stack machine on every input, including failed loads. This machine is a small executable target for testing semantics. A GPU backend could lower the branch directly to two blocks and a merge value. Hoisting a potentially invalid load above the branch would break the theorem.

The sketch unrolls matrix products at staging time and uses exact integers. A reused expression such as the positive arm of ReLU currently repeats work. Next, give shared expressions explicit bindings scoped to their branch, then add symbolic thread indices and loops. Before adding workgroup barriers, distinguish uniform conditions from conditions that may differ by lane.

## A tiny G-buffer

[Raster.lean](../src/Glean/Raster.lean) compiles three edge tests and a depth test per triangle using the same staged expressions as the network. The CPU samples a 6 × 6 grid at integer coordinates. The nearest triangle supplies a flat color, normal and depth. All edges are inclusive. The sketch starts with counterclockwise screen-space triangles and skips vertex transforms, interpolation and Vulkan.

Run `lake build` to check both draw orders and three pixels. Blue wins the overlap at (2, 1), red is alone at (0, 1), and (5, 5) stays clear.

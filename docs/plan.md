# Glean project plan

Can we use a dependently typed language and lightweight modular staging to generate verifiable, high-performance machine code? Glean will explore that question in Lean, starting with GPUs. We want one language for compute workloads such as machine learning and graphics workloads such as rasterization.

Dependent types let a program’s type refer to values such as the dimensions of a matrix. Lean can check that two matrices fit together and express claims about a whole computation, such as whether the loss supplies a gradient to every trainable parameter.

Staging lets us write ordinary Lean functions that build a program for later execution. For example, a function that builds a layer runs on the host and records a matrix product and an activation in a graph. We want to differentiate, prove properties of and compile that same graph. If a programmer has to translate the model by hand to run it, the proof can describe a different program from the one that trains.

## 1. Run a small network and a G-buffer pass

Use the same staged expressions for tensor elements, vertex shaders and fragment shaders. Let the execution graph describe which buffers and images each operation reads and writes. Keep the layout of GPU data explicit so the host can pack a buffer and the shader can read it using the same offsets.

### Compute

Build a small multilayer perceptron with a trainable encoder, a frozen projection and a trainable output layer. Give the graph just enough operations for a forward pass and a scalar loss. Start with shaped inputs and parameters, naive matrix multiplication, bias addition, ReLU and a sum of squared errors.

Schedule nodes in dependency order and give each result its own buffer. Start with a CPU executor for that schedule. Keep the schedule simple enough to inspect and the model small enough to calculate by hand.

**First test.** Run a fixed batch through the scheduled graph and compare every intermediate tensor and the loss with hand-computed values. Change the batch and rerun the same schedule. No optimizer or training loop is required.

### Graphics

Rasterize two overlapping triangles into an offscreen G-buffer. Generate the vertex and fragment shaders from Lean. The vertex shader transforms positions into clip space. The fragment shader writes a surface normal and base color to separate attachments. Use Vulkan for rasterization and depth testing, and schedule a readback after the draw.

**First test.** Give the triangles distinct colors and normals and draw them in both orders. At an interior pixel where they overlap, check that color, normal and depth all describe the nearer triangle. Check a pixel covered by only one triangle and a background pixel that should retain the clear values. Keep ray tracing for later.

### Deployment

Package both examples as a native application and run it on a machine without a Lean toolchain. Record which runtime libraries and GPU drivers it needs. This tests whether we can ship the same staged programs we build and inspect in Lean.

## 2. Prove that gradients reach the intended parameters

Declare which parameters should be trainable independently of how the network is wired. Generate a backward graph from the loss and run it with the same scheduler. A frozen layer still propagates gradients to its inputs. Its weights stay fixed.

Define gradient connectivity by following the inputs to which each operation propagates derivatives. Prove that every declared trainable parameter has such a path from the loss and that the generated backward graph supplies its gradient result. Check that a parameter used twice receives contributions from both uses.

**First test.** Prove that the encoder receives a gradient through the frozen projection. Then detach the projection’s output deliberately. The check should identify the disconnected encoder and the operation that cut the path. The output layer should still pass.

Keep the network definition in one Lean module and its theorems in a companion module that imports it. A language model can draft proofs there. Keep the claims fixed for review and have Lean check the proofs without admitted steps.

## 3. Bound gradient magnitudes and check precision

A connected path can carry zero. A ReLU can be inactive, or two contributions can cancel. Start with a small case where explicit assumptions on inputs and weights imply a positive lower bound on a gradient’s norm. Exhibit an input where removing an assumption makes that claim false.

Propagate bounds through the forward and backward graphs. Specify storage, multiplication and accumulation formats separately. Account for rounding and narrowing conversions before claiming a floating-point guarantee.

**First test.** Find a concrete input for which a reduction overflows in FP16 and stays finite in FP32. Check whether widening only the accumulator suffices. Report the operation and bounds at compile time, distinguishing a demonstrated overflow from a bound too loose to establish safety.

## 4. Carry the guarantees through GPU compilation

Lower the network’s CPU schedule to simple GPU kernels, starting with one thread per output element. Prove that scheduling preserves graph results, then relate the collective result of the threads to the scheduled operation. For matrix multiplication, show that every output has exactly one writer and that it computes the specified dot product in the stated order.

Prove that the backward graph computes the specified derivatives under explicit conventions for points such as ReLU at zero. Carry the resulting gradient guarantees through lowering by proving that each pass preserves the observable results or meets a stated error bound. Record where the proofs end and which code generator, driver and hardware behavior we still trust.

**First test.** Run the original network and its backward graph on the GPU. Compare with the CPU executor, and state separately which transformations Lean has verified. Then try one optimization, such as fusing bias addition with ReLU, and measure its effect against the unfused GPU baseline on the same device.

# `AGENTS.md`

`CLAUDE.md` is symlinked to `AGENTS.md`; keep all agent instructions in `AGENTS.md`.

## Design

Write code as Per Vognsen's Bitwise is written ([pervognsen/bitwise](https://github.com/pervognsen/bitwise), archived at `tsnl/bitwise`). `main-v1` of `tsnl/esker` is a good example of the same style.

- **Minimal comments.** A name says what a thing is and does; a comment is for what the code cannot show. Do not write doc comments that merely restate a signature.
- **Small functions.**
- **Detailed names.**
- **Minimalist construction:** less code is always desirable. Add no layer, option, or abstraction before something needs it.
- **Give a decision a name once.** Write a helper for a recurring rule or layout decision; do not repeat the conditional or formula where it is needed.
- **Derive, do not carry.** What follows from a value at hand is computed where it is needed, not stored or passed beside it (a shape's element count follows from its dimensions; a contiguous layout follows from its shape). Rely on dependent types and invariants instead of carrying redundant fields or defensively re-checking what the type already guarantees.
- **No switch for what can always be done.** Make stage outputs and invariants cheap rather than optional.
- **One owner for each piece of state**, made in one place and passed explicitly: no globals, no lazy singletons, no `structure` that only wraps another value unless a distinct invariant or typeclass requires it.
- **One question to a pass.** A pass builds a tree or IR that states its answer, and the next pass reads it there. Compute nothing to throw it away, and work nothing out twice: a decision belongs in the earliest IR that has the facts for it.
- **Keep pass boundaries airtight.** A pass reads only the output of the pass immediately before it and never reaches back into an earlier representation or forward into a later one. Copy a small helper or data definition across a boundary rather than leaking imports across stages; a dedicated cleanup pass can deduplicate or factor out shared vocabulary later.
- **Parse, don't validate.** Do not write passes that only check. Encode structural invariants directly in the IR types (`Term Γ tys`, `Slice extent count`, `Perm n`), and where a check is still needed, make it where that fact is worked out for compilation itself rather than in a separate validation pass beforehand.
- **Write interleaved traversals in dependency-injection style.** When multiple analyses or lowerings share a walk, have each local rule take the already-computed results of its sub-nodes as arguments rather than recursing itself, so concerns can be interleaved cleanly in one coordinating traversal.

## Stability

Glean is in active development, and its formats and interfaces churn quickly. Do not add versioning
or backward compatibility: no version fields, migrations, deprecation shims or compatibility flags.
Change every producer and consumer of a format or an interface together, in one change. This section
will be updated after 1.0.

## Factoring Compiler Code

Structure the compiler around its data dependencies rather than feature buckets or arbitrary file-size targets.

### Layers

Imports run one way: `Glean.Core` ← `Glean.Basic` ← `Glean.Std` / `Glean.Lower`. `Core`, `Basic`
and `Std` construct abstract `Core` terms; `Lower` lowers them and compiles them for a device, which
it reaches through `Glean.Runtime`.

- **`Glean.Core` is what a Glean program is:** axes, shapes and `View`s, which give each element of a
  shape an address: an offset, and a stride along each axis, negative to read it from its end. What
  reads a tensor through a view holds the proof that every address is inside it (`View.InRange`);
  scalar datatypes (including FloatLib's `Float16`) and `DType`; the type universe `Ty`,
  in which each tensor has its own dtype; saturated `Prim`, in which `exp` and `sqrt` are those of a
  value as an `f32` whatever its dtype (a device's may differ in the last bits, which WGSL does not
  fix), `convert` changes a tensor's dtype, by value or by its bits, a comparison makes an `i32`
  mask for `select` and `branch`, `coordinate` gives each element its own index along an axis,
  `scatterAdd` is the transpose of a `view` that reads no element twice (each element is what the
  view reads there, or 0), and `scatterAddAt` is that of `gather`, which reads where an `i32` tensor
  of row-major indices says and 0 where an index is outside the buffer, so each is the other's
  gradient; typed positions (`Member`, `HList`) and the intrinsically typed let-normal `Term c tys`,
  whose `Context` `c` holds the values it reads and the labels it may recur to, one per enclosing
  loop. A term's control flow is second-class continuations. `loop` is the only block: it starts a
  body from a state, and its `rest` joins the results of the first iteration that does not `recur`,
  which goes back to the start of a loop the term is in, by its label, with a new state, in tail
  position; a loop whose body never recurs runs once. A term ends in an `exit`, a `recur`, or a
  `branch` between two terms by a one-element `i32` flag, so the two ways out of an iteration carry
  different values and no sum type is needed. `select` picks between values element by element, with
  no control flow. Nothing bounds a loop's iterations, and no value is a function. Every primitive
  but `view` makes a C-contiguous tensor. Views compose by application: `View.rename`, `View.narrow`
  and `View.pick` make one from another, each with a proof that it stays inside whatever tensor that
  one is inside (`View.InRange.rename`, ...). Flattening a view that has gaps would not, so nothing
  does.
- **`Glean.Basic` is the front end, which reads like eager tensor code and traces `Core`:** a
  `Tensor d shape` is the graph that computes a tensor, and holds no numbers. It is a `Prim` applied
  to other tensors, with a hash that stands for the graph, so two values with one graph are one
  value. `Rep ty` is the same type by its `Ty`, for code that is generic over one. Operations are
  plain functions (`a + b`, `x.reduce .add 0`), with no monad. `Tensor.scatterAdd` sums what its
  view repeats, and is a view itself where its view only reorders axes. `iterate` traces
  `Term.loop`: it runs a body over parameters, twice, first to name them, and the body ends in a
  `Step`, a tree of `branch`es whose leaves `exit` with results or `recur` with the next state.
  `stageTerm` makes the `Term` of a traced function in one pass, with a binding for each value its
  results depend on. A value is bound inside a block only if it depends on the block's parameters;
  whatever else the body reads is bound before the block. Over pytrees (`deriving PyTree`, whose
  leaves `F d shape` each have their own dtype) there are `stageFn`, `loop` with `Step.done` and
  `Step.again`, `if_` between two steps, `while_`, `for_`, `whileAtMost`, which inlines a bounded
  number of iterations so that gradients pass through them, and `branch`, which takes the arguments
  its arms compute from. A value that cannot be built is a `Rep.error`, which fails the term that
  depends on it. A numeral is a tensor filled with it (`x - 1`).
- **`Glean.Std` is the standard library** of `Core` constructions and `Term` transforms:
  `Glean.Std.Matmul`, `Glean.Std.Axis` (a slice along one axis of any shape, its transpose, and
  `shift`), `Glean.Std.Scan` (Blelloch's prefix scan: `scan` and `scanBefore`), `Glean.Std.Sort`
  (`argsort`, a radix sort whose passes are unrolled as it is traced, and `sortKey`, which orders
  floats as unsigned integers), `Glean.Std.Index` (`take`, `stack`, and `nonzeroIndices`, which
  compacts each row of a mask), `Glean.Std.Image` (`convolve` and `ssim`), `Glean.Std.Grad` (reverse
  mode, given a proof of `Term.Total`, the decidable proposition that a term has no `recur`, since
  it retraces every step and nothing bounds a loop's, while a branch pulls back through the arm that
  ran and a loop that never recurs through its body; and `valueAndGrad` over pytrees, which traces
  its loss on its own and gives errors for one that depends on a loop that recurs), and
  `Glean.Std.NN` (layers, losses, initialization, optimizers, whose rates are scalars of the
  program, so that it can compute them, among them `adam` with a rate for each leaf, and
  `Optimizer.train`, a training loop traced as one `for_`), without depending on any lowering
  target. Each construction is written in the primitives, so none has a gradient rule or a lowering
  of its own.
- **`Glean.Lower` lowers `Term`s into a `Program`** (`Glean.Lower.IR` for the lowered IR and memory
  layout, `Glean.Lower.Program` for lowering, `Glean.Lower.Fuse` for fusing its kernels), and
  compiles it for WebGPU, the only place programs run. A `Program` has a table of buffers, each with
  its own dtype and shape, and steps that make them: an input, a literal, or a kernel that computes
  over one space and names each buffer it writes and the local it stores there, so one kernel can
  return several values. Each instruction of a kernel has its own dtype. A view costs no step: a
  load reads through it. A tensor that a view reads is C-contiguous, so where `Grad` or the argument
  of a loop gives it a view with gaps, a kernel copies that first, once in a block. A `scatterAdd`
  reads back through its view from the buffer's side: the strides, longest first, divide how far
  an element is from the least address that the view reads into its coordinates. A `gather` is a load
  at an index the kernel computes. A
  `scatterAddAt` is the one step that writes where its data says (`Step.scatter`): the device clears
  its buffer and then adds each value at its index atomically, as `f32` where the values are `f16`,
  since WGSL has atomics for 32-bit words alone. It fuses with nothing, and the order in which it
  adds floats that collide is not fixed, so two runs may round such a sum differently. The buffers
  are in static single assignment form, and the steps are cut into basic blocks: a loop's state and
  a branch's results are the parameters of a block, and a jump to a block known at lowering time
  assigns them. Lowering makes a kernel of each step, and `Program.fuse` then fuses those of each
  block, by ordered typed fusion (`docs/typed-fusion.html`). A step fuses with one it reads only at
  the element it is at, in which what it reads is a local; what it reads through a view that
  broadcasts or permutes stays a buffer. Each reduction first takes into its body what only it
  reads. Kernels that a chain of reads in place connects then have one type; loading one buffer does
  not connect two. Each type, the one over the most elements first, gets one greedy pass, in which a
  kernel joins the first group that no path rules out and that has room for it. Each kernel writes
  the buffers that something outside it reads, and the kernels run after what they load, the one
  that the longest chain waits on first. `Glean.Lower.WGSL` emits each kernel, `Glean.Lower.Reuse`
  gives each buffer but a literal a slot, and `Glean.Lower.Plan` turns a `Program` into a `Plan`
  (WGSL kernels, read-only constants for the literals, buffers, and the ops that dispatch, copy and
  jump, exported as JSON), whose dispatches list what each kernel binds, to read or to write, in
  binding order. `Glean.Lower.Compile` puts it together: `device.compile f` stages `f`, lowers it,
  and loads its plan.
- **A `Buffer d shape` is a tensor's elements on a device.** A compiled function takes and gives
  them, as `P Buffer` over pytrees, so state goes from one run into the next without coming back:
  `F` in a pytree is `Tensor` in a program and `Buffer` outside one. `device.upload` makes a
  buffer of a host vector (`Value d.Host shape`, in row-major order), and `buffer.read` a host vector
  of a buffer, one leaf at a time. There is no pytree of host numbers: load data straight into
  buffers, and make a starting state of constants in a program (`Optimizer.init`). A run copies its
  inputs in and its outputs out, on the device, so no run changes a `Buffer` that exists. Its `bytes`
  are a `Runtime.Buffer`, a `DeviceBuffer` in Rust, whose `wgpu::Buffer` other Rust built with the
  crate can bind; if it writes one, ordering that with the runs is up to it.
- **`Glean.Runtime` binds the Rust runtime to Lean,** and imports nothing of Glean: a `Device`,
  untyped `Buffer`s of bytes, and a `Session`, which is a plan loaded from its JSON. A hand-written
  kernel is a plan with one kernel. `Glean.Lower.Compile` is the only module above it.
- **Values are immutable, and buffers are reused statically.** `Glean.Lower.Reuse` works out where
  each value dies, which is all a reference count would say, and lets a kernel update a dying
  operand in place, whatever its dtype if its elements are as wide, or a later value take the dead
  slot it wastes least in. A slot is as large as the largest value in it, but that of an input, an
  output or a block parameter is exactly that buffer's size, so that the caller's own buffer can
  stand in for it and a jump copies whole slots. A plan so has a fixed set of buffers, however long
  it loops, and a loop that updates its state in place copies nothing. A run may overwrite an input
  once it is dead, since the runtime fills every input before each run; a literal is a constant that
  the compiled program owns and nothing writes.
- **The Rust runtime (`runtime/`, crate `glean`) is the only thing that talks to WebGPU,** through
  the `wgpu` crate. It loads a plan's JSON, which carries no version (see Stability), compiles its
  kernels for a `wgpu::Device`, and records its ops into a command encoder over `Buffers`, which may
  be an application's own. At a loop's condition it stops recording: the caller submits, reads that
  one word back, and resumes. `Session::run` does all of that, from `DeviceBuffer`s to new ones. The
  crate knows nothing of Lean: `runtime/include/glean.h` declares its C ABI (`ffi.rs`), and
  `src/Glean/RuntimeShim.c` adapts that ABI to `Glean.Runtime`'s `@[extern]`s, so Lean never
  handles `wgpu` objects. The Lean side is Linux-only. WGSL is the only shader language:
  kernels needing `f16` require the device's `shader-f16` feature.
- **Integration tests** live in top-level `tests/` and run on a device via `lake test`.

## Build, Scripts, and Workflows

Whenever a new developer-facing feature, Lake script, or workflow is added, document it in this section of the root `AGENTS.md`.

- **Build library and examples:** `lake build` builds the `Glean` library, and links the Rust runtime by running `cargo build --release` on `runtime/` into `.lake/build/runtime` (the `libglean_runtime` extern library) and the shim `RuntimeShim.c` (`libglean_runtime_shim`); `lake build mnist` builds the MNIST example binary (`mnist [steps]`: every step on one batch of 8192, in one run); `lake build splat` builds the Gaussian splatting example (`examples/Splat.lean` and the `Splat` library under `examples/Splat/`, which the tests import too), and `.lake/build/bin/splat [steps] [directory]` trains it (3000 steps by default) on the capture in `data/tandt/truck`, and writes its pictures as PNGs and the Gaussians of every 1000th step as a PLY file (to the gitignored `out/` by default). There are no barrel modules: import the modules you use (`Glean.Std.NN`, `Glean.Lower.Compile`, ...).
- **Run tests:** `lake test` builds and runs `tests/Main.lean`, which runs each of its programs on the device and compares the result, bit for bit where it is exact, with one written in the test or worked out on the host by definition; `#guard`s check what a term or a plan is. A new operation or lowering needs a case there, since nothing else computes what a program should give. `cargo test --release` in `runtime/` runs the runtime's own tests.
- **CPU-only GPU testing (`lavapipe`):** `nix-shell` puts the Vulkan loader on `LD_LIBRARY_PATH` for wgpu. Set `VK_DRIVER_FILES` to Mesa's `lvp_icd*.json` (e.g., `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json lake test`) to run wgpu on software `llvmpipe`.
- **The Gaussian splatting tutorial:** `docs/gaussian-splatting/` is an mdBook whose Lean blocks are included from the `-- ANCHOR: name` ... `-- ANCHOR_END: name` regions of the `Splat` example, so the book cannot drift from code that builds: change the example, not the book. `mdbook build docs/gaussian-splatting` writes it to the gitignored `docs/gaussian-splatting/book/`, and `mdbook serve docs/gaussian-splatting` previews it (`nix-shell` provides `mdbook`). Its chapter `getting-started.md` has the commands that put the capture it trains on, the truck of Tanks and Temples with COLMAP's cameras and points, into the gitignored `data/tandt/truck` (`nix-shell` provides `unzip`). The `raster` package decodes the photographs, and the example shrinks them to `imageSize` as it loads them. `.lake/build/bin/splat` regenerates its figures: copy the PNGs, and not the PLY files, from `out/` to `docs/gaussian-splatting/src/images/` (`oxipng -o 4 --strip safe` makes them smaller). The numbers it prints are the ones the book quotes.
- **C IDE / `clangd` support:** run `lake run compile_flags` to generate the gitignored `compile_flags.txt` at the repo root with Lean's and the runtime's include directories, for `src/Glean/RuntimeShim.c`.

### Thick Implementations, Thin Interfaces

Each module should do real work behind a small, intentional public surface:

- **Pure IR definitions vs. pass logic.** Keep IR inductives, structures, type aliases, and tiny structural helpers in pure data modules (such as `Glean.Core`) with no pass logic. Keep representations independent so downstream passes, tools, and proofs depend only on the earliest IR they need.
- **Thin producer entry points and focused submodules.** When a stage grows large or solves several distinct sub-problems, extract cohesive submodules under the same namespace. Each submodule owns one clear responsibility and exposes only what its callers actually use.
- **Layer submodules acyclically.** Dependencies within a stage should form a clean DAG from shared vocabulary and leaf helpers up to the stage entry point. Pass callbacks or a narrow record/typeclass when a submodule needs to call back into a coordinator.
- **Zero dead exports.** Mark module-internal helpers and supporting lemmas `private`. Every public definition must have a caller outside its module or belong to the module's intended API. Never expose helpers speculatively, and mark them `private` immediately when a refactor makes them internal.

### Pass-Level vs. Interleavable Data Dependencies

Before splitting or fusing compiler logic, classify the data dependency between the two pieces of work:

- **Pass-level (sequential) dependencies.** When the second step may depend on results from *any* node in the graph or tree (whole-graph scheduling, liveness, or buffer planning before codegen), model them as separate sequential passes with an explicit IR or table between them. Do not tangle them into one pass with ad-hoc fixups when a clean pass boundary exists.
- **Interleavable (per-subtree) dependencies.** When two tasks need each other's information on the same subtree, separate each concern into its own function or module and interleave them in one coordinating walk using dependency injection or a narrow callback interface, rather than running redundant recursive passes or dumping both into a monolith.
- **Respect demand-driven evaluation.** Do not force or lower subtrees unconditionally when branches or staged expressions are needed only on demand.
- **Pay modest plumbing overhead for clarity.** Separating interleaved concerns adds a little wiring (passing sub-results, state, or callbacks) and may increase total line count slightly. That trade-off is worth it when each module becomes self-contained and easy to read on its own.

### Data-Oriented Construction and Pipeline Flow

- **Prefer declarative construction over imperative mutation.** Build vectors, arrays, and lists functionally (`Vector.ofFn`, `Array.ofFn`, `map`, `foldl`) rather than initializing an empty `let mut` accumulator and pushing in a loop. Avoiding mutation shrinks the surface area surrounding code and proofs must reason about, and makes construction readable at a glance. Mutate only where the algorithm inherently requires it.
- **Keep the top-level pipeline flat.** Bind each stage's output to its own `let` variable in sequence rather than nesting stage calls (`a (b (c x))`).
- **Make discarded results explicit.** When calling a function solely for its checking or monadic effect, bind the discarded result explicitly (`let _ ← ...` or `let _ := ...`) so it reads as intentional forcing, not a stray expression.

### One Home for Each Rule

- **Compress repeated walks, tables, and twin nodes.** Every structural rule should live in one place: one traversal helper, one table instead of parallel lookup maps. When two IR constructors or types differ only by a flag or small enum, unify them, and attach facts directly to the node that owns them instead of passing side-tables down the pipeline.
- **Express high-level operations through the core IR, not special-case fast paths.** Build composite operations (such as `bmatmul` and `matmul` from `broadcast`, `permute`, `elementwise`, and `reduce`) on top of the core IR and ordinary typeclass instances rather than special-casing them in evaluators or compiler passes. Optimizations and proofs over the core IR then benefit every operation equally.

## Lean Style and Formatting

- Format Lean code by hand (do not add `lean-fmt`).
- Cap lines at **100 columns**.
- Use **2-space indentation**, including indenting the contents of `mutual ... end` blocks by 2 spaces.
- **`autoImplicit = false`** is set in `lakefile.lean`: always bind every type and value parameter explicitly (`{shape : Shape}`, `{DType : Type}`, etc.).
- Follow standard Lean 4 naming: `UpperCamelCase` for types, namespaces, and `Prop` predicates; `lowerCamelCase` for functions, fields, and constructors; `lower_snake_case` for theorems.
- Never use a `_` prefix to hide top-level symbols; use `private` for module-internal definitions and lemmas (reserve `_` for unused bindings and wildcards).
- Delineate major type/API sections with three-line comment blocks (`--`, `-- Title`, `--`), grouping `private` helpers and supporting lemmas in clean layers right before the public definitions that depend on them (since Lean requires declaration-before-use).
- Keep short single-argument headers on one line; spill multi-argument `def` signatures and `inductive` constructors across lines with binders indented 4 spaces and the return type `: ...` indented 2 spaces:

```lean
def Tensor.broadcast
    {d : DType}
    {shape : Shape}
    (t : Tensor d shape)
    (leading : Shape)
  : Tensor d (leading ++ shape) :=
  t.view (·.broadcast leading)

inductive Term : List Ty → List Ty → Type where
  | exit {Γ : List Ty} {tys : List Ty} (vars : Vars Γ tys) : Term Γ tys
  | let_ {Γ : List Ty} {args : List Ty} {res : Ty} {tys : List Ty}
      (p : Prim args res)
      (operands : Vars Γ args)
      (body : Term (res :: Γ) tys)
    : Term Γ tys
```

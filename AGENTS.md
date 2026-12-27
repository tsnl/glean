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

Imports run one way: `Glean.HList` ← `Glean.Core` ← `Glean.PyTree` ← `Glean.Basic` ← `Glean.Graph` ←
`Glean.Std` / `Glean.Lower`. `Basic` and `Std` compose `Core` terms; `Lower` lowers their graph and
compiles it for a device, which it reaches through `Glean.Runtime`.

- **`Glean.HList` is typed lists,** and imports nothing: an `HList F xs` has an `F x` for each entry
  `x` of the list `xs`, and a `Member x xs` is a position of `x` in it.
- **`Glean.Core` is what a Glean program is:** axes, shapes and `View`s, which give each element of a
  shape an address: an offset, and a stride along each axis, negative to read it from its end. What
  reads a tensor through a view holds the proof that every address is inside it (`View.InRange`);
  `DType`s, each with a `Host` type that holds its values (FloatLib's `Float16`, for `f16`);
  and graphs. An `Op` makes one or more tensors, each of them C-contiguous, and
  says their types; only `branch` and `loop` make several. A `Term Γ ty` is one tensor in the scope
  `Γ`, as a program is composed: a `Var` of the scope, or one result of an `Op` read through a view.
  Operands are terms, so what an op makes has to be taken apart before anything reads it, as a Go
  function's results do, and there are no tuples. A `Context` has a `Frame` for each binder around a
  term: the state of each loop, the parameters of a loss, and the inputs of the program. An op from
  an outer scope is read by a de Bruijn `Index`. A `Block Γ outs` is the same graph with each op
  bound once, by a `let_` that names all it makes, in the block that computes it. What a `lazy`
  binds is computed when something first reads it, if anything does. `Op` takes its operands and its
  arms and bodies as parameters, so both forms have one list of ops. Of these, `exp` and `sqrt` are
  those of a value as an `f32` whatever its dtype (a device's may differ in the last bits, which
  WGSL does not fix), `convert` changes a tensor's dtype, by value or by its bits, a comparison
  makes an `i32` mask, `coordinate` gives each element its own index along an axis, `scatterAdd` is
  the transpose of reading through a view that reads no element twice (each element is what the view
  reads there, or 0), and `scatterAddAt` is that of `gather`, which reads where an `i32` tensor of
  row-major indices says and 0 where an index is outside the tensor, so each is the other's
  gradient. `select` picks element by element between two tensors that are both computed, and
  `branch` computes one of its arms, by a one-element flag. `loop` runs its body on a state, and
  then on each state that it makes, for as long as the flag it makes in front of the state is
  nonzero, and makes the last state; nothing bounds how many times it runs. Views compose by
  application: `View.rename`, `View.narrow` and `View.pick` make one from another, each with a proof
  that it stays inside whatever tensor that one is inside (`View.InRange.rename`, ...). Flattening a
  view that has gaps would not, so nothing does.
- **`Glean.PyTree` holds a value for each tensor of a record:** `deriving PyTree` gives a structure
  whose leaves are `F d shape` the types of its leaves, and the conversions to and from a typed list
  of them.
- **`Glean.Basic` composes graphs, and reads like eager tensor code:** a `Tensor Γ d shape` is a
  `Term` in the scope `Γ`, so it holds no numbers. Operations are plain functions (`a + b`,
  `x.reduce .add 0`) that build an `Op`, with no monad and no tracing. What does not fit together is
  a type error, but for a few programs that lowering rejects, as one that takes the `max` of no
  elements. A function works in any scope: a file has `variable {Γ : Context}`. A term from outside
  a loop is coerced into its scope, and an operator or a flag takes terms of two scopes as they are.
  `branch`, `loop`, `while_`, `for_` and `whileAtMost` work on whatever `Tensors` knows how to take
  apart: a tensor, a tuple or a pytree. The body of a `loop` gives a `Step`, which is a flag and a
  state: `.recur next` is `(1, next)`, and `.break last` is `(0, last)`. A function that loops says
  `[Loops Γ]`, which the scope of a loss is not. `whileAtMost` is a bounded number of `branch`es, so
  gradients pass through it. `Tensor.scatterAdd` sums what its view repeats, and is a view itself
  where its view only reorders axes. A numeral is a tensor filled with it (`x - 1`).
- **`Glean.Graph` makes the `Block` of some terms:** `graphOf f` is that of a program. An op has a
  number, by what it does and by the numbers of what it reads, so that equal ones are one wherever
  they are written, but for loops, of which only some are found. It is bound once, in the innermost
  block around all that reads it, but outside each loop whose state it does not read. If that block
  is sure to need it, the block computes it. If only some arms do, it is `lazy`, in one value with
  what else those arms need. What nothing needs of a branch or a loop is left out. So an arm that is
  not taken computes nothing, and a loop computes what its rounds share when the first of them needs
  it. `Glean.Print` writes a `Block` as text, a line for each op.
- **`Glean.Std` is the standard library** of constructions over terms:
  `Glean.Std.Matmul`, `Glean.Std.Axis` (a slice along one axis of any shape, its transpose, and
  `shift`), `Glean.Std.Scan` (Blelloch's prefix scan: `scan` and `scanBefore`), `Glean.Std.Sort`
  (`argsort`, a radix sort whose passes are unrolled in the graph, and `sortKey`, which orders
  floats as unsigned integers), `Glean.Std.Index` (`take`, `stack`, and `nonzeroIndices`, which
  compacts each row of a mask), `Glean.Std.Image` (`convolve` and `ssim`), `Glean.Std.Grad` (reverse
  mode over the `Block` of a loss, where a branch pulls back through the arm that it took; and
  `valueAndGrad` over pytrees, whose loss is written for any scope, so that one that loops, or that
  reads a tensor it is not given, does not type-check), and `Glean.Std.NN` (layers, losses,
  initialization, optimizers, whose rates are scalars of the program, so that it can compute them,
  among them `adam` with a rate for each leaf, and `Optimizer.train`, a training loop that is one
  `for_`), without depending on any lowering target. Each construction is written in the primitives,
  so none has a gradient rule or a lowering of its own.
- **`Glean.Lower` lowers a `Block` into a `Program`** (`Glean.Lower.IR` for the lowered IR and
  memory layout, `Glean.Lower.Program` for lowering, `Glean.Lower.Fuse` for fusing its kernels), and
  compiles it for WebGPU, the only place programs run. A `Program` has a table of buffers, each with
  its own dtype and shape, and steps that make them: an input, a literal, or a kernel that computes
  over one space and names each buffer it writes and the local it stores there, so one kernel can
  return several values. Each instruction of a kernel has its own dtype. A view costs no step: a
  load reads through it. What a jump assigns to a block's parameter is a whole buffer, so a kernel
  copies a view with gaps first, once in a block. A `scatterAdd` reads back through its view from
  the buffer's side: the strides, longest first, divide how far an element is from the least address
  that the view reads into its coordinates. A `gather` is a load at an index the kernel computes. A
  `scatterAddAt` is the one step that writes where its data says (`Step.scatter`): the device clears
  its buffer and then adds each value at its index atomically, as `f32` where the values are `f16`,
  since WGSL has atomics for 32-bit words alone. It fuses with nothing, and the order in which it
  adds floats that collide is not fixed, so two runs may round such a sum differently. The buffers
  are in static single assignment form, and the steps are cut into basic blocks: a loop's state and
  a branch's results are the parameters of a block, and a jump to a block known at lowering time
  assigns them. A lazy value is a thunk: the blocks that make it, which the block before them passes
  by (`defer`), and which run in front of each block that reads it (`demand`), but only once since
  they were passed. Lowering makes a kernel of each step, and `Program.fuse` then fuses those of
  each block, by ordered typed fusion (`docs/typed-fusion.html`). A step fuses with one it reads
  only at the element it is at, in which what it reads is a local; what it reads through a view that
  broadcasts or permutes stays a buffer. Each reduction first takes into its body what only it
  reads. Kernels that a chain of reads in place connects then have one type; loading one buffer does
  not connect two. Each type, the one over the most elements first, gets one greedy pass, in which a
  kernel joins the first group that no path rules out and that has room for it. Each kernel writes
  the buffers that something outside it reads, and the kernels run after what they load, the one
  that the longest chain waits on first. `Glean.Lower.WGSL` emits each kernel, `Glean.Lower.Reuse`
  gives each buffer but a literal a slot, and `Glean.Lower.Plan` turns a `Program` into a `Plan`
  (WGSL kernels, read-only constants for the literals, buffers, and the ops that dispatch, copy,
  jump and run thunks, exported as JSON), whose dispatches list what each kernel binds, to read or
  to write, in binding order. `Glean.Lower.Compile` puts it together: `device.compile f` stages `f`,
  lowers it, and loads its plan.
- **A `Buffer d shape` is a tensor's elements on a device.** A compiled function takes and gives
  them, as `P Buffer` over pytrees, so state goes from one run into the next without coming back:
  `F` in a pytree is `Tensor` in a program and `Buffer` outside one. `device.upload` makes a
  buffer of a host vector (`Value d shape`, in row-major order), and `buffer.read` a host vector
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
  stand in for it and a jump copies whole slots. A thunk's slots are its own, since it can run while
  anything made after it was passed is live. A plan so has a fixed set of buffers, however long
  it loops, and a loop that updates its state in place copies nothing. A run may overwrite an input
  once it is dead, since the runtime fills every input before each run; a literal is a constant that
  the compiled program owns and nothing writes.
- **The Rust runtime (`runtime/`, crate `glean`) is the only thing that talks to WebGPU,** through
  the `wgpu` crate. It loads a plan's JSON, which carries no version (see Stability), compiles its
  kernels for a `wgpu::Device`, and records its ops into a command encoder over `Buffers`, which may
  be an application's own. At a condition it stops recording: the caller submits, reads that one
  word back, and resumes. A `Run` says how far one has come, and which thunks it has run, so which
  of those to run costs no read. `Session::run` does all of that, from `DeviceBuffer`s to new ones.
  The crate knows nothing of Lean: `runtime/include/glean.h` declares its C ABI (`ffi.rs`), and
  `src/Glean/RuntimeShim.c` adapts that ABI to `Glean.Runtime`'s `@[extern]`s, so Lean never handles
  `wgpu` objects. The Lean side is Linux-only. WGSL is the only shader language: kernels needing
  `f16` require the device's `shader-f16` feature.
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
    (t : Tensor Γ d shape)
    (leading : Shape)
  : Tensor Γ d (leading ++ shape) :=
  t.view (·.broadcast leading)

inductive Block : Context → List Ty → Type where
  | return {Γ : Context} {outs : List Ty} (results : Vars Γ outs) : Block Γ outs
  | let_ {Γ : Context} {made outs : List Ty}
      (op : Op Var Block Γ made)
      (rest : Block ({ tys := made } :: Γ) outs)
    : Block Γ outs
```

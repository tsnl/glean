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
- **Parse, don't validate.** Do not write passes that only check. Encode structural invariants directly in the IR types (`Fn d shape`, `Slice extent count`, `Perm n`), and where a check is still needed, make it where that fact is worked out for compilation itself rather than in a separate validation pass beforehand.
- **Write interleaved traversals in dependency-injection style.** When multiple analyses or lowerings share a walk, have each local rule take the already-computed results of its sub-nodes as arguments rather than recursing itself, so concerns can be interleaved cleanly in one coordinating traversal.

## Stability

Glean is in active development, and its formats and interfaces churn quickly. Do not add versioning
or backward compatibility: no version fields, migrations, deprecation shims or compatibility flags.
Change every producer and consumer of a format or an interface together, in one change. This section
will be updated after 1.0.

## Factoring Compiler Code

Structure the compiler around its data dependencies rather than feature buckets or arbitrary file-size targets.

### Layers

Imports run one way: `Glean.Core` ← `Glean.PyTree` ← `Glean.Basic` ← `Glean.Std` / `Glean.Lower`.
`Basic` and `Std` compose tensors out of `Core`'s rules; `Lower` compiles them for a device, which
it reaches through `Glean.Runtime`. `Glean.Util` has what the layers above `Core` share and `Core`
does not need: typed lists, which import nothing, and what both `Std` and `Lower` need to go through
a program, which imports `Core` alone.

- **`Glean.Core` is what a Glean program is.** The comment at its top works out why it is what it
  is: read that before changing it. A `Fn` is a function that makes one tensor, C-contiguous, by one
  of three rules. `param` is what the caller gives. `map` computes a `ScalarFn` of what its operands
  have at each place. `remap` moves elements from places to places, which are `i32` tensors, and
  folds those that meet by a `Fold`. A `Tensor` is a `Fn` read through a `View`, which gives each
  element of a shape an address: an offset, and a stride along each axis, which may be zero or
  negative. What reads a tensor through a view holds the proof that every address is inside it
  (`View.InRange`). Views compose by application: `View.rename`, `View.narrow` and `View.pick` make
  one from another, each with a proof that it stays inside whatever tensor that one is inside
  (`View.InRange.rename`, ...). Flattening a view that has gaps would not, so nothing does. There
  are no variables, scopes, branches or loops.
- **`Glean.PyTree` holds a value for each tensor of a record:** `deriving PyTree` gives a structure
  whose leaves are `F d shape` the types of its leaves, and the conversions to and from a typed list
  of them. That list is an `HList` of `Glean.Util.HList`, which only pytrees use: an `HList F xs`
  has an `F x` for each entry `x` of the list `xs`, and a `Member x xs` is a position of `x` in it.
- **`Glean.Basic` composes tensors, and reads like eager tensor code:** a `Tensor d shape` holds no
  numbers. `a + b` and `x.reduce .add 0` are plain Lean functions that build `Fn`s, with no monad
  and no tracing. What does not fit together is a type error. A numeral is a tensor filled with it
  (`x - 1`). `slice`, `broadcast`, `swapAxes` and the like only change the view. All else that moves
  elements is a line of `Tensor.remap`, which is a view too where all that it does is to read one
  and rename its axes: `reduce`, `sum`, `gather`, `scatter` and `scatterAdd`, the transpose of
  reading through a view.
- **`Glean.Util.Graph` has the `Fn`s of a program, each once and after what it reads.** A tensor
  holds what it reads as a tree, in which a `Fn` that is read twice is there twice, so to walk the
  tree of the splat example's step would take longer than anyone has. Whatever goes through a
  program goes through its graph (`Graph.of`), and knows a `Fn` by its number there. `Fn`s that are
  equal have one number, wherever they were made. `Glean.Util.Print` writes a graph as text, a line
  for each `Fn`.
- **`Glean.Std` is the standard library** of constructions over tensors: `Glean.Std.Matmul`,
  `Glean.Std.Axis` (a slice along one axis of any shape, its transpose, and `shift`),
  `Glean.Std.Scan` (Blelloch's prefix scan: `scan` and `scanBefore`), `Glean.Std.Sort` (`argsort`, a
  radix sort whose passes are unrolled in the graph, and `sortKey`, which orders floats as unsigned
  integers), `Glean.Std.Index` (`take`, `stack`, and `nonzeroIndices`, which compacts each row of a
  mask), `Glean.Std.Image` (`convolve` and `ssim`), `Glean.Std.Grad` (`y.grad xs`, by reverse mode,
  with respect to any tensors, where all else that `y` reads is constant), and `Glean.Std.NN`
  (layers, losses, initialization, and optimizers, whose rates are scalars of the program, so that
  it can compute them, among them `adam` with a rate for each leaf), without depending on any
  lowering target. Each construction is written in the three rules, so none has a gradient rule or a
  lowering of its own.
- **`Glean.Lower` compiles tensors for WebGPU,** the only place programs run, in passes that each
  read only what the one before made. `Glean.Lower.IR` is what they hand on.
  - **`Glean.Lower.Program` lowers each `Fn` alone,** to a `Kernel` or a few, after
    `linalg.generic` of MLIR: at each place of a space, a thread computes an expression, whose
    result goes to its own place or, by atomics, to one that it computes. A `FoldLoop` may come
    first, which folds from the identity of its fold. Each makes one *value*, which has no buffer
    yet. Constants and `index` are computed where they are read, and a view costs no kernel, as a
    load reads through it. A remap to a view takes no atomics. One thread folds what is along an
    axis that the view does not step along, an axis to a kernel, and the rest is read back from the
    side of the result (`Inst.spread`): the strides, longest first, divide how far a place is from
    the least that the view reads into coordinates. Only a remap to places that are data (or to a
    view with axes that overlap, which nothing in Glean makes) folds atomically. Either way a fold
    of `f16`s is worked out in `f32`s and rounded once: WGSL has atomics for 32-bit words alone, and
    a sum of `f16`s stops growing at 2048 ones. The order in which floats that meet are added by
    atomics is not fixed, and two runs may round such a sum differently.
  - **`Glean.Lower.Fuse` makes fewer kernels of those,** and that settles what has a buffer: a value
    that a kernel reads and another makes, or that the caller gives or takes. A map that is read
    only in place is computed where it is read, as a local, if one kernel has all of its readers. If
    several do, each computes it for itself if it loads one value at most, since to load that is no
    more work than to load what the map makes. What is left fuses by ordered typed fusion
    (`docs/typed-fusion.html`). Kernels that a chain of reads in place connects have one type;
    loading one buffer does not connect two. Each type, the one over the most elements first, gets
    one greedy pass, in which a kernel joins the first group that no path rules out and that has
    room for it: eight buffers, and one fold. No kernel computes a local twice: what two both
    compute, the kernel that they make computes once. The kernels stay in an order that they can
    run in.
  - **`Glean.Lower.Reuse` gives each value that needs one a buffer,** and `Glean.Lower.Plan` turns
    the program into a `Plan`, exported as JSON: buffers, the WGSL that `Glean.Lower.WGSL` emits,
    and dispatches, which list the buffers that each kernel binds, in binding order. A select of a
    value over another select of it is emitted as one select of both masks. That is only there to
    circumvent a bug in NVIDIA's driver, whose compiler picks wrongly between the two
    (`docs/nvidia-select-bug.md`): do not take it out without the test `pickedByEither` passing on
    that driver.
  - **Nothing schedules yet.** How a kernel's work is laid out over threads, in tiles or in parts of
    a fold, is to be a pass of its own after fusion. For now a kernel has a thread for each place
    that it writes.
  - **`Glean.Lower.Compile` puts it together:** `Program.stage f` lowers `f` and fuses its kernels,
    and `device.compile f` loads the plan of that.
- **A `Buffer d shape` is a tensor's elements on a device.** A compiled function takes and gives
  them, as `P Buffer` over pytrees, so state goes from one run into the next without coming back:
  `F` in a pytree is `Tensor` in a program and `Buffer` outside one. `device.upload` makes a buffer
  of a host vector (`Value d shape`, in row-major order), and `buffer.read` a host vector of a
  buffer, one leaf at a time. There is no pytree of host numbers: load data straight into buffers,
  and make a starting state of constants in a program (`Optimizer.init`). A run copies its inputs in
  and its outputs out, on the device, so no run changes a `Buffer` that exists. Its `bytes` are a
  `Runtime.Buffer`, a `DeviceBuffer` in Rust, whose `wgpu::Buffer` other Rust built with the crate
  can bind; if it writes one, ordering that with the runs is up to it.
- **`Glean.Runtime` binds the Rust runtime to Lean,** and imports nothing of Glean: a `Device`,
  untyped `Buffer`s of bytes, and a `Session`, which is a plan loaded from its JSON. A hand-written
  kernel is a plan with one kernel. `Glean.Lower.Compile` is the only module above it.
- **Values are immutable, and buffers are reused statically.** `Glean.Lower.Reuse` works out where
  each value dies, which is all a reference count would say, and lets a kernel update a dying
  operand in place, whatever its dtype if its elements are as wide, or a later value take the dead
  buffer it wastes least in. A buffer is as large as the largest value in it, but that of an input
  or an output is exactly that value's size, so that the caller's own buffer can stand in for it. So
  an unrolled loop that updates its state in place needs no more buffers for more rounds. A run may
  overwrite an input once it is dead, since the runtime fills every input before each run.
- **The Rust runtime (`runtime/`, crate `glean`) is the only thing that talks to WebGPU,** through
  the `wgpu` crate. It loads a plan's JSON, which carries no version (see Stability), compiles its
  kernels for a `wgpu::Device`, and records its dispatches into a command encoder over `Buffers`,
  which may be an application's own. `Session::run` does all of that, from `DeviceBuffer`s to new
  ones. The crate knows nothing of Lean: `runtime/include/glean.h` declares its C ABI (`ffi.rs`),
  and `src/Glean/RuntimeShim.c` adapts that ABI to `Glean.Runtime`'s `@[extern]`s, so Lean never
  handles `wgpu` objects. The Lean side is Linux-only. WGSL is the only shader language: kernels
  needing `f16` require the device's `shader-f16` feature.
- **`Glean.Next` is a second core, which is to replace the first,** and all of `Glean.Basic`,
  `Glean.Std` and `Glean.Lower` with it. All examples are written in it. Until the first is taken out
  both are here, and neither calls the other. `Glean.Next` shares `DType`, `ScalarFn`, the runtime,
  `Plan`, and the text of single operations in `Glean.Lower.WGSL`. The comment at the top of
  `Glean.Next.Core` works out what it is: read that before changing it. A program says what one
  element is, and values are numbers, structures of values, and arrays of them. `examples/Five.lean`
  has five kinds of program in it.
  - **`Core` has types and terms, and `Value` is what programs are written in:** arrays, lists that
    are as long as the data says (`Seq`), loops, `deriving Value` for structures, and the notation. A
    term binds variables by number, and two terms are the same if they are one in memory. A read
    outside of an array gives 0.
  - **`Grad` has a rule for each term,** whose answer is a term, so a gradient is a program and has
    gradients of its own. `Eval` gives what a program says by definition, on the host and in 64 bits.
  - **`Std` is its library,** written in the language itself: `Lists` (running sums, `argsort`, and
    `Rows`, which has a list for each of many), `Vec3`, for the host and for programs alike, `Image`
    (`blur`, `ssim`), and `Train` (`momentum`, `Adam`), whose steps are for a value of any type.
  - **`Lower` turns terms into functions of places** (`Functions`), each of which calls only those
    before it: a table, which says what is added to zeros, or a loop. Its numbers are formulas
    (`Formula`), which bind nothing, so none can mean something else where it is put. No function is
    inside another, and two that do the same are one.
  - **`Stored` picks the tables that are written to buffers.** This is only about which takes less
    work: all else is computed where it is called.
  - **`Shader` writes a kernel for each of those,** each line in the outermost block that knows all
    it is made of, and `Lines` keeps the lines that something needs. A loop has all of its states
    at first, and a thread remembers only those that something reads out of order. Three things there
    only circumvent bugs of NVIDIA's driver: how a choice is hidden from another
    (`docs/nvidia-select-bug.md`), how states that are arrays are remembered, and when the last one
    is (`docs/nvidia-loops.md`). Do not take them out without `checkDriver` in `tests/Next.lean`
    passing on that driver.
  - **`Compile` puts it together:** `device.compileNext f` runs `f` on `Buffers`, which `device.put`
    makes of a value of the host, and `Buffers.get` brings back.
  - **What it refuses, with a message:** a kernel that reads more than seven buffers (values that are
    used together, as fields of one structure in one array, take one), and a loop
    whose states take more memory than a thread has. There are no 16-bit floats yet.
- **Integration tests** live in top-level `tests/` and run on a device via `lake test`.

## Build, Scripts, and Workflows

Whenever a new developer-facing feature, Lake script, or workflow is added, document it in this section of the root `AGENTS.md`.

- **Build library and examples:** `lake build` builds the `Glean` library, and links the Rust runtime by running `cargo build --release` on `runtime/` into `.lake/build/runtime` (the `libglean_runtime` extern library) and the shim `RuntimeShim.c` (`libglean_runtime_shim`); `lake build mnist` builds the MNIST example binary (`mnist [steps]`: every step on one batch of 8192); `lake build splat` builds the Gaussian splatting example (`examples/Splat.lean` and the `Splat` library under `examples/Splat/`, which the tests import too), and `.lake/build/bin/splat [steps] [directory]` trains it (3000 steps by default) on the capture in `data/tandt/truck`, and writes its pictures as PNGs and the Gaussians of every 1000th step as a PLY file (to the gitignored `out/` by default). There are no barrel modules: import the modules you use (`Glean.Std.NN`, `Glean.Lower.Compile`, ...).
- **Run tests:** `lake test` builds and runs `tests/Main.lean`, which runs each of its programs on the device and compares the result, bit for bit where it is exact, with one written in the test or worked out on the host by definition; `#guard`s check what a graph is. It also runs 100 random remaps, and as many random programs of many ops and their gradients, and compares each with what the three rules say by definition; `lake test -- 5000` runs that many of both. `tests/Next.lean` does the same for `Glean.Next`: the programs of `examples/Five.lean`, and as many random ones, in which whatever makes a value of a type may be picked where one is needed. `tests/Examples.lean` has the tests of `Glean.Next.Std` and of the splat example. A new operation or lowering needs a case there, since nothing else computes what a program should give. `cargo test --release` in `runtime/` runs the runtime's own tests.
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
- **Express high-level operations through the core IR, not special-case fast paths.** Build composite operations (such as `bmatmul` and `matmul` from views, a product, and `reduce`) on top of the core IR and ordinary typeclass instances rather than special-casing them in evaluators or compiler passes. Optimizations and proofs over the core IR then benefit every operation equally.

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
  t.rename (fun i => ⟨leading.size + i.val, by simp⟩) (by simp)

inductive TensorsOfShape : List DType → Shape → Type where
  | nil {shape : Shape} : TensorsOfShape [] shape
  | cons {d : DType} {args : List DType} {shape : Shape}
      (x : Tensor d shape)
      (rest : TensorsOfShape args shape)
    : TensorsOfShape (d :: args) shape
```

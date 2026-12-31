# `AGENTS.md`

`CLAUDE.md` is symlinked to `AGENTS.md`; keep all agent instructions in `AGENTS.md`.

## Design

Write code as Per Vognsen's Bitwise is written ([pervognsen/bitwise](https://github.com/pervognsen/bitwise), archived at `tsnl/bitwise`). `main-v1` of `tsnl/esker` is a good example of the same style.

- **Minimal comments.** A name says what a thing is and does; a comment is for what the code cannot show. Do not write doc comments that merely restate a signature.
- **Small functions.**
- **Detailed names.**
- **Minimalist construction:** less code is always desirable. Add no layer, option, or abstraction before something needs it.
- **Give a decision a name once.** Write a helper for a recurring rule or layout decision; do not repeat the conditional or formula where it is needed.
- **Derive, do not carry.** What follows from a value at hand is computed where it is needed, not stored or passed beside it (how many words a value takes follows from its type; a dense layout follows from the sizes of its axes). Rely on dependent types and invariants instead of carrying redundant fields or defensively re-checking what the type already guarantees.
- **No switch for what can always be done.** Make stage outputs and invariants cheap rather than optional.
- **One owner for each piece of state**, made in one place and passed explicitly: no globals, no lazy singletons, no `structure` that only wraps another value unless a distinct invariant or typeclass requires it.
- **One question to a pass.** A pass builds a tree or IR that states its answer, and the next pass reads it there. Compute nothing to throw it away, and work nothing out twice: a decision belongs in the earliest IR that has the facts for it.
- **Keep pass boundaries airtight.** A pass reads only the output of the pass immediately before it and never reaches back into an earlier representation or forward into a later one. Copy a small helper or data definition across a boundary rather than leaking imports across stages; a dedicated cleanup pass can deduplicate or factor out shared vocabulary later.
- **Parse, don't validate.** Do not write passes that only check. Encode structural invariants directly in the IR types (`Term t`, `Formula d`, `Index n`), and where a check is still needed, make it where that fact is worked out for compilation itself rather than in a separate validation pass beforehand.
- **Write interleaved traversals in dependency-injection style.** When multiple analyses or lowerings share a walk, have each local rule take the already-computed results of its sub-nodes as arguments rather than recursing itself, so concerns can be interleaved cleanly in one coordinating traversal.

## Stability

Glean is in active development, and its formats and interfaces churn quickly. Do not add versioning
or backward compatibility: no version fields, migrations, deprecation shims or compatibility flags.
Change every producer and consumer of a format or an interface together, in one change. This section
will be updated after 1.0.

## Factoring Compiler Code

Structure the compiler around its data dependencies rather than feature buckets or arbitrary file-size targets.

### Layers

Imports run one way: `Glean.Scalar` ← `Glean.Core` ← `Glean.Value` ← `Glean.Grad` / `Glean.Std` make
the language, and know nothing of a device. `Glean.Lower` compiles its terms, and reaches a device
through `Glean.Runtime`.

- **`Glean.Core` is what a Glean program is.** The comment at its top works out why it is what it
  is: read that before changing it. A program says what one element is, and values are numbers,
  structures of values, and arrays of them. A `Term` binds variables by number, and two terms are the
  same if they are one in memory (`AnyTerm`), as equal ones are after `Terms.of`. A read outside of
  an array gives 0. `Glean.Scalar` has the types of numbers and what is computed of them, and
  `Glean.Numbers` the arithmetic, for the numbers of a program and for the compiler's formulas.
- **`Glean.Value` is what programs are written in:** plain Lean functions that build terms, with no
  monad. It has arrays, lists that are as long as the data says (`Seq`), loops, `deriving Value` for
  structures, and the notation. A `Seq` is not a value: nobody has all of it.
- **`Glean.Grad` has a rule for each term,** whose answer is a term, so a gradient is a program and
  has gradients of its own. `Glean.Eval` gives what a program says by definition, on the host and in
  64 bits, and `Term.pretty` in `Glean.Print` writes it as text.
- **`Glean.Std` is the library,** written in the language itself, so nothing in it has a gradient
  rule or a lowering of its own: `Lists` (running sums, `argsort`, and `Rows`, which has a list for
  each of many), `Vec3`, for the host and for programs alike, `Image` (`blur`, `ssim`), and `Train`
  (`momentum`, `Adam`), whose steps are for a value of any type.
- **`Glean.Lower` compiles programs for WebGPU,** the only place they run, in passes that each read
  only what the one before made.
  - **`Program` turns terms into functions of places** (`Functions`), each of which calls only those
    before it: a table, which says what is added to zeros, or a loop. Its numbers are formulas
    (`Formula`), which bind nothing, so none can mean something else where it is put. No function is
    inside another, and two that do the same are one.
  - **`Stored` picks the tables that are written to buffers.** This is only about which takes less
    work: all else is computed where it is called.
  - **`Shader` writes a kernel for each of those.** `Elements` has the lines for an element of a
    table and for a loop, each in the outermost block that knows all it is made of (`Code`), and
    `Lines` keeps those that something needs. A loop has all of its states at first, and a thread
    remembers only those that something reads out of order. In `Groups`, threads that add to one
    place add up what they have first. Three things in `Elements` only circumvent bugs of NVIDIA's
    driver: how a choice is hidden from another (`docs/nvidia-select-bug.md`), how states that are
    arrays are remembered, and when the last one is (`docs/nvidia-loops.md`). Do not take them out
    without `checkDriver` in `tests/Programs.lean` passing on that driver.
  - **`Compile` puts it together:** `Lower.planOf f` is a `Plan`, exported as JSON: buffers, WGSL
    kernels, and dispatches, which list the buffers that each kernel binds, in binding order.
    `device.compile f` loads it, and gives a function from `Buffers` to `Buffers`, which stay on the
    device from one run to the next. `device.put` makes them of a value of the host, and
    `Buffers.get` brings that back. A run copies its inputs in and its outputs out, on the device, so
    no run changes `Buffers` that exist.
  - **What it refuses, with a message:** a kernel that reads more than seven buffers (values that
    are used together, as fields of one structure in one array, take one), and a thread with more
    than 4096 words of its own, for the states of loops and the arrays that it puts together. There
    are no 16-bit floats.
  - **The order in which threads add floats to one place is not fixed,** and two runs may round such
    a sum differently.
- **`Glean.Runtime` binds the Rust runtime to Lean,** and imports nothing of Glean: a `Device`,
  untyped `Buffer`s of bytes, and a `Session`, which is a plan loaded from its JSON. A hand-written
  kernel is a plan with one kernel. `Glean.Lower.Compile` is the only module above it.
- **The Rust runtime (`runtime/`, crate `glean`) is the only thing that talks to WebGPU,** through
  the `wgpu` crate. It loads a plan's JSON, which carries no version (see Stability), compiles its
  kernels for a `wgpu::Device`, and records its dispatches into a command encoder over `Buffers`.
  `Session::run` does all of that, from `DeviceBuffer`s to new ones. The crate knows nothing of
  Lean: `runtime/include/glean.h` declares its C ABI (`ffi.rs`), and `src/Glean/RuntimeShim.c`
  adapts that ABI to `Glean.Runtime`'s `@[extern]`s, so Lean never handles `wgpu` objects. The Lean
  side is Linux-only. WGSL is the only shader language.
- **Integration tests** live in top-level `tests/` and run on a device via `lake test`.

## Build, Scripts, and Workflows

Whenever a new developer-facing feature, Lake script, or workflow is added, document it in this section of the root `AGENTS.md`.

- **Build library and examples:** `lake build` builds the `Glean` library, and links the Rust runtime by running `cargo build --release` on `runtime/` into `.lake/build/runtime` (the `libglean_runtime` extern library) and the shim `RuntimeShim.c` (`libglean_runtime_shim`); `lake build mnist` builds the MNIST example binary (`mnist [steps]`: every step on one batch of 8192); `lake build splat` builds the Gaussian splatting example (`examples/Splat.lean` and the `Splat` library under `examples/Splat/`, which the tests import too), and `.lake/build/bin/splat [steps] [directory]` trains it (3000 steps by default) on the capture in `data/tandt/truck`, and writes its pictures as PNGs and the Gaussians of every 1000th step as a PLY file (to the gitignored `out/` by default). There are no barrel modules: import the modules you use (`Glean.Grad`, `Glean.Lower.Compile`, ...).
- **Run tests:** `lake test` builds and runs `tests/Main.lean`, which holds what the device gives to what a program says by definition, worked out on the host, and holds slopes to small steps. `tests/Programs.lean` does so for the programs of `examples/Five.lean` and for 100 random ones, in which whatever makes a value of a type may be picked where one is needed; `lake test -- 5000` runs that many. `tests/Examples.lean` has the tests of `Glean.Std` and of the splat example. A new operation or lowering needs a case there, or a place in the random programs, since nothing else computes what a program should give. `cargo test --release` in `runtime/` runs the runtime's own tests.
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
- **Express high-level operations through the core IR, not special-case fast paths.** Build composite operations (such as a matrix product or a sort) on top of the core IR and ordinary typeclass instances rather than special-casing them in evaluators or compiler passes. Optimizations and proofs over the core IR then benefit every operation equally.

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
def Seq.map {α β : Type} (xs : Seq α) (f : α → β) : Seq β :=
  { count := xs.count, item := f ∘ xs.item }

private def checkOnDevice {α β : Type} [Value α] [Value β] (device : Runtime.Device)
    (name : String) (f : α → β) (x : (Value.ty α).Host) (tolerance : Float := 1e-5)
  : IO Unit := do
  ...

inductive Unary : DType → DType → Type where
  | exp : Unary .f32 .f32
  | convert {source : DType} (how : Conversion) (d : DType) : Unary source d
```

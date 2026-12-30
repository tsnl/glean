# Reading list

## What one element is

[`src/Glean/Core.lean`](../src/Glean/Core.lean) works out what a Glean program is: it says what one element of an array is, and for which places. These have come closest to it.

- [Getting to the Point](https://arxiv.org/abs/2104.05372) (Paszke and others, ICFP 2021) — Dex. `for i. e` makes a table, `x.i` is an element, and a matmul is `for i j. sum (for k. x.i.k * y.k.j)`. What has an order is an effect, and so is what many turns add up, which keeps the gradient of a parallel loop parallel. Glean has no effects. What Dex accumulates is, for us, a sum of arrays that are zero but for one element (`oneHot`), and the compiler finds out that nobody has to make those.
- [Differentiating a Tensor Language](https://arxiv.org/abs/2008.11256) (Bernstein and others) — ATL has tabulation, sums, indexing, names, and an indicator, which is 1 where a condition holds and 0 elsewhere. In the gradient a read becomes a sum over an indicator, and rewriting solves that for the place where it is 1. The first law in [`Program.lean`](../src/Glean/Lower/Program.lean) is the same step.
- [Futhark](https://futhark-lang.org/publications/sc22-ad.pdf) (Schenck and others, SC 2022) — The most complete functional array language for GPUs, and how its compiler takes gradients: a rule for each construct, with accumulators for what a gradient adds up. A loop that ends when the data says so needs a bound there, as it does here.
- [Nested data-parallelism on the GPU](https://people.cs.uchicago.edu/~jhr/papers/2012/icfp-gpu.pdf) (Bergstrom and Reppy, ICFP 2012) — NESL, whose programs say what is done to each element of lists of any length, by flattening them to operations on whole vectors. Look at what that costs next to CUDA written by hand. Glean gives the list to one thread, which goes over it, and flattens nothing.

## Maps and remaps

Glean's first core, on the branch [`archive/tensor-core`](https://github.com/tsnl/glean/blob/archive/tensor-core/src/Glean/Core.lean), worked out from what a tensor is that a program needs three rules: `param`, `map` and `remap`. It gave way to the one above, which can also say what is computed on the way: a list as long as the data says, or a loop. Much of it had been found before. Each entry says what is there, and how Glean differs.

- *The Paralation Model* (Gary Sabot, MIT Press, 1988; here is [an introduction](http://preserve.mactech.com/articles/mactech/Vol.08/08.07/Paralation/index.html)) — The closest. Its one data structure is the field. Fields that belong together have the same sites, and one of them is always an index field. It has three operators. *Elementwise evaluation* computes at every site, as a map does. *Match* takes two fields of keys, and makes a mapping between the sites with equal ones. *Move* sends values along a mapping, as a remap does, with a function to combine those that meet and a default where none arrive. To sum a field is to move all of it to one site. There, a mapping is an object of its own kind, which match makes. Here, it is two tensors of places, so a program can compute them, a type can say that they fit, and exchanging them is the gradient.
- [Formal Loop Merging for Signal Transforms](https://www.spiral.net/doc/papers/Formal_Loop_Merging_pldi05.pdf) (Franchetti, Voronenko and Püschel, PLDI 2005) — Σ-SPL writes signal transforms with gather and scatter matrices, each given by an index mapping function. Merging two loops is composing their functions. The gather and the scatter matrix of one function are transposes, which is our gradient of a remap.
- "Simplifying Reductions" (Gautam and Rajopadhye, POPL 2006) and [Simplification of Polyhedral Reductions in Practice](https://arxiv.org/abs/2411.17498) (Job and Rajopadhye) — A reduction has a dependence function, which says what each point reads, and a projection function, which says where it accumulates. The directions that they ignore are the *reuse space* and the *accumulation space*. Our strides of 0 are those that lie along an axis.
- [Tile](https://github.com/plaidml/plaidml/blob/master/docs/docs/edsl.md), the language of PlaidML — A program is made of elementwise operations and *contractions*, which aggregate all that lands on one output, by a sum, a product, a maximum or a minimum. A contraction may multiply too, so a matmul is one contraction. For us it is a map and a remap.
- [`linalg.generic`](https://mlir.llvm.org/docs/Dialects/Linalg/), of MLIR — One operation for any perfect nest of loops: a space, an affine map from it to each operand, and a body that computes at each point. A compiler does want what computes and what moves together, so Glean's lowering is modelled on it (`Kernel`, in [`src/Glean/Lower/IR.lean`](https://github.com/tsnl/glean/blob/archive/tensor-core/src/Glean/Lower/IR.lean)).
- [Compiling Generalized Histograms for GPU](https://www.futhark-lang.org/publications/sc20.pdf) (Henriksen, Hellfritzsch, Sadayappan and Oancea, SC 2020) — How Futhark scatters with any associative and commutative operator, and how a GPU can trade conflicts between threads for copies of the result. A remap whose targets are data is that operation. In Futhark it is one construct among several, next to `map`, `reduce` and `scan`, and it takes any function. Our folds are few, but a sum along an axis and a histogram are one rule.
- [Expressive Array Constructs in an Embedded GPU Kernel Programming Language](https://research.chalmers.se/publication/156270) (Claessen, Sheeran and Svensson, DAMP 2012) — A pull array says where to read each element, as `source` does, and a push array says where each one goes, as `target` does.
- [SCRIP](https://github.com/SCRIP-Project/SCRIP) (Jones, 1999) — Where the name is from. Climate models have a grid for the atmosphere and another for the ocean, and *remap* fields from one to the other. The inner loop, over the links `n` between two grids, is `dst_array(dst_add(n)) = dst_array(dst_add(n)) + src_array(src_add(n))*map_wts(1,n)`. A weight on each link is, for us, a map between two remaps.
- [You Only Linearize Once](https://arxiv.org/abs/2204.10923) (Radul and others, POPL 2023) and [Getting to the Point](https://arxiv.org/abs/2104.05372) (Paszke and others, ICFP 2021) — That a gradient runs the reads of a program backwards, as sums. JAX transposes a linear program. Dex makes accumulation an effect, so that the gradient of a parallel loop is parallel. With `source` and `target` both in one `remap`, all that is left to do is to exchange them.
- [Spans](https://ncatlab.org/nlab/show/span) — The mathematics of it: two maps out of one set. A span can be turned around, which is the gradient. Two spans compose, so two remaps in a row with one fold are one remap, whose moves are the pairs of theirs that meet. Glean composes views that way, and no other remaps so far.

Two things set Glean apart:

- **Places are tensors.** Σ-SPL, polyhedral compilers, Tile and MLIR describe places by formulas, which the compiler reads. Glean has formulas for the regular case alone, as views, and a tensor for any other, so one rule covers both, and so does its gradient. MLIR's own documentation notes that its maps could even be evaluated dynamically. A tensor of places is just that.
- **A rule computes or moves, and never does both.** That keeps each of them short, and its gradient too.

They have a price:

- **Glean has to recognise what is regular.** A view of `index` is known to be a view. Places that a program works out by arithmetic are data to the compiler, even if they follow a pattern. The result is right, but takes a slower kernel.
- **Functions and folds are fixed lists.** There is no `ScalarFn` for a function of one's own, only maps of maps.
- **Every shape is known when the program is built.** Whatever has a result as large as the data says, such as the places of all the nonzero elements, needs a bound on it.

## GPU staging and verification

- [Obsidian](https://svenssonjoel.github.io/thesis/thesis.pdf#page=28) — Start with pull and push arrays. One describes how to read an element at an index, the other how to distribute results to destinations.
- [Kuiper](https://github.com/FStarLang/kuiper) — How dependent types and separation logic in F* and Pulse can help programmers reason about shared memory, barriers and race freedom.
- [Hesper](https://github.com/Verilean/hesper) — A typed shader language embedded in Lean 4. Look at how it represents expressions and generates WGSL and PTX.
- [TensorLean](https://arxiv.org/abs/2612.05654) — How to check compiled PTX against a tensor specification, including how floating-point rounding affects the result.
- [KCert](https://arxiv.org/abs/2612.18795) — How to compose GPU compiler optimizations whose correctness has been proved in Rocq.
- [Lean Kernel Verify](https://github.com/facebookresearch/lean_kernel_verify) — How to check concrete kernel configurations in Lean for problems such as out-of-bounds accesses and missing writes.

## Lower Optimizations

- [Typed Fusion](https://www.cs.utexas.edu/~mckinley/papers/tfusion-1993.pdf) ([explainer](typed-fusion.html)) — Loop fusion where each loop has a type, and loops of different types never merge. Finding the fewest loops is NP-hard once there are many types, so the paper ranks the types and runs one greedy pass per type. Glean's first core did this to the kernels of a program (`Glean.Lower.Fuse`). The one that is there now computes a table where it is called, or keeps it, and so has no kernels to fuse.

## Program and proof synthesis

Background for letting a learner write or optimize staged programs and their proofs. Each group is in reading order.

### Search over programs

- [AlphaTensor](https://www.nature.com/articles/s41586-022-05172-4) — Finding matrix multiplication algorithms as a single-player game. A game that reaches the zero tensor is a correct algorithm by construction, so the search is about the number of moves.
- [AlphaDev](https://www.nature.com/articles/s41586-023-06004-9) — Assembly instructions as the actions, with correctness on test inputs and latency as the reward. Look at how much of the search goes to getting a correct program at all.
- [Stochastic Superoptimization](https://arxiv.org/abs/1211.0557) — STOKE, the baseline with no learning: random search over x86 programs, scored by tests and speed, with a prover for the final equivalence. Any slow program is a task.
- [egg](https://arxiv.org/abs/2004.03082) — Equality saturation. Rewrites that preserve meaning give a search space in which every program is correct, and extraction picks the cheapest one.
- [CompilerGym](https://arxiv.org/abs/2109.08267) — Compiler optimization as a reinforcement learning environment. Look at what the observations, actions and rewards are when the set of passes is fixed in advance.
- [FunSearch](https://www.nature.com/articles/s41586-023-06924-6) and [AlphaEvolve](https://arxiv.org/abs/2506.13131) — Search with no reinforcement learning: a language model proposes programs and an evaluator scores them. Ask what training would add.
- [DreamCoder](https://arxiv.org/abs/2006.08381) — Library learning. The system grows its own language as it solves tasks, so later tasks need shorter programs.

### Learning to prove

- [GPT-f](https://arxiv.org/abs/2009.03393) and [Formal Mathematics Statement Curriculum Learning](https://arxiv.org/abs/2202.01344) — The basic loop: search for proofs with a language model, keep the ones the checker accepts, and train on them.
- [HyperTree Proof Search](https://arxiv.org/abs/2205.11491) — Search over tactics in the style of AlphaZero, with a policy that proposes tactics and a critic that estimates whether a goal can be proved.
- [LeanDojo](https://arxiv.org/abs/2306.15626) — How to turn Lean into an environment a program can act in: proof states, tactics and the retrieval of premises.
- [AlphaProof](https://www.nature.com/articles/s41586-025-09833-y) — Reinforcement learning against Lean's kernel at scale, on a curriculum of problems formalized by a model, with more learning at test time.
- [Seed-Prover 1.5](https://arxiv.org/abs/2512.17260) — Agentic reinforcement learning with Lean in the loop, and how compute is spent at test time.
- [Process-Verified Reinforcement Learning for Theorem Proving via Lean](https://arxiv.org/abs/2606.20068) — Lean as a source of feedback on each tactic during training, not only a verdict on the whole proof.

### Training against a program verifier

- [Propose, Solve, Verify](https://arxiv.org/abs/2512.18160) — Self-play for verified code: a proposer writes problems, a solver is trained by expert iteration, and the verifier judges both.
- [VeruSyn](https://arxiv.org/abs/2602.04910) — How to synthesize verified Rust programs as training data when almost none exist.
- [Automating Formal Verification with Reinforcement Learning and Recursive Inference](https://arxiv.org/abs/2605.30914) — Training on Dafny with the verifier's verdict as the reward, and search guided by the verifier at inference time.
- [Verifier-Grounded Agentic RL for Provably Correct Code](https://arxiv.org/abs/2610.19298) — The two problems of a verifier as a reward: it only says yes or no, and a policy can cheat it by assuming what it should prove.
- [A benchmark for vericoding](https://arxiv.org/abs/2509.22908) and [AlgoVeri](https://arxiv.org/abs/2602.09464) — The same kind of task in Dafny, Verus and Lean. Look at how much the language changes the success rate.
- [No Resource, No Benchmarks, No Problem?](https://arxiv.org/abs/2606.16827) — How models do in languages they have seen almost no code for, which is where any new language starts.

# Reading list

## GPU staging and verification

- [Obsidian](https://svenssonjoel.github.io/thesis/thesis.pdf#page=28) — Start with pull and push arrays. One describes how to read an element at an index, the other how to distribute results to destinations.
- [Kuiper](https://github.com/FStarLang/kuiper) — How dependent types and separation logic in F* and Pulse can help programmers reason about shared memory, barriers and race freedom.
- [Hesper](https://github.com/Verilean/hesper) — A typed shader language embedded in Lean 4. Look at how it represents expressions and generates WGSL and PTX.
- [TensorLean](https://arxiv.org/abs/2612.05654) — How to check compiled PTX against a tensor specification, including how floating-point rounding affects the result.
- [KCert](https://arxiv.org/abs/2612.18795) — How to compose GPU compiler optimizations whose correctness has been proved in Rocq.
- [Lean Kernel Verify](https://github.com/facebookresearch/lean_kernel_verify) — How to check concrete kernel configurations in Lean for problems such as out-of-bounds accesses and missing writes.

## Lower Optimizations

- [Typed Fusion](https://www.cs.utexas.edu/~mckinley/papers/tfusion-1993.pdf) ([explainer](typed-fusion.html)) — Loop fusion where each loop has a type, and loops of different types never merge. Fusing without creating a cycle is NP-hard once there are many types, so the paper ranks the types and runs one greedy pass per type. `Glean.Lower.Program` partitions steps into kernels and then sequences them in the same way.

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

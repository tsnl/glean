# Grokking indexed type families

In Lean, an `inductive` type can take two kinds of arguments: **parameters** (to the left of `:`), which stay fixed across every constructor and recursive child, and **indices** (to the right of `:`), which are allowed to vary from constructor to constructor and from parent to child. Moving an argument to the right of `:` turns a single type into an **indexed family of types** (similar to Haskell GADTs, but able to depend on ordinary runtime values), letting pattern matching refine types automatically.

The exercises below are meant to build hands-on intuition for when an argument should be a parameter vs. an index, how pattern matching refines indices, and when an indexed family starts creating cast friction.

## Rule of thumb

For every argument `x` to an `inductive`, ask:

> **Does every constructor return the exact same `x` as all of its recursive children?**

- **Yes** — put it to the **left of `:`** (parameter).
- **No** — put it to the **right of `:`** (index).

Whenever an `inductive` behaves unexpectedly, run `#check @MyType.rec` to see which arguments sit outside `motive` (parameters) vs. inside `motive` (indices).

## Three exercises

1. **`MyVec` (5 min):** Define `inductive MyVec (α : Type) : Nat → Type` with `nil : MyVec α 0` and `cons : α → MyVec α n → MyVec α (n + 1)`.
   - Write `def head : MyVec α (n + 1) → α` — notice Lean does not ask for a `nil` case.
   - Write `def append : MyVec α m → MyVec α n → MyVec α (m + n)` — feel how `n` (fixed) vs. `m` (varying) behave.
2. **Typed `Expr` (5 min):** Define `inductive Ty | int | bool` and `inductive Expr : Ty → Type` with `lit`, `add`, and `lt`, then write `eval : Expr t → t.toType`. Watch matching on the runtime constructor refine the return type in each branch.
3. **Compare both styles on `Node` (15 min):** Implement a tiny CPU `eval` on your indexed `Node DType : Shape → Type` (with `literal`, `elementwise`, and `reduce`), and pay attention to both:
   - what becomes free (e.g., `axis` is always in bounds), and
   - where casts (`h ▸ ...`) start showing up (e.g., `transpose` or `reshape`).
   That firsthand feel builds intuition for when to use an index vs. a plain field with a separate `WellFormed` predicate.

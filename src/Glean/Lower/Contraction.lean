import Glean.Lower.Program

namespace Glean.Lower

open Glean.Tensor

/-!
# Contraction recognition for tiled GEMM lowering

Glean intentionally keeps `Glean.Tensor.Prim` minimal (`literal`, `elementwise`, `reduce`) and
expresses `matmul` / `bmatmul` via `broadcast`, `permute`, `mul`, and `reduce .add`. This keeps
`Glean.Transforms.Grad`, `Glean.Lower.Interp`, `Glean.Lower.Fuse`, and proofs over the core IR
small and uniform without special-casing matrix multiplication or its transposed variants.

## Why contraction recognition works in `Glean.Lower`

After `Program.fuse`, every matrix multiplication — forward `matmul`, `bmatmul`, transposed
products (`Aᵀ @ B`, `A @ Bᵀ`), broadcasted batched matmuls (`[B, M, K] @ [K, N]`), AND both
backward matmuls produced by `Glean.Transforms.Grad` — arrives at the backend as a single fused
`LowerOp.reduce` with:

- `operator = .add`, reducing over some axis `kAxis` of `inputShape` (not necessarily the last),
- `body` computing `load(viewA) * load(viewB)`,
- `epilogue` holding any fused post-reduction elementwise ops (bias add, ReLU, scaling, etc.).

Crucially, `Program.fuse` composes `AxisMap`s algebraically (`View.compose`) instead of erasing
views into opaque index arithmetic. Every `View` therefore preserves an exact linear address:

  `addr(x) = offset + ∑ᵢ xᵢ · pitch[i]`

For any logical axis `i` of `inputShape`, inspect whether `i` appears in `viewA.axes` and
`viewB.axes`:

  | In `viewA.axes`? | In `viewB.axes`? | Role                                              |
  |------------------|------------------|---------------------------------------------------|
  | yes (`i = kAxis`) | yes (`i = kAxis`) | **K** — contracted reduction axis                 |
  | yes              | no (`pitchB = 0`) | **M** — `B` is constant along M (reuse `B`)       |
  | no (`pitchA = 0`) | yes              | **N** — `A` is constant along N (reuse `A`)       |
  | leading axes     | leading axes     | **Batch** — independent outer slices (or broadcast) |

Those broadcast zeros (`pitchA[N] = 0`, `pitchB[M] = 0`) *are* the mathematical definition of a
matrix multiplication and the exact source of data reuse that makes workgroup shared-memory tiling,
register blocking, and hardware cooperative-matrix instructions profitable: loading an `(BM, BK)`
tile of `A` and a `(BK, BN)` tile of `B` computes `BM · BN · BK` multiply-adds from only
`BM · BK + BK · BN` global loads.

## Concrete trace: forward and backward matmul

For `C = A @ B` with `A : [m, k]` and `B : [k, n]`, all three contractions share `inputShape =
#[m, n, k]` and `body = load(X) * load(Y)`:

1. **Forward `A @ B`**: `kAxis = 2 (k)`.
   - `A` has pitches `[k, 0, 1]` → `M = axis 0 (m)`, `K = axis 2 (k)`, row-major `(k, 1)`.
   - `B` has pitches `[0, 1, n]` → `N = axis 1 (n)`, `K = axis 2 (k)`, row-major `(n, 1)`.
   - Output `outShape = #[m, n]`.
2. **Backward `dA = dC @ Bᵀ`** (from `Grad.lean`): `kAxis = 1 (n)`.
   - `dC` has pitches `[n, 1, 0]` → `M = axis 0 (m)`, `K = axis 1 (n)`, row-major `(n, 1)`.
   - `B` has pitches `[0, 1, n]` → `N = axis 2 (k)`, `K = axis 1 (n)`, col-major `(1, n)` (`Bᵀ`).
   - Output `outShape = #[m, k]`.
3. **Backward `dB = Aᵀ @ dC`** (from `Grad.lean`): `kAxis = 0 (m)`.
   - `dC` has pitches `[n, 1, 0]` → `M = axis 1 (n)`, `K = axis 0 (m)`, col-major `(1, n)` (`dCᵀ`).
   - `A` has pitches `[k, 0, 1]` → `N = axis 2 (k)`, `K = axis 0 (m)`, row-major `(k, 1)` (`A`).
   - Output `outShape = #[n, k]` (`dBᵀ`, wrapped as a transpose view by `accessorAdjoint`).

## Soundness conditions checked by `matchContraction`

1. `operator == .add` and `K = inputShape[kAxis] > 0` (size-0 reductions stay on the general path).
2. `body`'s result instruction is `.op .mul args` whose two operands are `.load v0` and `.load v1`.
3. `outShape = inputShape.eraseAxis kAxis` has rank `≥ 2`, with its last two axes `(mOut, nOut)`
   mapping to `(mIn, nIn)` in `inputShape`.
4. Both `v0` and `v1` use `kAxis`, and one uses `mIn` (not `nIn`) while the other uses `nIn` (not
   `mIn`). If `v0` owns `nIn` and `v1` owns `mIn`, we swap `(v0, v1)` by commutativity of `*` so
   the output tile is always contiguous row-major `[batch..., M, N]`.
5. Every leading axis `b < outShape.size - 2` carries its exact pitches `(strideOut, strideA,
   strideB)` — supporting arbitrary leading batch dimensions including broadcasted batches where
   `strideA = 0` or `strideB = 0`.
6. Because `pitchA[nIn] = 0` and `pitchB[mIn] = 0`, for every coordinate `(batch, m, n, k)`:
   - `viewA.accessor.linearIndex = offsetA + ∑ batch_b · strideA_b + m · strideAM + k · strideAK`
   - `viewB.accessor.linearIndex = offsetB + ∑ batch_b · strideB_b + k · strideBK + n · strideBN`
   - `outFlat = batchIdx · (M · N) + m · N + n`
   And `epilogue : Expr DType outShape` is already typed on `outShape`, so evaluating it at
   `outFlat` with `reduced := acc` is exact.
7. Any `.reduce` not matching these conditions returns `none` and falls back to the general
   reduction kernel. Note that for floating-point types, tiled GEMM may fuse `acc += a * b` into
   hardware FMA (matching BLAS/cuBLAS semantics); for integer types it is bit-identical.
-/

--
-- Contraction descriptor
--

/-- One leading batch dimension of a strided batched GEMM. -/
structure BatchAxis where
  dim : Nat
  strideOut : Nat
  strideA : Nat
  strideB : Nat

/--
A recognized strided batched matrix multiplication:
`C[batch, m, n] = epilogue(∑_{k < K} A[batch, m, k] * B[batch, k, n])`.
-/
structure Contraction where
  m : Nat
  n : Nat
  k : Nat
  batch : Array BatchAxis
  batchNumel : Nat
  bufA : BufferId
  bufB : BufferId
  offsetA : Nat
  offsetB : Nat
  strideAM : Nat
  strideAK : Nat
  strideBK : Nat
  strideBN : Nat

--
-- Recognition helpers
--

private def usesAxis
    {raw shape : Shape}
    (axes : AxisMap raw shape)
    (axis : Fin shape.size)
  : Bool :=
  (List.finRange raw.size).any fun j => axes.axes[j] == axis

private def matchMulLoads
    {DType : Type}
    {shape : Shape}
    (body : Expr DType shape)
  : Option (View shape × View shape) :=
  if h : 0 < body.size then
    match body[body.size - 1]'(by omega) with
    | .op .mul args =>
      match body[args 0]?, body[args 1]? with
      | some (.load v0), some (.load v1) => some (v0, v1)
      | _, _ => none
    | _ => none
  else
    none

private def outAxisToIn
    {inputShape : Shape}
    (kAxis : Fin inputShape.size)
    (outIdx : Fin (inputShape.eraseAxis kAxis).size)
  : Fin inputShape.size :=
  have hOut : (inputShape.eraseAxis kAxis).size = inputShape.size - 1 := by
    simp [Shape.eraseAxis]
  if h : outIdx.val < kAxis.val then
    ⟨outIdx.val, by omega⟩
  else
    ⟨outIdx.val + 1, by omega⟩

--
-- Entry point
--

/-- Match a fused `LowerOp.reduce` as a strided batched GEMM contraction, or `none` to fall back. -/
def matchContraction
    {DType : Type}
    {inputShape : Shape}
    (body : Expr DType inputShape)
    (operator : ReduceOp)
    (kAxis : Fin inputShape.size)
  : Option Contraction := do
  match operator with
  | .add => pure ()
  | _ => none
  let k := inputShape[kAxis]
  guard (k > 0)
  let (v0, v1) ← matchMulLoads body
  guard (usesAxis v0.axes kAxis && usesAxis v1.axes kAxis)
  let outShape := inputShape.eraseAxis kAxis
  if hRank : outShape.size < 2 then
    none
  else
    let mOut : Fin outShape.size := ⟨outShape.size - 2, by omega⟩
    let nOut : Fin outShape.size := ⟨outShape.size - 1, by omega⟩
    let m := outShape[mOut]
    let n := outShape[nOut]
    guard (m > 0 && n > 0)
    let mIn := outAxisToIn kAxis mOut
    let nIn := outAxisToIn kAxis nOut
    let (viewA, viewB) ←
      if usesAxis v0.axes mIn && !usesAxis v0.axes nIn &&
         !usesAxis v1.axes mIn && usesAxis v1.axes nIn then
        some (v0, v1)
      else if !usesAxis v0.axes mIn && usesAxis v0.axes nIn &&
              usesAxis v1.axes mIn && !usesAxis v1.axes nIn then
        some (v1, v0)
      else
        none
    let batchCount := outShape.size - 2
    let batchDims : Shape := outShape.extract 0 batchCount
    let batchNumel := batchDims.numel
    guard (batchNumel > 0)
    let batchOutStrides := (Accessor.contiguous batchDims).pitch
    let batch := Array.ofFn fun i : Fin batchCount =>
      let outIdx : Fin outShape.size := ⟨i.val, by omega⟩
      let inIdx := outAxisToIn kAxis outIdx
      { dim := outShape[outIdx]
        strideOut := batchOutStrides[i.val]'(by simp [batchDims]; omega)
        strideA := viewA.accessor.pitch[inIdx]
        strideB := viewB.accessor.pitch[inIdx] }
    some
      { m
        n
        k
        batch
        batchNumel
        bufA := viewA.buffer
        bufB := viewB.buffer
        offsetA := viewA.accessor.offset
        offsetB := viewB.accessor.offset
        strideAM := viewA.accessor.pitch[mIn]
        strideAK := viewA.accessor.pitch[kAxis]
        strideBK := viewB.accessor.pitch[kAxis]
        strideBN := viewB.accessor.pitch[nIn] }

end Glean.Lower

import Glean.Lower.Fuse
import Glean.Lower.Interp

namespace Glean.Lower.FuseProof

open Glean.Tensor Glean.Lower Glean.Lower.Interp

--
-- Layer 1: Mixed-radix Shape / Accessor / AxisMap geometry
--

private theorem foldl_mul_init (l : List Nat) (a : Nat) :
    l.foldl (· * ·) a = a * l.foldl (· * ·) 1 := by
  induction l generalizing a with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, Nat.one_mul]
    rw [ih (a * x), ih x, Nat.mul_assoc]

private theorem tailNumel_eq_drop (shape : Shape) (k : Nat) :
    shape.tailNumel k = (shape.toList.drop k).foldl (· * ·) 1 := by
  unfold Shape.tailNumel
  rw [Array.foldl_eq_foldl_extract, ← Array.foldl_toList, Array.toList_extract,
      List.extract_eq_take_drop]
  have h : (shape.toList.drop k).take (shape.size - k) = shape.toList.drop k := by
    apply List.take_of_length_le; simp
  rw [h]

private theorem tailNumel_zero (shape : Shape) :
    shape.tailNumel 0 = shape.numel := by
  rw [tailNumel_eq_drop, Shape.numel, ← Array.foldl_toList]
  simp

private theorem tailNumel_of_ge (shape : Shape) {k : Nat} (h : shape.size ≤ k) :
    shape.tailNumel k = 1 := by
  rw [tailNumel_eq_drop, List.drop_eq_nil_of_le (by simpa using h)]
  rfl

private theorem tailNumel_eq_mul (shape : Shape) (j : Fin shape.size) :
    shape.tailNumel j.val = shape[j] * shape.tailNumel (j.val + 1) := by
  rw [tailNumel_eq_drop, tailNumel_eq_drop]
  have hlt : j.val < shape.toList.length := by simp
  rw [List.drop_eq_getElem_cons hlt, List.foldl_cons, Nat.one_mul, foldl_mul_init]
  rfl

private theorem tailNumel_pos (shape : Shape) (h : 0 < shape.numel) (k : Nat) :
    0 < shape.tailNumel k := by
  by_cases hk : shape.size ≤ k
  · rw [tailNumel_of_ge shape hk]; omega
  · have hstep : ∀ n k, k + n = shape.size → 0 < shape.tailNumel k := by
      intro n
      induction n with
      | zero => intro k heq; rw [tailNumel_of_ge shape (by omega)]; omega
      | succ m ih =>
        intro k heq
        let j : Fin shape.size := ⟨k, by omega⟩
        rw [tailNumel_eq_mul shape j]
        have hd : 0 < shape[j] := dim_pos_of_numel_pos shape h j
        have ht : 0 < shape.tailNumel (k + 1) := ih (k + 1) (by omega)
        exact Nat.mul_pos hd ht
    exact hstep (shape.size - k) k (by omega)

private theorem tailNumel_dvd (shape : Shape) {i j : Nat} (hij : i ≤ j) :
    shape.tailNumel j ∣ shape.tailNumel i := by
  induction j with
  | zero =>
    have : i = 0 := by omega
    subst this
    exact Nat.dvd_refl _
  | succ j' ih =>
    by_cases heq : i = j' + 1
    · subst heq; exact Nat.dvd_refl _
    · have hle : i ≤ j' := by omega
      have h1 : shape.tailNumel j' ∣ shape.tailNumel i := ih hle
      by_cases hlt : j' < shape.size
      · have hmul := tailNumel_eq_mul shape ⟨j', hlt⟩
        have h2 : shape.tailNumel (j' + 1) ∣ shape.tailNumel j' := ⟨shape[j'], by
          rw [Nat.mul_comm]; exact hmul⟩
        exact Nat.dvd_trans h2 h1
      · rw [tailNumel_of_ge shape (by omega)]
        exact Nat.one_dvd _

--
-- `Fin.foldl` sum utilities
--

private theorem fin_foldl_zero_sum (n : Nat) :
    Fin.foldl n (fun s _ => s + 0) 0 = 0 := by
  induction n with
  | zero => simp [Fin.foldl_zero]
  | succ m ih => rw [Fin.foldl_succ_last, Nat.add_zero]; exact ih

private theorem fin_foldl_congr {n : Nat} {f g : Fin n → Nat} (h : ∀ i, f i = g i) :
    Fin.foldl n (fun s i => s + f i) 0 = Fin.foldl n (fun s i => s + g i) 0 := by
  induction n with
  | zero => simp [Fin.foldl_zero]
  | succ m ih =>
    rw [Fin.foldl_succ_last, Fin.foldl_succ_last, h (Fin.last m), ih (fun i => h i.castSucc)]

private theorem fin_foldl_mul_left {n : Nat} (c : Nat) (f : Fin n → Nat) :
    c * Fin.foldl n (fun s i => s + f i) 0 = Fin.foldl n (fun s i => s + c * f i) 0 := by
  induction n with
  | zero => simp [Fin.foldl_zero]
  | succ m ih =>
    rw [Fin.foldl_succ_last, Fin.foldl_succ_last, Nat.mul_add, ih (fun i => f i.castSucc)]

private theorem fin_foldl_add {n : Nat} (f g : Fin n → Nat) :
    Fin.foldl n (fun s i => s + (f i + g i)) 0 =
      Fin.foldl n (fun s i => s + f i) 0 + Fin.foldl n (fun s i => s + g i) 0 := by
  induction n with
  | zero => simp [Fin.foldl_zero]
  | succ m ih =>
    rw [Fin.foldl_succ_last, Fin.foldl_succ_last, Fin.foldl_succ_last,
      ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

private theorem fin_foldl_swap {m n : Nat} (f : Fin m → Fin n → Nat) :
    Fin.foldl m (fun s i => s + Fin.foldl n (fun t j => t + f i j) 0) 0 =
      Fin.foldl n (fun t j => t + Fin.foldl m (fun s i => s + f i j) 0) 0 := by
  induction m with
  | zero =>
    simp only [Fin.foldl_zero]
    rw [fin_foldl_zero_sum]
  | succ m' ih =>
    rw [Fin.foldl_succ_last, ih (fun i j => f i.castSucc j)]
    rw [← fin_foldl_add]
    apply fin_foldl_congr
    intro j
    rw [Fin.foldl_succ_last]

private theorem fin_foldl_ite_eq {n : Nat} (target : Fin n) (f : Fin n → Nat) :
    Fin.foldl n (fun s i => s + if target == i then f i else 0) 0 = f target := by
  induction n with
  | zero => exact Fin.elim0 target
  | succ m ih =>
    rw [Fin.foldl_succ_last]
    refine Fin.lastCases ?_ ?_ target
    · have hzero : Fin.foldl m
          (fun s i => s + if Fin.last m == i.castSucc then f i.castSucc else 0) 0 = 0 := by
        have h : ∀ i : Fin m, (if Fin.last m == i.castSucc then f i.castSucc else 0) = 0 := by
          intro i
          have hi : i.val < m := i.isLt
          have hne : Fin.last m ≠ i.castSucc := by
            intro heq; have := congrArg Fin.val heq; simp [Fin.last] at this; omega
          have hbeq : (Fin.last m == i.castSucc) = false := by simp [BEq.beq, hne]
          simp [hbeq]
        rw [fin_foldl_congr h, fin_foldl_zero_sum]
      rw [hzero]
      simp [BEq.beq]
    · intro k
      have hk : k.val < m := k.isLt
      have hne : k.castSucc ≠ Fin.last m := by
        intro heq; have := congrArg Fin.val heq; simp [Fin.last] at this; omega
      have hbeq : (k.castSucc == Fin.last m) = false := by simp [BEq.beq, hne]
      rw [hbeq]
      simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
      have hcongr : ∀ i : Fin m,
          (if k.castSucc == i.castSucc then f i.castSucc else 0) =
            (if k == i then f i.castSucc else 0) := by
        intro i
        have : (k.castSucc == i.castSucc) = (k == i) := by simp [BEq.beq, Fin.ext_iff]
        rw [this]
      rw [fin_foldl_congr hcongr]
      exact ih k (fun i => f i.castSucc)

--
-- Mixed-radix encode/decode bijection
--

private def encodeIndex (shape : Shape) (c : Index shape) : Nat :=
  Fin.foldl shape.size (fun sum j => sum + (c j).val * shape.tailNumel (j.val + 1)) 0

private def encodeSuffix (shape : Shape) (c : Index shape) (k : Nat) : Nat :=
  Fin.foldl shape.size
    (fun sum j => sum + if k ≤ j.val then (c j).val * shape.tailNumel (j.val + 1) else 0) 0

private def encodePrefix (shape : Shape) (c : Index shape) (k : Nat) : Nat :=
  Fin.foldl shape.size
    (fun sum j => sum + if j.val < k then (c j).val * shape.tailNumel (j.val + 1) else 0) 0

private theorem encodeSuffix_zero (shape : Shape) (c : Index shape) :
    encodeSuffix shape c 0 = encodeIndex shape c := by
  unfold encodeSuffix encodeIndex
  apply fin_foldl_congr
  intro j; simp

private theorem encodeSuffix_of_ge (shape : Shape) (c : Index shape) {k : Nat}
    (hk : shape.size ≤ k) :
    encodeSuffix shape c k = 0 := by
  unfold encodeSuffix
  have h : ∀ j : Fin shape.size,
      (if k ≤ j.val then (c j).val * shape.tailNumel (j.val + 1) else 0) = 0 := by
    intro j
    have hj : j.val < shape.size := j.isLt
    have hnot : ¬(k ≤ j.val) := by omega
    simp [hnot]
  rw [fin_foldl_congr h, fin_foldl_zero_sum]

private theorem encodeSuffix_step (shape : Shape) (c : Index shape) (j : Fin shape.size) :
    encodeSuffix shape c j.val =
      (c j).val * shape.tailNumel (j.val + 1) + encodeSuffix shape c (j.val + 1) := by
  unfold encodeSuffix
  have h : ∀ i : Fin shape.size,
      (if j.val ≤ i.val then (c i).val * shape.tailNumel (i.val + 1) else 0) =
        (if j == i then (c i).val * shape.tailNumel (i.val + 1) else 0) +
          (if j.val + 1 ≤ i.val then (c i).val * shape.tailNumel (i.val + 1) else 0) := by
    intro i
    by_cases h1 : j = i
    · subst h1
      have hnot : ¬(j.val + 1 ≤ j.val) := by omega
      simp [BEq.beq, hnot]
    · have hbeq : (j == i) = false := by simp [BEq.beq, h1]
      have hne : j.val ≠ i.val := fun he => h1 (Fin.ext he)
      by_cases hle : j.val ≤ i.val
      · have hle2 : j.val + 1 ≤ i.val := by omega
        simp [hbeq, hle, hle2]
      · have hle2 : ¬(j.val + 1 ≤ i.val) := by omega
        simp [hbeq, hle, hle2]
  rw [fin_foldl_congr h, fin_foldl_add, fin_foldl_ite_eq]

private theorem encode_split (shape : Shape) (c : Index shape) (k : Nat) :
    encodeIndex shape c = encodePrefix shape c k + encodeSuffix shape c k := by
  unfold encodeIndex encodePrefix encodeSuffix
  rw [← fin_foldl_add]
  apply fin_foldl_congr
  intro j
  by_cases h : j.val < k
  · have h2 : ¬(k ≤ j.val) := by omega
    simp [h, h2]
  · have h2 : k ≤ j.val := by omega
    simp [h, h2]

private theorem encodeSuffix_lt (shape : Shape) (c : Index shape) (k : Nat) :
    encodeSuffix shape c k < shape.tailNumel k := by
  by_cases hk : shape.size ≤ k
  · rw [encodeSuffix_of_ge shape c hk, tailNumel_of_ge shape hk]; omega
  · have hstep : ∀ n k, k + n = shape.size → encodeSuffix shape c k < shape.tailNumel k := by
      intro n
      induction n with
      | zero =>
        intro k heq
        rw [encodeSuffix_of_ge shape c (by omega), tailNumel_of_ge shape (by omega)]; omega
      | succ m ih =>
        intro k heq
        let j : Fin shape.size := ⟨k, by omega⟩
        rw [encodeSuffix_step shape c j, tailNumel_eq_mul shape j]
        have hsuf : encodeSuffix shape c (k + 1) < shape.tailNumel (k + 1) := ih (k + 1) (by omega)
        have hcj : (c j).val + 1 ≤ shape[j] := (c j).isLt
        have hmul : ((c j).val + 1) * shape.tailNumel (k + 1) ≤
            shape[j] * shape.tailNumel (k + 1) := Nat.mul_le_mul_right _ hcj
        rw [Nat.add_mul, Nat.one_mul] at hmul
        change (c j).val * shape.tailNumel (k + 1) + encodeSuffix shape c (k + 1) <
          shape[j] * shape.tailNumel (k + 1)
        omega
    exact hstep (shape.size - k) k (by omega)

private theorem encodeIndex_lt_numel (shape : Shape) (c : Index shape) :
    encodeIndex shape c < shape.numel := by
  rw [← encodeSuffix_zero, ← tailNumel_zero]
  exact encodeSuffix_lt shape c 0

private theorem tailNumel_dvd_encodePrefix (shape : Shape) (c : Index shape) (k : Nat) :
    shape.tailNumel k ∣ encodePrefix shape c k := by
  unfold encodePrefix
  have h : ∀ (n : Nat) (f : Fin n → Nat),
      (∀ i, shape.tailNumel k ∣ f i) → shape.tailNumel k ∣ Fin.foldl n (fun s i => s + f i) 0 := by
    intro n f hf
    induction n with
    | zero => simp [Fin.foldl_zero]
    | succ m' ih =>
      rw [Fin.foldl_succ_last]
      exact Nat.dvd_add (ih (fun i => f i.castSucc) (fun i => hf i.castSucc)) (hf (Fin.last m'))
  apply h
  intro i
  by_cases hlt : i.val < k
  · simp only [hlt, ↓reduceIte]
    exact Nat.dvd_mul_left_of_dvd (tailNumel_dvd shape (by omega)) _
  · simp [hlt]

theorem decodeIndex_encodeIndex (shape : Shape) (hPos : 0 < shape.numel) (c : Index shape)
    (j : Fin shape.size) :
    decodeIndex shape hPos (Accessor.contiguous shape).pitch (encodeIndex shape c) j = c j := by
  apply Fin.ext
  have hstride : (Accessor.contiguous shape).pitch[j] = shape.tailNumel (j.val + 1) := by
    simp [Accessor.contiguous]
  simp only [decodeIndex, hstride]
  rw [encode_split shape c j.val, encodeSuffix_step shape c j]
  obtain ⟨q, hq⟩ := tailNumel_dvd_encodePrefix shape c j.val
  rw [hq, tailNumel_eq_mul shape j]
  have hTpos : 0 < shape.tailNumel (j.val + 1) := tailNumel_pos shape hPos (j.val + 1)
  have hsuf : encodeSuffix shape c (j.val + 1) < shape.tailNumel (j.val + 1) :=
    encodeSuffix_lt shape c (j.val + 1)
  have hrew : shape[j] * shape.tailNumel (j.val + 1) * q +
      ((c j).val * shape.tailNumel (j.val + 1) + encodeSuffix shape c (j.val + 1)) =
      encodeSuffix shape c (j.val + 1) +
        (shape[j] * q + (c j).val) * shape.tailNumel (j.val + 1) := by
    rw [Nat.add_mul, Nat.mul_right_comm]; omega
  rw [hrew, Nat.add_mul_div_right _ _ hTpos, Nat.div_eq_of_lt hsuf, Nat.zero_add]
  rw [Nat.mul_add_mod, Nat.mod_eq_of_lt (c j).isLt]

theorem encodeIndex_decodeIndex (shape : Shape) (hPos : 0 < shape.numel)
    (flat : Nat) (hflat : flat < shape.numel) :
    encodeIndex shape (decodeIndex shape hPos (Accessor.contiguous shape).pitch flat) = flat := by
  have hsuf : ∀ k, encodeSuffix shape
      (decodeIndex shape hPos (Accessor.contiguous shape).pitch flat) k =
      flat % shape.tailNumel k := by
    intro k
    by_cases hk : shape.size ≤ k
    · rw [encodeSuffix_of_ge _ _ hk, tailNumel_of_ge shape hk, Nat.mod_one]
    · have hstep : ∀ n k, k + n = shape.size →
          encodeSuffix shape (decodeIndex shape hPos (Accessor.contiguous shape).pitch flat) k =
            flat % shape.tailNumel k := by
        intro n
        induction n with
        | zero =>
          intro k heq
          rw [encodeSuffix_of_ge _ _ (by omega), tailNumel_of_ge shape (by omega), Nat.mod_one]
        | succ m ih =>
          intro k heq
          let j : Fin shape.size := ⟨k, by omega⟩
          rw [encodeSuffix_step _ _ j, ih (k + 1) (by omega), tailNumel_eq_mul shape j]
          have hstride : (Accessor.contiguous shape).pitch[j] = shape.tailNumel (k + 1) := by
            simp [Accessor.contiguous, j]
          simp only [decodeIndex, hstride]
          have hdiv := Nat.mod_mul_right_div_self flat (shape.tailNumel (k + 1)) shape[j]
          have hmod : flat % shape.tailNumel (k + 1) =
              (flat % (shape[j] * shape.tailNumel (k + 1))) % shape.tailNumel (k + 1) := by
            rw [Nat.mul_comm, Nat.mod_mul_right_mod]
          rw [Nat.mul_comm shape[j] (shape.tailNumel (k + 1))] at hmod ⊢
          rw [← hdiv, hmod, Nat.mul_comm _ (shape.tailNumel (k + 1)), Nat.div_add_mod]
      exact hstep (shape.size - k) k (by omega)
  rw [← encodeSuffix_zero, hsuf 0, tailNumel_zero, Nat.mod_eq_of_lt hflat]

--
-- `AxisMap` algebraic composition & identity lemmas
--

def dimMatch {raw shape : Shape} (m : AxisMap raw shape) : Prop :=
  ∀ j : Fin raw.size, shape[m.axes[j]] = raw[j]

def applyAxisMap
    {raw shape : Shape}
    (m : AxisMap raw shape)
    (hm : dimMatch m)
    (coord : Index shape)
  : Index raw :=
  fun j => ⟨(coord (m.axes[j])).val, by rw [← hm j]; exact (coord (m.axes[j])).isLt⟩

theorem dimMatch_compose
    {raw mid out : Shape}
    {outer : AxisMap mid out}
    {inner : AxisMap raw mid}
    (ho : dimMatch outer)
    (hi : dimMatch inner)
  : dimMatch (outer.compose inner) := by
  intro j
  have hget : (outer.compose inner).axes[j] = outer.axes[inner.axes[j]] := by
    simp [AxisMap.compose]
  simp only [hget]
  rw [ho (inner.axes[j]), hi j]

theorem axisMap_linearIndex_eq_encode
    {raw shape : Shape}
    (m : AxisMap raw shape)
    (hm : dimMatch m)
    (coord : Index shape)
  : m.toAccessor.linearIndex coord = encodeIndex raw (applyAxisMap m hm coord) := by
  unfold Accessor.linearIndex AxisMap.toAccessor encodeIndex applyAxisMap
  have h1 : Fin.foldl shape.size
      (fun sum i => sum + (coord i).val *
        (Vector.ofFn fun i => Fin.foldl raw.size
          (fun s j => if m.axes[j] == i then s + raw.tailNumel (j.val + 1) else s) 0)[i])
      0 =
      Fin.foldl shape.size
        (fun sum i => sum + Fin.foldl raw.size
          (fun s j =>
            s + if m.axes[j] == i then (coord i).val * raw.tailNumel (j.val + 1) else 0) 0)
        0 := by
    apply fin_foldl_congr
    intro i
    have hof : (Vector.ofFn fun i : Fin shape.size => Fin.foldl raw.size
        (fun s j => if m.axes[j] == i then s + raw.tailNumel (j.val + 1) else s) 0)[i] =
        Fin.foldl raw.size
          (fun s j => if m.axes[j] == i then s + raw.tailNumel (j.val + 1) else s) 0 := by
      simp
    rw [hof]
    have hite : Fin.foldl raw.size
        (fun s j => if m.axes[j] == i then s + raw.tailNumel (j.val + 1) else s) 0 =
        Fin.foldl raw.size
          (fun s j => s + if m.axes[j] == i then raw.tailNumel (j.val + 1) else 0) 0 := by
      have hgen : ∀ (n : Nat) (p : Fin n → Bool) (w : Fin n → Nat),
          Fin.foldl n (fun s j => if p j then s + w j else s) 0 =
            Fin.foldl n (fun s j => s + if p j then w j else 0) 0 := by
        intro n p w
        induction n with
        | zero => simp [Fin.foldl_zero]
        | succ k ih =>
          rw [Fin.foldl_succ_last, Fin.foldl_succ_last,
              ih (fun j => p j.castSucc) (fun j => w j.castSucc)]
          cases p (Fin.last k) <;> simp
      exact hgen _ _ _
    rw [hite, fin_foldl_mul_left]
    apply fin_foldl_congr
    intro j
    cases h : (m.axes[j] == i) <;> simp
  rw [h1, fin_foldl_swap]
  apply fin_foldl_congr
  intro j
  exact fin_foldl_ite_eq (m.axes[j]) (fun i => (coord i).val * raw.tailNumel (j.val + 1))

theorem axisMap_linearIndex_lt
    {raw shape : Shape}
    (m : AxisMap raw shape)
    (hm : dimMatch m)
    (coord : Index shape)
  : m.toAccessor.linearIndex coord < raw.numel := by
  rw [axisMap_linearIndex_eq_encode m hm coord]
  exact encodeIndex_lt_numel raw _

theorem axisMap_compose_linearIndex
    {raw mid out : Shape}
    (outer : AxisMap mid out)
    (inner : AxisMap raw mid)
    (ho : dimMatch outer)
    (hi : dimMatch inner)
    (hMidPos : 0 < mid.numel)
    (coord : Index out)
  : (outer.compose inner).toAccessor.linearIndex coord =
      inner.toAccessor.linearIndex
        (decodeIndex mid hMidPos (Accessor.contiguous mid).pitch
          (outer.toAccessor.linearIndex coord)) := by
  rw [axisMap_linearIndex_eq_encode (outer.compose inner) (dimMatch_compose ho hi) coord,
      axisMap_linearIndex_eq_encode outer ho coord,
      axisMap_linearIndex_eq_encode inner hi]
  congr 1
  funext j
  apply Fin.ext
  have hdec := decodeIndex_encodeIndex mid hMidPos (applyAxisMap outer ho coord) (inner.axes[j])
  have hget : (outer.compose inner).axes[j] = outer.axes[inner.axes[j]] := by
    simp [AxisMap.compose]
  change (coord (outer.compose inner).axes[j]).val =
    (decodeIndex mid hMidPos (Accessor.contiguous mid).pitch
      (encodeIndex mid (applyAxisMap outer ho coord)) (inner.axes[j])).val
  rw [hdec, hget]
  rfl

theorem axisMap_isIdentity_linearIndex
    {raw shape : Shape}
    (m : AxisMap raw shape)
    (hm : dimMatch m)
    (hid : m.isIdentity = true)
    (hPos : 0 < shape.numel)
    (flat : Nat)
    (hflat : flat < shape.numel)
  : m.toAccessor.linearIndex
      (decodeIndex shape hPos (Accessor.contiguous shape).pitch flat) = flat := by
  simp only [AxisMap.isIdentity, Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at hid
  obtain ⟨hraw, haxes⟩ := hid
  subst hraw
  rw [axisMap_linearIndex_eq_encode m hm]
  have hcoord : applyAxisMap m hm (decodeIndex raw hPos (Accessor.contiguous raw).pitch flat) =
      decodeIndex raw hPos (Accessor.contiguous raw).pitch flat := by
    funext j
    apply Fin.ext
    have hj : (m.axes[j]).val = j.val := by
      have := haxes j (List.mem_finRange j)
      simpa using this
    have hfin : m.axes[j] = j := Fin.ext hj
    change (decodeIndex raw hPos (Accessor.contiguous raw).pitch flat (m.axes[j])).val = _
    rw [hfin]
  rw [hcoord]
  exact encodeIndex_decodeIndex raw hPos flat hflat

--
-- Layer 2: Well-formedness invariants
--

structure ViewWF (shapes : Array Shape) {shape : Shape} (v : View shape) : Prop where
  buf_lt : v.buffer < shapes.size
  raw_eq : v.raw = shapes[v.buffer]
  dim_match : dimMatch v.axes
  acc_eq : v.accessor = v.axes.toAccessor
  contig_eq : v.contiguous = v.axes.isIdentity

structure ExprWF {DType : Type} (shapes : Array Shape) (allowReduced : Bool) {shape : Shape}
    (expr : Expr DType shape) : Prop where
  nonempty : 0 < expr.size
  inst_wf : ∀ (i : Nat) (hi : i < expr.size),
    match expr[i] with
    | .load v => ViewWF shapes v
    | .const _ => True
    | .reduced => allowReduced = true
    | .op _ args => ∀ j, args j < i

def LowerOpWF {In : Shape → Type} {DType : Type} (shapes : Array Shape)
    {shape : Shape} : LowerOp In DType shape → Prop
  | .input _ => True
  | .literal _ => True
  | .elementwise expr => ExprWF shapes false expr
  | .reduce (inputShape := inputShape) body _ axis inputStrides axisDim innerStride epilogue =>
      ExprWF shapes false body ∧
      ExprWF shapes true epilogue ∧
      inputStrides = (Accessor.contiguous inputShape).pitch ∧
      axisDim = inputShape[axis] ∧
      innerStride = inputShape.tailNumel (axis.val + 1)

structure StepWF {In : Shape → Type} {DType : Type} (shapes : Array Shape)
    (step : Step In DType) : Prop where
  strides_eq : step.strides = (Accessor.contiguous step.shape).pitch
  op_wf : LowerOpWF shapes step.op

structure ProgramWF {DType : Type} {I O : (Shape → Type) → Type} [PyTree I] [PyTree O]
    (p : Program DType I O) : Prop where
  steps_wf : ∀ (i : Nat) (hi : i < p.steps.size),
    StepWF ((p.steps.extract 0 i).map (·.shape)) p.steps[i]
  outputs_wf : ∀ (shape : Shape) (pos : PyTree.Pos O shape),
    ViewWF (p.steps.map (·.shape)) (PyTree.get p.outputs pos)

--
-- Layer 3: `evalExpr` and `inlineExpr` soundness
--

private theorem checkBuffers_ok
    {DType : Type}
    (buffers : Buffers DType)
    (ids : Array BufferId)
    (h : ∀ b ∈ ids.toList, b < buffers.size)
  : checkBuffers buffers ids = .ok () := by
  unfold checkBuffers
  rw [← Array.foldlM_toList]
  have hgen : ∀ (l : List BufferId), (∀ b ∈ l, b < buffers.size) →
      (l.foldlM (init := ()) fun () id =>
        if id ≥ buffers.size then throw s!"buffer {id} out of range"
        else pure () : Except String Unit) = .ok () := by
    intro l
    induction l with
    | nil => intro _; rfl
    | cons x xs ih =>
      intro hl
      have hx : x < buffers.size := hl x (by simp)
      have hge : ¬(x ≥ buffers.size) := Nat.not_le.mpr hx
      simp only [List.foldlM_cons, hge, ↓reduceIte, pure, Except.pure, bind, Except.bind]
      exact ih (fun b hb => hl b (by simp [hb]))
  exact hgen ids.toList h

private theorem loadBuffers_lt_of_exprWF
    {DType : Type}
    {shapes : Array Shape}
    {allowReduced : Bool}
    {shape : Shape}
    {expr : Expr DType shape}
    (hwf : ExprWF shapes allowReduced expr)
  : ∀ b ∈ expr.loadBuffers.toList, b < shapes.size := by
  unfold Expr.loadBuffers
  rw [← Array.foldl_toList]
  have hgen : ∀ (l : List (ScalarOp DType shape)) (acc : Array BufferId),
      (∀ b ∈ acc.toList, b < shapes.size) →
      (∀ inst ∈ l, match inst with | .load v => v.buffer < shapes.size | _ => True) →
      ∀ b ∈ (l.foldl (init := acc) fun acc inst =>
        match inst with
        | .load view => if acc.contains view.buffer then acc else acc.push view.buffer
        | _ => acc).toList, b < shapes.size := by
    intro l
    induction l with
    | nil => intro acc hacc _ b hb; exact hacc b hb
    | cons x xs ih =>
      intro acc hacc hx
      simp only [List.foldl_cons]
      apply ih
      · cases x with
        | load v =>
          have hv : v.buffer < shapes.size := hx (.load v) (by simp)
          dsimp only
          cases hc : acc.contains v.buffer with
          | true => simp only [↓reduceIte]; exact hacc
          | false =>
            simp only [Bool.false_eq_true, ↓reduceIte]
            intro b hb
            simp only [Array.toList_push, List.mem_append, List.mem_singleton] at hb
            rcases hb with h1 | h2
            · exact hacc b h1
            · subst h2; exact hv
        | const _ => exact hacc
        | reduced => exact hacc
        | op _ _ => exact hacc
      · intro inst hmem; exact hx inst (by simp [hmem])
  apply hgen expr.toList #[] (by simp)
  intro inst hmem
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hmem
  have hinst := hwf.inst_wf i (by simpa using hi)
  rw [Array.getElem_toList]
  cases hcase : expr[i]'(by simpa using hi) with
  | load v => simp only [hcase] at hinst; exact hinst.buf_lt
  | const _ => trivial
  | reduced => trivial
  | op _ _ => trivial

private theorem evalExprLocals_size
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (rawBufs : Array (Array DType))
    (expr : Expr DType shape)
    (flat : Nat)
    (coord? : Option (Index shape))
    (r : DType)
  : (evalExprLocals rawBufs expr flat coord? r).size = expr.size := by
  unfold evalExprLocals
  rw [← Array.foldl_toList]
  have hgen : ∀ (l : List (ScalarOp DType shape)) (acc : Array DType),
      (l.foldl (init := acc) fun locals inst =>
        locals.push (evalScalarOp rawBufs flat coord? r locals inst)).size =
      acc.size + l.length := by
    intro l
    induction l with
    | nil => intro acc; simp
    | cons x xs ih =>
      intro acc
      simp only [List.foldl_cons, List.length_cons]
      rw [ih, Array.size_push]
      omega
  simpa using hgen expr.toList #[]

private theorem evalExprLocals_foldl_append
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (rawBufs : Array (Array DType))
    (flat : Nat)
    (coord? : Option (Index shape))
    (r : DType)
    (l : List (ScalarOp DType shape))
    (acc : Array DType)
  : ∃ suf : Array DType,
      suf.size = l.length ∧
      l.foldl (init := acc) (fun locals inst =>
        locals.push (evalScalarOp rawBufs flat coord? r locals inst)) = acc ++ suf := by
  induction l generalizing acc with
  | nil => exact ⟨#[], by simp⟩
  | cons x xs ih =>
    simp only [List.foldl_cons, List.length_cons]
    let v := evalScalarOp rawBufs flat coord? r acc x
    obtain ⟨suf, hsuf, hEq⟩ := ih (acc.push v)
    refine ⟨#[v] ++ suf, by simp [hsuf]; omega, ?_⟩
    rw [hEq]
    apply Array.ext'
    simp

private theorem evalExprLocals_push_eq
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (rawBufs : Array (Array DType))
    (expr : Expr DType shape)
    (inst : ScalarOp DType shape)
    (flat : Nat)
    (coord? : Option (Index shape))
    (r : DType)
  : evalExprLocals rawBufs (expr.push inst) flat coord? r =
      let locals := evalExprLocals rawBufs expr flat coord? r
      locals.push (evalScalarOp rawBufs flat coord? r locals inst) := by
  unfold evalExprLocals
  rw [← Array.foldl_toList, ← Array.foldl_toList, Array.toList_push, List.foldl_append]
  rfl

private theorem evalExprLocals_prefix_eq
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (rawBufs1 rawBufs2 : Array (Array DType))
    (shapes : Array Shape)
    {allowReduced : Bool}
    (expr : Expr DType shape)
    (hwf : ExprWF shapes allowReduced expr)
    (hbufs : ∀ b, b < shapes.size → rawBufs1[b]! = rawBufs2[b]!)
    (flat : Nat)
    (coord? : Option (Index shape))
    (r : DType)
  : evalExprLocals rawBufs1 expr flat coord? r = evalExprLocals rawBufs2 expr flat coord? r := by
  unfold evalExprLocals
  rw [← Array.foldl_toList, ← Array.foldl_toList]
  have hgen : ∀ (l : List (ScalarOp DType shape)) (acc : Array DType),
      (∀ inst ∈ l, match inst with | .load v => v.buffer < shapes.size | _ => True) →
      l.foldl (init := acc) (fun locals inst =>
        locals.push (evalScalarOp rawBufs1 flat coord? r locals inst)) =
      l.foldl (init := acc) (fun locals inst =>
        locals.push (evalScalarOp rawBufs2 flat coord? r locals inst)) := by
    intro l
    induction l with
    | nil => intro acc _; rfl
    | cons x xs ih =>
      intro acc hx
      simp only [List.foldl_cons]
      have hstep : evalScalarOp rawBufs1 flat coord? r acc x =
          evalScalarOp rawBufs2 flat coord? r acc x := by
        cases x with
        | load v =>
          have hv : v.buffer < shapes.size := hx (.load v) (by simp)
          simp only [evalScalarOp, hbufs v.buffer hv]
        | const _ => rfl
        | reduced => rfl
        | op _ _ => rfl
      rw [hstep]
      exact ih _ (fun inst hm => hx inst (by simp [hm]))
  apply hgen expr.toList #[]
  intro inst hmem
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hmem
  have hinst := hwf.inst_wf i (by simpa using hi)
  rw [Array.getElem_toList]
  cases hcase : expr[i]'(by simpa using hi) with
  | load v => simp only [hcase] at hinst; exact hinst.buf_lt
  | const _ => trivial
  | reduced => trivial
  | op _ _ => trivial

private theorem evalExprLocals_none_eq_some
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (rawBufs : Array (Array DType))
    (expr : Expr DType shape)
    (hcontig : expr.allContiguous = true)
    (hPos : 0 < shape.numel)
    (flat : Nat)
    (r : DType)
  : evalExprLocals rawBufs expr flat none r =
      evalExprLocals rawBufs expr flat
        (some (decodeIndex shape hPos (Accessor.contiguous shape).pitch flat)) r := by
  unfold evalExprLocals
  rw [← Array.foldl_toList, ← Array.foldl_toList]
  have hall : ∀ (i : Nat) (hi : i < expr.size),
      match expr[i] with | .load v => v.contiguous = true | _ => True := by
    unfold Expr.allContiguous at hcontig
    rw [Array.all_eq_true] at hcontig
    intro i hi
    have := hcontig i hi
    cases h : expr[i] with
    | load v => simp only [h] at this; exact this
    | const _ => trivial
    | reduced => trivial
    | op _ _ => trivial
  have hgen : ∀ (l : List (ScalarOp DType shape)) (acc : Array DType),
      (∀ inst ∈ l, match inst with | .load v => v.contiguous = true | _ => True) →
      l.foldl (init := acc) (fun locals inst =>
        locals.push (evalScalarOp rawBufs flat none r locals inst)) =
      l.foldl (init := acc) (fun locals inst =>
        locals.push (evalScalarOp rawBufs flat
          (some (decodeIndex shape hPos (Accessor.contiguous shape).pitch flat))
            r locals inst)) := by
    intro l
    induction l with
    | nil => intro acc _; rfl
    | cons x xs ih =>
      intro acc hx
      simp only [List.foldl_cons]
      have hstep : evalScalarOp rawBufs flat none r acc x =
          evalScalarOp rawBufs flat
            (some (decodeIndex shape hPos (Accessor.contiguous shape).pitch flat)) r acc x := by
        cases x with
        | load v =>
          have hv : v.contiguous = true := hx (.load v) (by simp)
          simp [evalScalarOp, hv]
        | const _ => rfl
        | reduced => rfl
        | op _ _ => rfl
      rw [hstep]
      exact ih _ (fun inst hm => hx inst (by simp [hm]))
  apply hgen expr.toList #[]
  intro inst hmem
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hmem
  rw [Array.getElem_toList]
  exact hall i (by simpa using hi)

private theorem evalExpr_none_eq_some
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (rawBufs : Array (Array DType))
    (expr : Expr DType shape)
    (hcontig : expr.allContiguous = true)
    (hPos : 0 < shape.numel)
    (flat : Nat)
    (r : DType)
  : evalExpr rawBufs expr flat none r =
      evalExpr rawBufs expr flat
        (some (decodeIndex shape hPos (Accessor.contiguous shape).pitch flat)) r := by
  unfold evalExpr
  rw [evalExprLocals_none_eq_some rawBufs expr hcontig hPos flat r]

private theorem evalScalarOp_load_idx
    {DType : Type}
    [Datatype DType]
    {shapes : Array Shape}
    {shape : Shape}
    (rawBufs : Array (Array DType))
    (v : View shape)
    (hv : ViewWF shapes v)
    (hPos : 0 < shape.numel)
    (flat : Nat)
    (hflat : flat < shape.numel)
    (r : DType)
    (locals : Array DType)
  : evalScalarOp rawBufs flat
      (some (decodeIndex shape hPos (Accessor.contiguous shape).pitch flat)) r locals (.load v) =
    have : Inhabited DType := ⟨Datatype.zero⟩
    rawBufs[v.buffer]![v.axes.toAccessor.linearIndex
      (decodeIndex shape hPos (Accessor.contiguous shape).pitch flat)]! := by
  simp only [evalScalarOp, hv.acc_eq]
  by_cases hc : v.contiguous = true
  · simp only [hc, ↓reduceIte]
    have hid : v.axes.isIdentity = true := hv.contig_eq ▸ hc
    rw [axisMap_isIdentity_linearIndex v.axes hv.dim_match hid hPos flat hflat]
  · simp [hc]

private theorem appendExpr_eq_append
    {DType : Type}
    {shape : Shape}
    (out e : Expr DType shape)
  : (appendExpr out e).1 = out ++ e.map (·.remapLocals (· + out.size)) := by
  unfold appendExpr
  dsimp only
  rw [← Array.foldl_toList]
  have hgen : ∀ (l : List (ScalarOp DType shape)) (acc : Expr DType shape),
      l.foldl (init := acc) (fun o inst => o.push (inst.remapLocals (· + out.size))) =
        acc ++ (l.map (·.remapLocals (· + out.size))).toArray := by
    intro l
    induction l with
    | nil => intro acc; simp
    | cons x xs ih =>
      intro acc
      simp only [List.foldl_cons, List.map_cons]
      rw [ih (acc.push _)]
      apply Array.ext'
      simp
  rw [hgen e.toList out]
  congr 1
  apply Array.ext'
  simp

private theorem appendExpr_size
    {DType : Type}
    {shape : Shape}
    (out e : Expr DType shape)
  : (appendExpr out e).1.size = out.size + e.size := by
  rw [appendExpr_eq_append, Array.size_append, Array.size_map]

private theorem appendExpr_snd
    {DType : Type}
    {shape : Shape}
    (out e : Expr DType shape)
  : (appendExpr out e).2 = out.size + e.size - 1 := by
  have h : (appendExpr out e).2 = (appendExpr out e).1.size - 1 := rfl
  rw [h, appendExpr_size]

private theorem evalExprLocals_appendExpr
    {DType : Type}
    [Datatype DType]
    {shapes : Array Shape}
    {allowReduced : Bool}
    {shape : Shape}
    (rawBufs : Array (Array DType))
    (out e : Expr DType shape)
    (he : ExprWF shapes allowReduced e)
    (flat : Nat)
    (coord? : Option (Index shape))
    (r : DType)
  : evalExprLocals rawBufs (appendExpr out e).1 flat coord? r =
      evalExprLocals rawBufs out flat coord? r ++ evalExprLocals rawBufs e flat coord? r := by
  rw [appendExpr_eq_append]
  unfold evalExprLocals
  rw [← Array.foldl_toList, Array.toList_append, List.foldl_append,
      Array.toList_map, List.foldl_map, ← Array.foldl_toList (xs := out),
      ← Array.foldl_toList (xs := e)]
  let localsOut := out.toList.foldl (init := #[]) fun locals inst =>
    locals.push (evalScalarOp rawBufs flat coord? r locals inst)
  have hsz : localsOut.size = out.size := by
    have := evalExprLocals_size rawBufs out flat coord? r
    unfold evalExprLocals at this
    rw [← Array.foldl_toList] at this
    exact this
  have hgen : ∀ (l : List (ScalarOp DType shape)) (accE : Array DType),
      (∀ (i : Nat) (hi : i < l.length),
        match l[i] with
        | .op _ args => ∀ j, args j < accE.size + i
        | _ => True) →
      l.foldl (init := localsOut ++ accE) (fun locals inst =>
        locals.push (evalScalarOp rawBufs flat coord? r locals (inst.remapLocals (· + out.size)))) =
      localsOut ++ l.foldl (init := accE) (fun locals inst =>
        locals.push (evalScalarOp rawBufs flat coord? r locals inst)) := by
    intro l
    induction l with
    | nil => intro accE _; rfl
    | cons x xs ih =>
      intro accE hwf
      simp only [List.foldl_cons]
      have hx := hwf 0 (by simp)
      have hstep : evalScalarOp rawBufs flat coord? r (localsOut ++ accE)
            (x.remapLocals (· + out.size)) =
          evalScalarOp rawBufs flat coord? r accE x := by
        cases x with
        | load _ => rfl
        | const _ => rfl
        | reduced => rfl
        | op operator args =>
          letI : Inhabited DType := ⟨Datatype.zero⟩
          simp only [ScalarOp.remapLocals, evalScalarOp]
          congr 1
          funext j
          have hj : args j < accE.size := by simpa using hx j
          have hlt : args j + out.size < (localsOut ++ accE).size := by
            rw [Array.size_append, hsz, Nat.add_comm (args j)]
            exact Nat.add_lt_add_left hj out.size
          have hge : localsOut.size ≤ args j + out.size := by
            rw [hsz]; exact Nat.le_add_left out.size (args j)
          rw [getElem!_pos (localsOut ++ accE) (args j + out.size) hlt,
              getElem!_pos accE (args j) hj,
              Array.getElem_append_right hge]
          congr 1
          rw [hsz]
          exact Nat.add_sub_cancel (args j) out.size
      rw [hstep]
      have hpush : (localsOut ++ accE).push (evalScalarOp rawBufs flat coord? r accE x) =
          localsOut ++ accE.push (evalScalarOp rawBufs flat coord? r accE x) := by
        apply Array.ext'; simp
      rw [hpush]
      apply ih (accE.push _)
      intro i hi
      have hnext := hwf (i + 1) (by simp; omega)
      simpa [Array.size_push, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using hnext
  have hres := hgen e.toList #[] (by
    intro i hi
    have hinst := he.inst_wf i (by simpa using hi)
    rw [Array.getElem_toList]
    cases hcase : e[i]'(by simpa using hi) with
    | load _ => trivial
    | const _ => trivial
    | reduced => trivial
    | op _ _ => simp only [hcase] at hinst; simpa using hinst)
  simpa [localsOut, Function.comp] using hres

private theorem evalExprLocals_reindex
    {DType : Type}
    [Datatype DType]
    {shapes : Array Shape}
    {allowReduced : Bool}
    {mid out : Shape}
    (rawBufs : Array (Array DType))
    (outer : AxisMap mid out)
    (ho : dimMatch outer)
    (hMidPos : 0 < mid.numel)
    (hOutPos : 0 < out.numel)
    (expr : Expr DType mid)
    (he : ExprWF shapes allowReduced expr)
    (flat : Nat)
    (hflat : flat < out.numel)
    (r : DType)
  : evalExprLocals rawBufs (expr.map (·.reindex outer)) flat
      (some (decodeIndex out hOutPos (Accessor.contiguous out).pitch flat)) r =
    evalExprLocals rawBufs expr
      (outer.toAccessor.linearIndex (decodeIndex out hOutPos (Accessor.contiguous out).pitch flat))
      (some (decodeIndex mid hMidPos (Accessor.contiguous mid).pitch
        (outer.toAccessor.linearIndex
          (decodeIndex out hOutPos (Accessor.contiguous out).pitch flat)))) r := by
  let coordOut := decodeIndex out hOutPos (Accessor.contiguous out).pitch flat
  let flatMid := outer.toAccessor.linearIndex coordOut
  have hflatMid : flatMid < mid.numel := axisMap_linearIndex_lt outer ho coordOut
  let coordMid := decodeIndex mid hMidPos (Accessor.contiguous mid).pitch flatMid
  change evalExprLocals rawBufs (expr.map (·.reindex outer)) flat (some coordOut) r =
    evalExprLocals rawBufs expr flatMid (some coordMid) r
  unfold evalExprLocals
  rw [← Array.foldl_toList, Array.toList_map, List.foldl_map, ← Array.foldl_toList]
  have hgen : ∀ (l : List (ScalarOp DType mid)) (acc : Array DType),
      (∀ inst ∈ l, match inst with | .load v => ViewWF shapes v | _ => True) →
      l.foldl (init := acc) (fun locals inst =>
        locals.push (evalScalarOp rawBufs flat (some coordOut) r locals (inst.reindex outer))) =
      l.foldl (init := acc) (fun locals inst =>
        locals.push (evalScalarOp rawBufs flatMid (some coordMid) r locals inst)) := by
    intro l
    induction l with
    | nil => intro acc _; rfl
    | cons x xs ih =>
      intro acc hx
      simp only [List.foldl_cons]
      have hstep : evalScalarOp rawBufs flat (some coordOut) r acc (x.reindex outer) =
          evalScalarOp rawBufs flatMid (some coordMid) r acc x := by
        cases x with
        | load v =>
          have hv : ViewWF shapes v := hx (.load v) (by simp)
          have hcompWF : ViewWF shapes (v.compose outer) :=
            { buf_lt := hv.buf_lt
              raw_eq := hv.raw_eq
              dim_match := dimMatch_compose ho hv.dim_match
              acc_eq := rfl
              contig_eq := rfl }
          simp only [ScalarOp.reindex]
          rw [evalScalarOp_load_idx rawBufs (v.compose outer) hcompWF hOutPos flat hflat r acc,
              evalScalarOp_load_idx rawBufs v hv hMidPos flatMid hflatMid r acc]
          change (have : Inhabited DType := ⟨Datatype.zero⟩;
              rawBufs[v.buffer]![(outer.compose v.axes).toAccessor.linearIndex coordOut]!) =
            (have : Inhabited DType := ⟨Datatype.zero⟩;
              rawBufs[v.buffer]![v.axes.toAccessor.linearIndex
                (decodeIndex mid hMidPos (Accessor.contiguous mid).pitch
                  (outer.toAccessor.linearIndex coordOut))]!)
          rw [axisMap_compose_linearIndex outer v.axes ho hv.dim_match hMidPos coordOut]
        | const _ => rfl
        | reduced => rfl
        | op _ _ => rfl
      rw [hstep]
      exact ih _ (fun inst hm => hx inst (by simp [hm]))
  apply hgen expr.toList #[]
  intro inst hmem
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hmem
  have hinst := he.inst_wf i (by simpa using hi)
  rw [Array.getElem_toList]
  cases hcase : expr[i]'(by simpa using hi) with
  | load v => simp only [hcase] at hinst; exact hinst
  | const _ => trivial
  | reduced => trivial
  | op _ _ => trivial

private theorem evalExpr_reindex
    {DType : Type}
    [Datatype DType]
    {shapes : Array Shape}
    {allowReduced : Bool}
    {mid out : Shape}
    (rawBufs : Array (Array DType))
    (outer : AxisMap mid out)
    (ho : dimMatch outer)
    (hMidPos : 0 < mid.numel)
    (hOutPos : 0 < out.numel)
    (expr : Expr DType mid)
    (he : ExprWF shapes allowReduced expr)
    (flat : Nat)
    (hflat : flat < out.numel)
    (r : DType)
  : evalExpr rawBufs (expr.map (·.reindex outer)) flat
      (some (decodeIndex out hOutPos (Accessor.contiguous out).pitch flat)) r =
    evalExpr rawBufs expr
      (outer.toAccessor.linearIndex (decodeIndex out hOutPos (Accessor.contiguous out).pitch flat))
      (some (decodeIndex mid hMidPos (Accessor.contiguous mid).pitch
        (outer.toAccessor.linearIndex
          (decodeIndex out hOutPos (Accessor.contiguous out).pitch flat)))) r := by
  unfold evalExpr
  rw [evalExprLocals_reindex rawBufs outer ho hMidPos hOutPos expr he flat hflat r]

--
-- `ExprWF` structural lemmas
--

private def InstsWF {DType : Type} (shapes : Array Shape) (allowReduced : Bool) {shape : Shape}
    (expr : Expr DType shape) : Prop :=
  ∀ (i : Nat) (hi : i < expr.size),
    match expr[i] with
    | .load v => ViewWF shapes v
    | .const _ => True
    | .reduced => allowReduced = true
    | .op _ args => ∀ j, args j < i

private theorem viewWF_weaken
    {shapes1 shapes2 : Array Shape}
    {shape : Shape}
    {v : View shape}
    (hle : shapes1.size ≤ shapes2.size)
    (heq : ∀ (i : Nat) (hi : i < shapes1.size), shapes1[i] = shapes2[i]'(Nat.lt_of_lt_of_le hi hle))
    (hv : ViewWF shapes1 v)
  : ViewWF shapes2 v :=
  { buf_lt := Nat.lt_of_lt_of_le hv.buf_lt hle
    raw_eq := by rw [hv.raw_eq, heq v.buffer hv.buf_lt]
    dim_match := hv.dim_match
    acc_eq := hv.acc_eq
    contig_eq := hv.contig_eq }

private theorem exprWF_weaken
    {DType : Type}
    {shapes1 shapes2 : Array Shape}
    {a1 a2 : Bool}
    {shape : Shape}
    {e : Expr DType shape}
    (hle : shapes1.size ≤ shapes2.size)
    (heq : ∀ (i : Nat) (hi : i < shapes1.size), shapes1[i] = shapes2[i]'(Nat.lt_of_lt_of_le hi hle))
    (ha : a1 = true → a2 = true)
    (he : ExprWF shapes1 a1 e)
  : ExprWF shapes2 a2 e :=
  { nonempty := he.nonempty
    inst_wf := fun i hi => by
      have h := he.inst_wf i hi
      cases hcase : e[i] with
      | load v => simp only [hcase] at h; exact viewWF_weaken hle heq h
      | const _ => trivial
      | reduced => simp only [hcase] at h; exact ha h
      | op _ _ => simp only [hcase] at h; exact h }

private theorem exprWF_reindex
    {DType : Type}
    {shapes : Array Shape}
    {allowReduced : Bool}
    {mid out : Shape}
    {e : Expr DType mid}
    (outer : AxisMap mid out)
    (ho : dimMatch outer)
    (he : ExprWF shapes allowReduced e)
  : ExprWF shapes allowReduced (e.map (·.reindex outer)) :=
  { nonempty := by rw [Array.size_map]; exact he.nonempty
    inst_wf := fun i hi => by
      have hi' : i < e.size := by simpa using hi
      have h := he.inst_wf i hi'
      rw [Array.getElem_map]
      cases hcase : e[i]'hi' with
      | load v =>
        simp only [hcase] at h
        exact { buf_lt := h.buf_lt
                raw_eq := h.raw_eq
                dim_match := dimMatch_compose ho h.dim_match
                acc_eq := rfl
                contig_eq := rfl }
      | const _ => trivial
      | reduced => simp only [hcase] at h; exact h
      | op _ _ => simp only [hcase] at h; exact h }

private theorem instsWF_appendExpr
    {DType : Type}
    {shapes : Array Shape}
    {allowReduced : Bool}
    {shape : Shape}
    {out e : Expr DType shape}
    (hout : InstsWF shapes allowReduced out)
    (he : ExprWF shapes allowReduced e)
  : InstsWF shapes allowReduced (appendExpr out e).1 := by
  intro i hi
  simp only [appendExpr_eq_append] at hi ⊢
  by_cases hlt : i < out.size
  · rw [Array.getElem_append_left hlt]
    exact hout i hlt
  · have hge : out.size ≤ i := Nat.le_of_not_lt hlt
    rw [Array.getElem_append_right hge, Array.getElem_map]
    have hi' : i - out.size < e.size := by
      rw [Array.size_append, Array.size_map] at hi; omega
    have h := he.inst_wf (i - out.size) hi'
    cases hcase : e[i - out.size]'hi' with
    | load v => simp only [hcase] at h; exact h
    | const _ => trivial
    | reduced => simp only [hcase] at h; exact h
    | op _ args =>
      simp only [hcase] at h
      intro j
      have hj := h j
      exact Nat.add_lt_of_lt_sub hj

private theorem instsWF_push
    {DType : Type}
    {shapes : Array Shape}
    {allowReduced : Bool}
    {shape : Shape}
    {out : Expr DType shape}
    {inst : ScalarOp DType shape}
    (hout : InstsWF shapes allowReduced out)
    (hinst : match inst with
      | .load v => ViewWF shapes v
      | .const _ => True
      | .reduced => allowReduced = true
      | .op _ args => ∀ j, args j < out.size)
  : InstsWF shapes allowReduced (out.push inst) := by
  intro i hi
  by_cases hlt : i < out.size
  · rw [Array.getElem_push_lt hlt]; exact hout i hlt
  · have heq : i = out.size := by rw [Array.size_push] at hi; omega
    subst heq
    rw [Array.getElem_push_eq]
    exact hinst

private theorem axisMap_beq_eq_linearIndex
    {r1 r2 shape : Shape}
    (m1 : AxisMap r1 shape)
    (m2 : AxisMap r2 shape)
    (hbeq : AxisMap.beq m1 m2 = true)
    (coord : Index shape)
  : m1.toAccessor.linearIndex coord = m2.toAccessor.linearIndex coord := by
  simp only [AxisMap.beq, Bool.and_eq_true, beq_iff_eq] at hbeq
  obtain ⟨⟨hr, _⟩, haxes⟩ := hbeq
  subst hr
  have hm : m1 = m2 := by
    cases m1 with | mk a1 =>
    cases m2 with | mk a2 =>
    congr 1
    apply Vector.ext
    intro i hi
    have hget := congrArg (fun arr => arr[i]?) haxes
    simp only [Array.getElem?_map, Vector.getElem?_toArray] at hget
    have h1 : a1[i]? = some (a1[i]'hi) := Vector.getElem?_eq_getElem hi
    have h2 : a2[i]? = some (a2[i]'hi) := Vector.getElem?_eq_getElem hi
    rw [h1, h2] at hget
    simp only [Option.map_some, Option.some.injEq] at hget
    exact Fin.ext hget
  rw [hm]

private theorem evalExprLocals_noReduced_irrel
    {DType : Type}
    [Datatype DType]
    {shapes : Array Shape}
    {shape : Shape}
    (rawBufs : Array (Array DType))
    (expr : Expr DType shape)
    (he : ExprWF shapes false expr)
    (flat : Nat)
    (coord? : Option (Index shape))
    (r1 r2 : DType)
  : evalExprLocals rawBufs expr flat coord? r1 = evalExprLocals rawBufs expr flat coord? r2 := by
  unfold evalExprLocals
  rw [← Array.foldl_toList, ← Array.foldl_toList]
  have hgen : ∀ (l : List (ScalarOp DType shape)) (acc : Array DType),
      (∀ inst ∈ l, match inst with | .reduced => False | _ => True) →
      l.foldl (init := acc) (fun locals inst =>
        locals.push (evalScalarOp rawBufs flat coord? r1 locals inst)) =
      l.foldl (init := acc) (fun locals inst =>
        locals.push (evalScalarOp rawBufs flat coord? r2 locals inst)) := by
    intro l
    induction l with
    | nil => intro acc _; rfl
    | cons x xs ih =>
      intro acc hx
      simp only [List.foldl_cons]
      have hstep : evalScalarOp rawBufs flat coord? r1 acc x =
          evalScalarOp rawBufs flat coord? r2 acc x := by
        cases x with
        | load _ => rfl
        | const _ => rfl
        | reduced => exact False.elim (hx .reduced (by simp))
        | op _ _ => rfl
      rw [hstep]
      exact ih _ (fun inst hm => hx inst (by simp [hm]))
  apply hgen expr.toList #[]
  intro inst hmem
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hmem
  have hinst := he.inst_wf i (by simpa using hi)
  rw [Array.getElem_toList]
  cases hcase : expr[i]'(by simpa using hi) with
  | load _ => trivial
  | const _ => trivial
  | reduced => simp only [hcase] at hinst; exact Bool.false_ne_true hinst
  | op _ _ => trivial

--
-- `StepEnv` and `inlineExpr` soundness
--

private def evalStepOne
    {DType : Type}
    [Datatype DType]
    {I : (Shape → Type) → Type}
    [PyTree I]
    (inputs : I (Value DType))
    (bufs : Buffers DType)
    (step : Step (PyTree.Pos I) DType)
  : Except String ((shape : Shape) × Value DType shape) := do
  let v ← evalStepOp inputs bufs step.op step.numel step.numel_eq step.strides
  pure ⟨step.shape, v⟩

private structure StepEnv
    {DType : Type}
    [Datatype DType]
    {I : (Shape → Type) → Type}
    [PyTree I]
    (inputs : I (Value DType))
    (steps : Array (Step (PyTree.Pos I) DType))
    (bufs : Buffers DType)
  : Prop where
  size_eq : bufs.size = steps.size
  shape_eq : ∀ (b : Nat) (hb : b < steps.size),
    (bufs[b]'(size_eq ▸ hb)).1 = steps[b].shape
  wf : ∀ (b : Nat) (hb : b < steps.size),
    StepWF ((steps.extract 0 b).map (·.shape)) steps[b]
  eval_eq : ∀ (b : Nat) (hb : b < steps.size),
    evalStepOne inputs (bufs.extract 0 b) steps[b] = .ok (bufs[b]'(size_eq ▸ hb))

private theorem extract_shapes_prefix
    {In : Shape → Type}
    {DType : Type}
    (steps : Array (Step In DType))
    (b : Nat)
    (hb : b ≤ steps.size)
  : ((steps.extract 0 b).map (·.shape)).size ≤ (steps.map (·.shape)).size ∧
    ∀ (i : Nat) (hi : i < ((steps.extract 0 b).map (·.shape)).size),
      ((steps.extract 0 b).map (·.shape))[i] =
        (steps.map (·.shape))[i]'(by
          simp only [Array.size_map, Array.size_extract] at hi ⊢; omega) := by
  refine ⟨by simp; omega, ?_⟩
  intro i hi
  simp only [Array.size_map, Array.size_extract] at hi
  simp [Array.getElem_extract]

private theorem rawBuf_getElem_of_evalElementwise
    {DType : Type}
    [Datatype DType]
    {I : (Shape → Type) → Type}
    [PyTree I]
    {inputs : I (Value DType)}
    {steps : Array (Step (PyTree.Pos I) DType)}
    {bufs : Buffers DType}
    (henv : StepEnv inputs steps bufs)
    {b : Nat}
    (hb : b < steps.size)
    {sShape : Shape}
    {sNumel : Nat}
    {sNumelEq : sNumel = sShape.numel}
    {sStrides : Vector Nat sShape.size}
    {prodExpr : Expr DType sShape}
    (hs : steps[b] = ⟨sShape, sNumel, sNumelEq, sStrides, .elementwise prodExpr⟩)
    (hPos : 0 < sShape.numel)
    (flat : Nat)
    (hflat : flat < sShape.numel)
    (r : DType)
  : (have : Inhabited DType := ⟨Datatype.zero⟩;
      (bufs.map (·.2.toArray))[b]![flat]!) =
    evalExpr (bufs.map (·.2.toArray)) prodExpr flat
      (some (decodeIndex sShape hPos (Accessor.contiguous sShape).pitch flat)) r := by
  letI : Inhabited DType := ⟨Datatype.zero⟩
  have hwf := henv.wf b hb
  have heval := henv.eval_eq b hb
  have hsh := henv.shape_eq b hb
  have hbuflt : b < (bufs.map (·.2.toArray)).size := by simp [henv.size_eq, hb]
  rw [hs] at hwf
  have hExprWF : ExprWF ((steps.extract 0 b).map (·.shape)) false prodExpr := hwf.op_wf
  have hStrides : sStrides = (Accessor.contiguous sShape).pitch := hwf.strides_eq
  have hBufsSz : (bufs.extract 0 b).size = ((steps.extract 0 b).map (·.shape)).size := by
    simp [henv.size_eq]
  have hCheck : checkBuffers (bufs.extract 0 b) prodExpr.loadBuffers = .ok () := by
    apply checkBuffers_ok
    intro x hx
    rw [hBufsSz]
    exact loadBuffers_lt_of_exprWF hExprWF x hx
  have hNumelNe : sNumel ≠ 0 := by omega
  have hbufRaw : (bufs.map (·.2.toArray))[b]! =
      (Vector.ofFn (n := sNumel) fun fl =>
        let coord? :=
          if prodExpr.allContiguous then none
          else some (decodeIndex sShape hPos sStrides fl.val)
        evalExpr ((bufs.extract 0 b).map (·.2.toArray)) prodExpr fl.val coord?
          Datatype.zero).toArray := by
    rw [getElem!_pos (bufs.map (·.2.toArray)) b hbuflt, Array.getElem_map]
    rw [hs] at heval
    simp only [evalStepOne, evalStepOp, evalElementwise, hCheck, bind, Except.bind, hNumelNe,
      ↓reduceDIte, pure, Except.pure, Except.ok.injEq] at heval
    rw [← heval]
    rfl
  rw [hbufRaw]
  have hflat' : flat < sNumel := by omega
  have hltArr : flat < (Vector.ofFn (n := sNumel) fun fl =>
      let coord? :=
        if prodExpr.allContiguous then none
        else some (decodeIndex sShape hPos sStrides fl.val)
      evalExpr ((bufs.extract 0 b).map (·.2.toArray)) prodExpr fl.val coord?
        Datatype.zero).toArray.size := by simp [hflat']
  rw [getElem!_pos _ flat hltArr, Vector.getElem_toArray, Vector.getElem_ofFn]
  dsimp only
  have hPrefix : ∀ x, x < ((steps.extract 0 b).map (·.shape)).size →
      ((bufs.extract 0 b).map (·.2.toArray))[x]! = (bufs.map (·.2.toArray))[x]! := by
    intro x hx
    simp only [Array.size_map, Array.size_extract] at hx
    have hxb : x < b := by omega
    have hx1 : x < ((bufs.extract 0 b).map (·.2.toArray)).size := by
      simp [henv.size_eq]; omega
    have hx2 : x < (bufs.map (·.2.toArray)).size := by
      simp [henv.size_eq]; omega
    rw [getElem!_pos _ x hx1, getElem!_pos _ x hx2, Array.getElem_map, Array.getElem_map,
        Array.getElem_extract]
    have hidx : bufs[0 + x]'(by simp [henv.size_eq] at hx1 ⊢; omega) =
        bufs[x]'(by simp [henv.size_eq] at hx2 ⊢; omega) := by
      congr 1; omega
    rw [hidx]
  have hEvalPref : ∀ c? rv,
      evalExpr ((bufs.extract 0 b).map (·.2.toArray)) prodExpr flat c? rv =
      evalExpr (bufs.map (·.2.toArray)) prodExpr flat c? rv := fun c? rv => by
    unfold evalExpr
    rw [evalExprLocals_prefix_eq _ _ _ prodExpr hExprWF hPrefix flat c? rv]
  rw [hEvalPref]
  have hNoRed : ∀ c?,
      evalExpr (bufs.map (·.2.toArray)) prodExpr flat c? Datatype.zero =
      evalExpr (bufs.map (·.2.toArray)) prodExpr flat c? r := fun c? => by
    unfold evalExpr
    rw [evalExprLocals_noReduced_irrel _ prodExpr hExprWF flat c? Datatype.zero r]
  cases hct : prodExpr.allContiguous with
  | true =>
    simp only [↓reduceIte]
    rw [evalExpr_none_eq_some _ prodExpr hct hPos flat Datatype.zero, hNoRed]
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte, hStrides]
    rw [hNoRed]

private theorem rawBuf_getElem_of_literal_scalar
    {DType : Type}
    [Datatype DType]
    {I : (Shape → Type) → Type}
    [PyTree I]
    {inputs : I (Value DType)}
    {steps : Array (Step (PyTree.Pos I) DType)}
    {bufs : Buffers DType}
    (henv : StepEnv inputs steps bufs)
    {b : Nat}
    (hb : b < steps.size)
    {sNumel : Nat}
    {sNumelEq : sNumel = Shape.numel #[]}
    {sStrides : Vector Nat (#[] : Shape).size}
    {value : Value DType #[]}
    (hs : steps[b] = ⟨#[], sNumel, sNumelEq, sStrides, .literal value⟩)
  : (have : Inhabited DType := ⟨Datatype.zero⟩;
      (bufs.map (·.2.toArray))[b]![0]!) = value[0] := by
  letI : Inhabited DType := ⟨Datatype.zero⟩
  have heval := henv.eval_eq b hb
  have hsh := henv.shape_eq b hb
  have hbuflt : b < (bufs.map (·.2.toArray)).size := by simp [henv.size_eq, hb]
  have hbufRaw : (bufs.map (·.2.toArray))[b]! = value.toArray := by
    rw [getElem!_pos (bufs.map (·.2.toArray)) b hbuflt, Array.getElem_map]
    rw [hs] at heval
    simp only [evalStepOne, evalStepOp, bind, Except.bind, pure, Except.pure,
      Except.ok.injEq] at heval
    rw [← heval]
  rw [hbufRaw]
  have h0 : 0 < value.toArray.size := by rw [Vector.size_toArray]; exact Nat.zero_lt_one
  rw [getElem!_pos value.toArray 0 h0, Vector.getElem_toArray]

private theorem array_getElem!_eq {α : Type} [Inhabited α] (a : Array α) (i : Nat)
    (h : i < a.size) : a[i]! = a[i] :=
  getElem!_pos a i h

private theorem array_back!_eq {α : Type} [Inhabited α] (a : Array α) (h : 0 < a.size) :
    a.back! = a[a.size - 1]'(Nat.sub_lt h Nat.zero_lt_one) := by
  simp only [Array.back!]
  exact getElem!_pos a (a.size - 1) (Nat.sub_lt h Nat.zero_lt_one)

private def InlineLoadPost
    {DType : Type}
    [Datatype DType]
    (shapes : Array Shape)
    (rawBufs : Array (Array DType))
    (allowReduced : Bool)
    {shape : Shape}
    (flat : Nat)
    (coord : Index shape)
    (r : DType)
    (out : Expr DType shape)
    (view : View shape)
    (res : Expr DType shape × LocalId)
  : Prop :=
  InstsWF shapes allowReduced res.1 ∧
  out.size < res.1.size ∧
  res.2 = res.1.size - 1 ∧
  ∃ suf : Array DType,
    evalExprLocals rawBufs res.1 flat (some coord) r =
      evalExprLocals rawBufs out flat (some coord) r ++ suf ∧
    (have : Inhabited DType := ⟨Datatype.zero⟩;
      (evalExprLocals rawBufs res.1 flat (some coord) r)[res.2]! =
        rawBufs[view.buffer]![view.axes.toAccessor.linearIndex coord]!)

private theorem inlineLoad_push_load
    {DType : Type}
    [Datatype DType]
    {shapes : Array Shape}
    {rawBufs : Array (Array DType)}
    {allowReduced : Bool}
    {shape : Shape}
    (hPos : 0 < shape.numel)
    (flat : Nat)
    (hflat : flat < shape.numel)
    (r : DType)
    (out : Expr DType shape)
    (hout : InstsWF shapes allowReduced out)
    (view : View shape)
    (hview : ViewWF shapes view)
  : InlineLoadPost shapes rawBufs allowReduced flat
      (decodeIndex shape hPos (Accessor.contiguous shape).pitch flat) r out view
      (out.push (.load view), out.size) := by
  letI : Inhabited DType := ⟨Datatype.zero⟩
  let coord := decodeIndex shape hPos (Accessor.contiguous shape).pitch flat
  refine ⟨instsWF_push hout hview, by simp, by simp,
    #[evalScalarOp rawBufs flat (some coord) r (evalExprLocals rawBufs out flat (some coord) r)
      (.load view)], ?_, ?_⟩
  · rw [evalExprLocals_push_eq]; apply Array.ext'; simp [coord]
  · rw [evalExprLocals_push_eq]
    have hsz : (evalExprLocals rawBufs out flat (some coord) r).size = out.size :=
      evalExprLocals_size rawBufs out flat (some coord) r
    dsimp only
    rw [← hsz]
    have hlt : (evalExprLocals rawBufs out flat (some coord) r).size <
        ((evalExprLocals rawBufs out flat (some coord) r).push
          (evalScalarOp rawBufs flat (some coord) r
            (evalExprLocals rawBufs out flat (some coord) r) (.load view))).size := by simp
    rw [array_getElem!_eq _ _ hlt, Array.getElem_push_eq]
    exact evalScalarOp_load_idx rawBufs view hview hPos flat hflat r _

private theorem inlineLoad_append_eq
    {DType : Type}
    [Datatype DType]
    {shapes : Array Shape}
    {rawBufs : Array (Array DType)}
    {allowReduced : Bool}
    {shape : Shape}
    (flat : Nat)
    (coord : Index shape)
    (r : DType)
    (out e : Expr DType shape)
    (hout : InstsWF shapes allowReduced out)
    (he : ExprWF shapes allowReduced e)
    (view : View shape)
    (hval : evalExpr rawBufs e flat (some coord) r =
      (have : Inhabited DType := ⟨Datatype.zero⟩;
        rawBufs[view.buffer]![view.axes.toAccessor.linearIndex coord]!))
  : InlineLoadPost shapes rawBufs allowReduced flat coord r out view (appendExpr out e) := by
  letI : Inhabited DType := ⟨Datatype.zero⟩
  refine ⟨instsWF_appendExpr hout he,
    by rw [appendExpr_size]; have := he.nonempty; omega,
    by rw [appendExpr_snd, appendExpr_size],
    evalExprLocals rawBufs e flat (some coord) r,
    evalExprLocals_appendExpr rawBufs out e he flat (some coord) r, ?_⟩
  rw [evalExprLocals_appendExpr rawBufs out e he flat (some coord) r, appendExpr_snd]
  have hszOut : (evalExprLocals rawBufs out flat (some coord) r).size = out.size :=
    evalExprLocals_size rawBufs out flat (some coord) r
  have hszE : (evalExprLocals rawBufs e flat (some coord) r).size = e.size :=
    evalExprLocals_size rawBufs e flat (some coord) r
  have hne : 0 < e.size := he.nonempty
  have hlt : out.size + e.size - 1 <
      (evalExprLocals rawBufs out flat (some coord) r ++
        evalExprLocals rawBufs e flat (some coord) r).size := by
    rw [Array.size_append, hszOut, hszE]; omega
  have hge : (evalExprLocals rawBufs out flat (some coord) r).size ≤ out.size + e.size - 1 := by
    rw [hszOut]; omega
  dsimp only
  rw [array_getElem!_eq _ _ hlt, Array.getElem_append_right hge]
  have hback : (evalExprLocals rawBufs e flat (some coord) r)[out.size + e.size - 1 -
      (evalExprLocals rawBufs out flat (some coord) r).size]'(by rw [hszOut, hszE]; omega) =
      evalExpr rawBufs e flat (some coord) r := by
    unfold evalExpr
    rw [array_back!_eq _ (by rw [hszE]; omega)]
    congr 1; rw [hszOut, hszE]; omega
  rw [hback, hval]

private theorem inlineLoad_sound
    {DType : Type}
    [Datatype DType]
    {I : (Shape → Type) → Type}
    [PyTree I]
    {inputs : I (Value DType)}
    {steps : Array (Step (PyTree.Pos I) DType)}
    {bufs : Buffers DType}
    (henv : StepEnv inputs steps bufs)
    (counts : Array Nat)
    (isOutput : Array Bool)
    {shape : Shape}
    {allowReduced : Bool}
    (absorbReduce : Option (BufferId × Expr DType shape))
    (hPos : 0 < shape.numel)
    (flat : Nat)
    (hflat : flat < shape.numel)
    (r : DType)
    (hAbsorb : match absorbReduce with
      | none => True
      | some (rId, rEpi) =>
          allowReduced = true ∧
          ExprWF (steps.map (·.shape)) true rEpi ∧
          (∀ (v : View shape), v.buffer = rId → ViewWF (steps.map (·.shape)) v →
            v.contiguous = true →
            (have : Inhabited DType := ⟨Datatype.zero⟩;
              (bufs.map (·.2.toArray))[rId]![flat]!) =
              evalExpr (bufs.map (·.2.toArray)) rEpi flat
                (some (decodeIndex shape hPos (Accessor.contiguous shape).pitch flat)) r))
    (out : Expr DType shape)
    (hout : InstsWF (steps.map (·.shape)) allowReduced out)
    (view : View shape)
    (hview : ViewWF (steps.map (·.shape)) view)
    (hAbsorbContig : ∀ rId rEpi, absorbReduce = some (rId, rEpi) →
      view.buffer = rId → view.contiguous = true)
  : InlineLoadPost (steps.map (·.shape)) (bufs.map (·.2.toArray)) allowReduced flat
      (decodeIndex shape hPos (Accessor.contiguous shape).pitch flat) r out view
      (inlineLoad steps counts isOutput absorbReduce out view) := by
  letI : Inhabited DType := ⟨Datatype.zero⟩
  let shapes := steps.map (·.shape)
  let rawBufs := bufs.map (·.2.toArray)
  let coord := decodeIndex shape hPos (Accessor.contiguous shape).pitch flat
  have hDefault : InlineLoadPost shapes rawBufs allowReduced flat coord r out view
      (out.push (.load view), out.size) :=
    inlineLoad_push_load hPos flat hflat r out hout view hview
  have hNonReduce : InlineLoadPost shapes rawBufs allowReduced flat coord r out view
      (inlineLoad.inlineNonReduce steps counts isOutput out view) := by
    unfold inlineLoad.inlineNonReduce
    have hblt : view.buffer < steps.size := by simpa [Array.size_map] using hview.buf_lt
    rw [Array.getElem?_eq_getElem hblt]
    cases hs : steps[view.buffer]'hblt with
    | mk prodShape pNumel pNumelEq pStrides pOp =>
      cases pOp with
      | input _ => exact hDefault
      | literal value =>
        by_cases hEmpty : prodShape = #[]
        · subst hEmpty
          simp only [↓reduceDIte]
          refine ⟨instsWF_push hout trivial, by simp, by simp, #[value[0]], ?_, ?_⟩
          · rw [evalExprLocals_push_eq]; apply Array.ext'; simp [evalScalarOp]
          · rw [evalExprLocals_push_eq]
            have hsz : (evalExprLocals rawBufs out flat (some coord) r).size = out.size :=
              evalExprLocals_size rawBufs out flat (some coord) r
            dsimp only
            rw [← hsz]
            have hlt : (evalExprLocals rawBufs out flat (some coord) r).size <
                ((evalExprLocals rawBufs out flat (some coord) r).push
                  (evalScalarOp rawBufs flat (some coord) r
                    (evalExprLocals rawBufs out flat (some coord) r) (.const value[0]))).size := by
              simp
            rw [array_getElem!_eq _ _ hlt, Array.getElem_push_eq]
            simp only [evalScalarOp]
            have hrawEmpty : view.raw = #[] := by
              have hr := hview.raw_eq
              rw [Array.getElem_map, hs] at hr
              exact hr
            have hIdxZero : view.axes.toAccessor.linearIndex coord = 0 := by
              have hlt1 := axisMap_linearIndex_lt view.axes hview.dim_match coord
              have hnum : view.raw.numel = 1 := congrArg Shape.numel hrawEmpty
              omega
            rw [hIdxZero]
            exact (rawBuf_getElem_of_literal_scalar henv hblt hs).symm
        · simp only [hEmpty, ↓reduceDIte]; exact hDefault
      | elementwise prodExpr =>
        by_cases hCond : (!isOutput[view.buffer]! && counts[view.buffer]! == 1) = true
        · simp only [hCond, ↓reduceIte]
          by_cases hRaw : prodShape = view.raw
          · simp only [hRaw, ↓reduceDIte]
            have hProdStepWF := henv.wf view.buffer hblt
            rw [hs] at hProdStepWF
            have hPref := extract_shapes_prefix steps view.buffer (Nat.le_of_lt hblt)
            have hProdWF : ExprWF shapes allowReduced prodExpr :=
              exprWF_weaken hPref.1 hPref.2 (fun h => Bool.noConfusion h) hProdStepWF.op_wf
            have hOuterDM : dimMatch (hRaw ▸ view.axes : AxisMap prodShape shape) := by
              cases hRaw; exact hview.dim_match
            have hReidxWF : ExprWF shapes allowReduced
                (prodExpr.map (·.reindex (hRaw ▸ view.axes))) :=
              exprWF_reindex (hRaw ▸ view.axes) hOuterDM hProdWF
            have hProdPos : 0 < prodShape.numel := by
              have hlt := axisMap_linearIndex_lt (hRaw ▸ view.axes) hOuterDM coord
              omega
            apply inlineLoad_append_eq flat coord r out _ hout hReidxWF view
            rw [evalExpr_reindex rawBufs (hRaw ▸ view.axes) hOuterDM hProdPos hPos prodExpr
              hProdWF flat hflat r]
            have hFlatMid := axisMap_linearIndex_lt (hRaw ▸ view.axes) hOuterDM coord
            rw [← rawBuf_getElem_of_evalElementwise henv hblt hs hProdPos _ hFlatMid r]
            cases hRaw; rfl
          · simp only [hRaw, ↓reduceDIte]; exact hDefault
        · simp only [hCond, Bool.false_eq_true, ↓reduceIte]; exact hDefault
      | reduce _ _ _ _ _ _ _ => exact hDefault
  unfold inlineLoad
  cases absorbReduce with
  | none => exact hNonReduce
  | some pair =>
    obtain ⟨rId, rEpi⟩ := pair
    obtain ⟨hAR, hEpiWF, hEpiVal⟩ := hAbsorb
    by_cases hEq : view.buffer = rId
    · have hBeq : (view.buffer == rId) = true := by simp [hEq]
      simp only [hBeq, ↓reduceIte]
      have hEpiWF' : ExprWF shapes allowReduced rEpi := hAR ▸ hEpiWF
      have hContig : view.contiguous = true := hAbsorbContig rId rEpi rfl hEq
      have hHid : view.axes.isIdentity = true := hview.contig_eq ▸ hContig
      apply inlineLoad_append_eq flat coord r out rEpi hout hEpiWF' view
      rw [axisMap_isIdentity_linearIndex view.axes hview.dim_match hHid hPos flat hflat,
          hEq, ← hEpiVal view hEq hview hContig]
    · have hBeq : (view.buffer == rId) = false := by simp [hEq]
      simp only [hBeq, Bool.false_eq_true, ↓reduceIte]
      exact hNonReduce

--
-- `inlineExpr` well-formedness (holds for all shapes, including empty ones)
--

private theorem inlineLoad_wf
    {In : Shape → Type}
    {DType : Type}
    {steps : Array (Step In DType)}
    (hStepsWF : ∀ (b : Nat) (hb : b < steps.size),
      StepWF ((steps.extract 0 b).map (·.shape)) steps[b])
    (counts : Array Nat)
    (isOutput : Array Bool)
    {shape : Shape}
    {allowReduced : Bool}
    (absorbReduce : Option (BufferId × Expr DType shape))
    (hAbsorbWF : match absorbReduce with
      | none => True
      | some (_, rEpi) => allowReduced = true ∧ ExprWF (steps.map (·.shape)) true rEpi)
    (out : Expr DType shape)
    (hout : InstsWF (steps.map (·.shape)) allowReduced out)
    (view : View shape)
    (hview : ViewWF (steps.map (·.shape)) view)
  : let res := inlineLoad steps counts isOutput absorbReduce out view
    InstsWF (steps.map (·.shape)) allowReduced res.1 ∧
    out.size < res.1.size ∧
    res.2 = res.1.size - 1 := by
  let shapes := steps.map (·.shape)
  have hDefault : InstsWF shapes allowReduced (out.push (.load view)) ∧
      out.size < (out.push (.load view)).size ∧
      out.size = (out.push (.load view)).size - 1 :=
    ⟨instsWF_push hout hview, by simp, by simp⟩
  have hNonReduce :
      let res := inlineLoad.inlineNonReduce steps counts isOutput out view
      InstsWF shapes allowReduced res.1 ∧ out.size < res.1.size ∧ res.2 = res.1.size - 1 := by
    unfold inlineLoad.inlineNonReduce
    have hblt : view.buffer < steps.size := by simpa [Array.size_map] using hview.buf_lt
    rw [Array.getElem?_eq_getElem hblt]
    cases hs : steps[view.buffer]'hblt with
    | mk prodShape pNumel pNumelEq pStrides pOp =>
      cases pOp with
      | input _ => exact hDefault
      | literal value =>
        by_cases hEmpty : prodShape = #[]
        · subst hEmpty; simp only [↓reduceDIte]; exact ⟨instsWF_push hout trivial, by simp, by simp⟩
        · simp only [hEmpty, ↓reduceDIte]; exact hDefault
      | elementwise prodExpr =>
        by_cases hCond : (!isOutput[view.buffer]! && counts[view.buffer]! == 1) = true
        · simp only [hCond, ↓reduceIte]
          by_cases hRaw : prodShape = view.raw
          · simp only [hRaw, ↓reduceDIte]
            have hProdStepWF := hStepsWF view.buffer hblt
            rw [hs] at hProdStepWF
            have hPref := extract_shapes_prefix steps view.buffer (Nat.le_of_lt hblt)
            have hProdWF : ExprWF shapes allowReduced prodExpr :=
              exprWF_weaken hPref.1 hPref.2 (fun h => Bool.noConfusion h) hProdStepWF.op_wf
            have hOuterDM : dimMatch (hRaw ▸ view.axes : AxisMap prodShape shape) := by
              cases hRaw; exact hview.dim_match
            have hReidxWF := exprWF_reindex (hRaw ▸ view.axes) hOuterDM hProdWF
            exact ⟨instsWF_appendExpr hout hReidxWF,
              by rw [appendExpr_size]; have := hReidxWF.nonempty; omega,
              by rw [appendExpr_snd, appendExpr_size]⟩
          · simp only [hRaw, ↓reduceDIte]; exact hDefault
        · simp only [hCond, Bool.false_eq_true, ↓reduceIte]; exact hDefault
      | reduce _ _ _ _ _ _ _ => exact hDefault
  unfold inlineLoad
  cases absorbReduce with
  | none => exact hNonReduce
  | some pair =>
    obtain ⟨rId, rEpi⟩ := pair
    obtain ⟨hAR, hEpiWF⟩ := hAbsorbWF
    by_cases hEq : view.buffer = rId
    · have hBeq : (view.buffer == rId) = true := by simp [hEq]
      simp only [hBeq, ↓reduceIte]
      have hEpiWF' : ExprWF shapes allowReduced rEpi := hAR ▸ hEpiWF
      exact ⟨instsWF_appendExpr hout hEpiWF',
        by rw [appendExpr_size]; have := hEpiWF'.nonempty; omega,
        by rw [appendExpr_snd, appendExpr_size]⟩
    · have hBeq : (view.buffer == rId) = false := by simp [hEq]
      simp only [hBeq, Bool.false_eq_true, ↓reduceIte]
      exact hNonReduce

private structure InlineWFInv {DType : Type} (shapes : Array Shape) (allowReduced : Bool)
    {shape : Shape} (n : Nat) (st : InlineState DType shape) : Prop where
  map_size : st.localMap.size = n
  out_wf : InstsWF shapes allowReduced st.out
  map_lt : ∀ (j : Nat) (hj : j < n), st.localMap[j]'(map_size ▸ hj) < st.out.size
  cache_lt : ∀ entry ∈ st.cache.toList, entry.localId < st.out.size

private theorem array_push_lt_all
    {a : Array Nat}
    {n bound : Nat}
    (hsz : a.size = n)
    (hold : ∀ (j : Nat) (hj : j < n), a[j]'(hsz ▸ hj) < bound)
    {x : Nat}
    (hx : x < bound)
  : ∀ (j : Nat) (hj : j < n + 1), (a.push x)[j]'(by simp [hsz]; exact hj) < bound := by
  intro j hj
  by_cases hlt : j < n
  · rw [Array.getElem_push_lt (hsz ▸ hlt)]; exact hold j hlt
  · have heq : j = n := by omega
    subst heq
    have h1 : (a.push x)[j]'(by simp [hsz]) = (a.push x)[a.size]'(by simp) := by
      congr 1; exact hsz.symm
    rw [h1, Array.getElem_push_eq]
    exact hx

private theorem lookupInlined_some_mem
    {shape : Shape}
    {cache : Array (InlinedView shape)}
    {view : View shape}
    {lid : LocalId}
    (hlook : lookupInlined cache view = some lid)
  : ∃ entry ∈ cache.toList,
      entry.buffer = view.buffer ∧
      AxisMap.beq entry.axes view.axes = true ∧
      entry.localId = lid := by
  unfold lookupInlined at hlook
  rw [Option.map_eq_some_iff] at hlook
  obtain ⟨entry, hf, rfl⟩ := hlook
  have hmem : entry ∈ cache.toList := Array.mem_toList_iff.mpr (Array.mem_of_find?_eq_some hf)
  have hpred : (entry.buffer == view.buffer && AxisMap.beq entry.axes view.axes) = true := by
    rw [← Array.find?_toList] at hf
    exact List.find?_some
      (p := fun (e : InlinedView shape) => e.buffer == view.buffer && AxisMap.beq e.axes view.axes)
      hf
  simp only [Bool.and_eq_true, beq_iff_eq] at hpred
  exact ⟨entry, hmem, hpred.1, hpred.2, rfl⟩

private theorem inlineInst_wf
    {In : Shape → Type}
    {DType : Type}
    {steps : Array (Step In DType)}
    (hStepsWF : ∀ (b : Nat) (hb : b < steps.size),
      StepWF ((steps.extract 0 b).map (·.shape)) steps[b])
    (counts : Array Nat)
    (isOutput : Array Bool)
    {shape : Shape}
    {allowReduced : Bool}
    (absorbReduce : Option (BufferId × Expr DType shape))
    (hAbsorbWF : match absorbReduce with
      | none => True
      | some (_, rEpi) => allowReduced = true ∧ ExprWF (steps.map (·.shape)) true rEpi)
    (allowCache : Bool)
    {n : Nat}
    {st : InlineState DType shape}
    (hinv : InlineWFInv (steps.map (·.shape)) allowReduced n st)
    (inst : ScalarOp DType shape)
    (hinst : match inst with
      | .load v => ViewWF (steps.map (·.shape)) v
      | .const _ => True
      | .reduced => allowReduced = true
      | .op _ args => ∀ j, args j < n)
  : let st' := inlineInst steps counts isOutput absorbReduce allowCache st inst
    InlineWFInv (steps.map (·.shape)) allowReduced (n + 1) st' ∧
    (allowCache = false → 0 < st'.out.size) := by
  have hFreshLoad :
      ∀ (view : View shape), ViewWF (steps.map (·.shape)) view →
        let res := inlineLoad steps counts isOutput absorbReduce st.out view
        let st' : InlineState DType shape :=
          { out := res.1
            localMap := st.localMap.push res.2
            cache := st.cache.push ⟨view.buffer, view.raw, view.axes, res.2⟩ }
        InlineWFInv (steps.map (·.shape)) allowReduced (n + 1) st' ∧ 0 < st'.out.size := by
    intro view hv
    obtain ⟨hout', hlt', hlast'⟩ :=
      inlineLoad_wf hStepsWF counts isOutput absorbReduce hAbsorbWF st.out hinv.out_wf view hv
    have hpos : 0 < (inlineLoad steps counts isOutput absorbReduce st.out view).1.size :=
      Nat.lt_of_le_of_lt (Nat.zero_le _) hlt'
    have hreslt : (inlineLoad steps counts isOutput absorbReduce st.out view).2 <
        (inlineLoad steps counts isOutput absorbReduce st.out view).1.size := by
      rw [hlast']; exact Nat.sub_lt hpos Nat.zero_lt_one
    refine ⟨⟨by simp [hinv.map_size], hout',
      array_push_lt_all hinv.map_size (fun j hj => Nat.lt_trans (hinv.map_lt j hj) hlt') hreslt,
      fun entry hmem => ?_⟩, hpos⟩
    simp only [Array.toList_push, List.mem_append, List.mem_singleton] at hmem
    rcases hmem with h1 | h2
    · exact Nat.lt_trans (hinv.cache_lt entry h1) hlt'
    · subst h2; exact hreslt
  have hPushOp : ∀ (newInst : ScalarOp DType shape),
      (match newInst with
        | .load v => ViewWF (steps.map (·.shape)) v
        | .const _ => True
        | .reduced => allowReduced = true
        | .op _ args => ∀ j, args j < st.out.size) →
      let st' : InlineState DType shape :=
        { st with out := st.out.push newInst, localMap := st.localMap.push st.out.size }
      InlineWFInv (steps.map (·.shape)) allowReduced (n + 1) st' ∧ 0 < st'.out.size := by
    intro newInst hni
    refine ⟨⟨by simp [hinv.map_size], instsWF_push hinv.out_wf hni,
      array_push_lt_all hinv.map_size
        (fun j hj => Nat.lt_trans (hinv.map_lt j hj) (by simp)) (by simp),
      fun entry hmem => Nat.lt_trans (hinv.cache_lt entry hmem) (by simp)⟩, by simp⟩
  unfold inlineInst
  cases inst with
  | load view =>
    dsimp only
    cases hCache : allowCache with
    | true =>
      simp only [↓reduceIte]
      cases hlook : lookupInlined st.cache view with
      | some lid =>
        obtain ⟨entry, hmem, _, _, rfl⟩ := lookupInlined_some_mem hlook
        refine ⟨⟨by simp [hinv.map_size], hinv.out_wf,
          array_push_lt_all hinv.map_size hinv.map_lt (hinv.cache_lt entry hmem),
          hinv.cache_lt⟩, fun hf => Bool.noConfusion hf⟩
      | none =>
        have h := hFreshLoad view hinst
        exact ⟨h.1, fun _ => h.2⟩
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      have h := hFreshLoad view hinst
      exact ⟨h.1, fun _ => h.2⟩
  | const v => exact ⟨(hPushOp (.const v) trivial).1, fun _ => (hPushOp (.const v) trivial).2⟩
  | reduced => exact ⟨(hPushOp .reduced hinst).1, fun _ => (hPushOp .reduced hinst).2⟩
  | op operator args =>
    have hArgsLt : ∀ j, st.localMap[args j]! < st.out.size := by
      intro j
      have hj : args j < n := hinst j
      rw [array_getElem!_eq st.localMap (args j) (hinv.map_size ▸ hj)]
      exact hinv.map_lt (args j) hj
    have h := hPushOp (.op operator fun j => st.localMap[args j]!) hArgsLt
    exact ⟨h.1, fun _ => h.2⟩

private theorem inlineExpr_wf
    {In : Shape → Type}
    {DType : Type}
    {steps : Array (Step In DType)}
    (hStepsWF : ∀ (b : Nat) (hb : b < steps.size),
      StepWF ((steps.extract 0 b).map (·.shape)) steps[b])
    (counts : Array Nat)
    (isOutput : Array Bool)
    {shape : Shape}
    {aOrig aOut : Bool}
    (ha : aOrig = true → aOut = true)
    (absorbReduce : Option (BufferId × Expr DType shape))
    (hAbsorbWF : match absorbReduce with
      | none => True
      | some (_, rEpi) => aOut = true ∧ ExprWF (steps.map (·.shape)) true rEpi)
    (expr : Expr DType shape)
    (he : ExprWF (steps.map (·.shape)) aOrig expr)
  : ExprWF (steps.map (·.shape)) aOut (inlineExpr steps counts isOutput absorbReduce expr) := by
  unfold inlineExpr
  dsimp only
  rw [← Array.foldl_toList]
  have hzip : (expr.zipIdx).toList = expr.toList.zipIdx := by simp
  rw [hzip]
  have he' : ExprWF (steps.map (·.shape)) aOut expr :=
    exprWF_weaken (Nat.le_refl _) (fun _ _ => rfl) ha he
  have hgen : ∀ (k : Nat) (l : List (ScalarOp DType shape × Nat)) (st : InlineState DType shape)
      (hlen : k + l.length = expr.size),
      (∀ (i : Nat) (hi : i < l.length),
        l[i] = (expr[k + i]'(by omega), k + i)) →
      InlineWFInv (steps.map (·.shape)) aOut k st →
      (l = [] → 0 < st.out.size) →
      let stEnd := l.foldl (init := st) fun st p =>
        inlineInst steps counts isOutput absorbReduce (p.2 + 1 < expr.size) st p.1
      InlineWFInv (steps.map (·.shape)) aOut expr.size stEnd ∧ 0 < stEnd.out.size := by
    intro k l
    induction l generalizing k with
    | nil =>
      intro st hlen _ hinv hne
      have hk : k = expr.size := by simp at hlen; exact hlen
      subst hk
      exact ⟨hinv, hne rfl⟩
    | cons hd tl ih =>
      intro st hlen hget hinv _
      have hhd : hd = (expr[k]'(by simp at hlen; omega), k) := by
        have h0 := hget 0 (by simp)
        simpa [List.getElem_cons_zero] using h0
      rw [hhd]
      simp only [List.foldl_cons]
      have hinst := he'.inst_wf k (by simp at hlen; omega)
      have hstep := inlineInst_wf hStepsWF counts isOutput absorbReduce hAbsorbWF
        (k + 1 < expr.size) hinv (expr[k]'(by simp at hlen; omega)) hinst
      apply ih (k + 1) _ (by simp at hlen; omega)
      · intro i hi
        have := hget (i + 1) (by simp; omega)
        simpa [Nat.add_assoc, Nat.add_comm 1 i] using this
      · exact hstep.1
      · intro hnil
        have hlast : ¬(k + 1 < expr.size) := by simp [hnil] at hlen; omega
        exact hstep.2 (by simp [hlast])
  have hinit :
      InlineWFInv (steps.map (·.shape)) aOut 0 (⟨#[], #[], #[]⟩ : InlineState DType shape) :=
    ⟨rfl, fun _ hi => absurd hi (Nat.not_lt_zero _),
     fun _ hj => absurd hj (Nat.not_lt_zero _), by simp⟩
  have hres := hgen 0 expr.toList.zipIdx ⟨#[], #[], #[]⟩ (by simp)
    (fun i hi => by simp [List.getElem_zipIdx, Array.getElem_toList])
    hinit (fun hnil => by
      have : expr.size = 0 := by
        have := congrArg List.length hnil
        simpa using this
      have := he.nonempty
      omega)
  exact ⟨hres.2, hres.1.out_wf⟩

--
-- `inlineExpr` evaluation soundness
--

private theorem array_append_getElem!_left
    {α : Type}
    [Inhabited α]
    (a b : Array α)
    (i : Nat)
    (hi : i < a.size)
  : (a ++ b)[i]! = a[i]! := by
  have hlt : i < (a ++ b).size := by rw [Array.size_append]; omega
  rw [array_getElem!_eq (a ++ b) i hlt, array_getElem!_eq a i hi, Array.getElem_append_left hi]

private theorem array_push_getElem!_left
    {α : Type}
    [Inhabited α]
    (a : Array α)
    (x : α)
    (i : Nat)
    (hi : i < a.size)
  : (a.push x)[i]! = a[i]! := by
  have hlt : i < (a.push x).size := by simp; omega
  rw [array_getElem!_eq (a.push x) i hlt, array_getElem!_eq a i hi, Array.getElem_push_lt hi]

private structure InlineEvalInv
    {DType : Type}
    [Datatype DType]
    (shapes : Array Shape)
    (rawBufs : Array (Array DType))
    (allowReduced : Bool)
    {shape : Shape}
    (flat : Nat)
    (coord : Index shape)
    (r : DType)
    (origLocals : Array DType)
    (st : InlineState DType shape) : Prop where
  wf : InlineWFInv shapes allowReduced origLocals.size st
  map_val : ∀ (j : Nat) (hj : j < origLocals.size),
    (have : Inhabited DType := ⟨Datatype.zero⟩;
      (evalExprLocals rawBufs st.out flat (some coord) r)[st.localMap[j]'(wf.map_size ▸ hj)]! =
        origLocals[j])
  cache_val : ∀ entry ∈ st.cache.toList,
    (have : Inhabited DType := ⟨Datatype.zero⟩;
      (evalExprLocals rawBufs st.out flat (some coord) r)[entry.localId]! =
        rawBufs[entry.buffer]![entry.axes.toAccessor.linearIndex coord]!)

private theorem inlineInst_eval
    {DType : Type}
    [Datatype DType]
    {I : (Shape → Type) → Type}
    [PyTree I]
    {inputs : I (Value DType)}
    {steps : Array (Step (PyTree.Pos I) DType)}
    {bufs : Buffers DType}
    (henv : StepEnv inputs steps bufs)
    (counts : Array Nat)
    (isOutput : Array Bool)
    {shape : Shape}
    {allowReduced : Bool}
    (absorbReduce : Option (BufferId × Expr DType shape))
    (hPos : 0 < shape.numel)
    (flat : Nat)
    (hflat : flat < shape.numel)
    (r : DType)
    (hAbsorb : match absorbReduce with
      | none => True
      | some (rId, rEpi) =>
          allowReduced = true ∧
          ExprWF (steps.map (·.shape)) true rEpi ∧
          (∀ (v : View shape), v.buffer = rId → ViewWF (steps.map (·.shape)) v →
            v.contiguous = true →
            (have : Inhabited DType := ⟨Datatype.zero⟩;
              (bufs.map (·.2.toArray))[rId]![flat]!) =
              evalExpr (bufs.map (·.2.toArray)) rEpi flat
                (some (decodeIndex shape hPos (Accessor.contiguous shape).pitch flat)) r))
    (allowCache : Bool)
    {origLocals : Array DType}
    {st : InlineState DType shape}
    (hinv : InlineEvalInv (steps.map (·.shape)) (bufs.map (·.2.toArray)) allowReduced flat
      (decodeIndex shape hPos (Accessor.contiguous shape).pitch flat) r origLocals st)
    (inst : ScalarOp DType shape)
    (hinst : match inst with
      | .load v => ViewWF (steps.map (·.shape)) v
      | .const _ => True
      | .reduced => allowReduced = true
      | .op _ args => ∀ j, args j < origLocals.size)
    (hAbsorbContig : ∀ rId rEpi v, absorbReduce = some (rId, rEpi) →
      inst = .load v → v.buffer = rId → v.contiguous = true)
  : let rawBufs := bufs.map (·.2.toArray)
    let coord := decodeIndex shape hPos (Accessor.contiguous shape).pitch flat
    let newVal := evalScalarOp rawBufs flat (some coord) r origLocals inst
    let st' := inlineInst steps counts isOutput absorbReduce allowCache st inst
    InlineEvalInv (steps.map (·.shape)) rawBufs allowReduced flat coord r
      (origLocals.push newVal) st' ∧
    (allowCache = false →
      0 < st'.out.size ∧ evalExpr rawBufs st'.out flat (some coord) r = newVal) := by
  letI : Inhabited DType := ⟨Datatype.zero⟩
  let shapes := steps.map (·.shape)
  let rawBufs := bufs.map (·.2.toArray)
  let coord := decodeIndex shape hPos (Accessor.contiguous shape).pitch flat
  have hFreshLoad :
      ∀ (view : View shape), ViewWF shapes view →
        (∀ rId rEpi, absorbReduce = some (rId, rEpi) → view.buffer = rId → view.contiguous = true) →
        let res := inlineLoad steps counts isOutput absorbReduce st.out view
        let st' : InlineState DType shape :=
          { out := res.1
            localMap := st.localMap.push res.2
            cache := st.cache.push ⟨view.buffer, view.raw, view.axes, res.2⟩ }
        let newVal := evalScalarOp rawBufs flat (some coord) r origLocals (.load view)
        InlineEvalInv shapes rawBufs allowReduced flat coord r (origLocals.push newVal) st' ∧
        (0 < st'.out.size ∧ evalExpr rawBufs st'.out flat (some coord) r = newVal) := by
    intro view hv hvc
    have hpost := inlineLoad_sound henv counts isOutput absorbReduce hPos flat hflat r hAbsorb
      st.out hinv.wf.out_wf view hv hvc
    obtain ⟨hout', hlt', hlast', suf, hloc', hval'⟩ := hpost
    let res := inlineLoad steps counts isOutput absorbReduce st.out view
    have hpos : 0 < res.1.size := Nat.lt_of_le_of_lt (Nat.zero_le _) hlt'
    have hreslt : res.2 < res.1.size := by rw [hlast']; exact Nat.sub_lt hpos Nat.zero_lt_one
    have hszOut : (evalExprLocals rawBufs st.out flat (some coord) r).size = st.out.size :=
      evalExprLocals_size rawBufs st.out flat (some coord) r
    have hLoadVal : evalScalarOp rawBufs flat (some coord) r origLocals (.load view) =
        rawBufs[view.buffer]![view.axes.toAccessor.linearIndex coord]! :=
      evalScalarOp_load_idx rawBufs view hv hPos flat hflat r origLocals
    have hwf' : InlineWFInv shapes allowReduced
        (origLocals.push (evalScalarOp rawBufs flat (some coord) r origLocals (.load view))).size
        { out := res.1, localMap := st.localMap.push res.2,
          cache := st.cache.push ⟨view.buffer, view.raw, view.axes, res.2⟩ } := by
      refine ⟨by simp [hinv.wf.map_size], hout',
        fun j hj => array_push_lt_all hinv.wf.map_size
          (fun k hk => Nat.lt_trans (hinv.wf.map_lt k hk) hlt') hreslt j (by simpa using hj),
        fun entry hmem => ?_⟩
      simp only [Array.toList_push, List.mem_append, List.mem_singleton] at hmem
      rcases hmem with h1 | h2
      · exact Nat.lt_trans (hinv.wf.cache_lt entry h1) hlt'
      · subst h2; exact hreslt
    refine ⟨⟨hwf', ?_, ?_⟩, hpos, ?_⟩
    · intro j hj
      dsimp only
      by_cases hlt : j < origLocals.size
      · have hmapj : (st.localMap.push res.2)[j]'(by simp [hinv.wf.map_size]; simpa using hj) =
            st.localMap[j]'(hinv.wf.map_size ▸ hlt) :=
          Array.getElem_push_lt (hinv.wf.map_size ▸ hlt)
        rw [hmapj, Array.getElem_push_lt hlt, hloc',
          array_append_getElem!_left _ _ _ (hszOut ▸ hinv.wf.map_lt j hlt)]
        exact hinv.map_val j hlt
      · have heq : j = origLocals.size := by simp at hj; omega
        subst heq
        have hmapn : (st.localMap.push res.2)[origLocals.size]'(by simp [hinv.wf.map_size]) =
            res.2 := by
          have h1 : (st.localMap.push res.2)[origLocals.size]'(by simp [hinv.wf.map_size]) =
              (st.localMap.push res.2)[st.localMap.size]'(by simp) := by
            congr 1; exact hinv.wf.map_size.symm
          rw [h1, Array.getElem_push_eq]
        rw [hmapn, Array.getElem_push_eq, hval', hLoadVal]
    · intro entry hmem
      dsimp only at hmem ⊢
      simp only [Array.toList_push, List.mem_append, List.mem_singleton] at hmem
      rcases hmem with h1 | h2
      · rw [hloc', array_append_getElem!_left _ _ _ (hszOut ▸ hinv.wf.cache_lt entry h1)]
        exact hinv.cache_val entry h1
      · subst h2; exact hval'
    · unfold evalExpr
      have hsz1 : (evalExprLocals rawBufs res.1 flat (some coord) r).size = res.1.size :=
        evalExprLocals_size rawBufs res.1 flat (some coord) r
      rw [array_back!_eq _ (by rw [hsz1]; exact hpos),
        ← array_getElem!_eq _ _ (Nat.sub_lt (by rw [hsz1]; exact hpos) Nat.zero_lt_one),
        hsz1, ← hlast', hval', hLoadVal]
  have hPushOp : ∀ (newInst : ScalarOp DType shape) (val : DType),
      (match newInst with
        | .load v => ViewWF shapes v
        | .const _ => True
        | .reduced => allowReduced = true
        | .op _ args => ∀ j, args j < st.out.size) →
      evalScalarOp rawBufs flat (some coord) r
        (evalExprLocals rawBufs st.out flat (some coord) r) newInst = val →
      let st' : InlineState DType shape :=
        { st with out := st.out.push newInst, localMap := st.localMap.push st.out.size }
      InlineEvalInv shapes rawBufs allowReduced flat coord r (origLocals.push val) st' ∧
      (0 < st'.out.size ∧ evalExpr rawBufs st'.out flat (some coord) r = val) := by
    intro newInst val hni hval
    have hszOut : (evalExprLocals rawBufs st.out flat (some coord) r).size = st.out.size :=
      evalExprLocals_size rawBufs st.out flat (some coord) r
    have hwf' : InlineWFInv shapes allowReduced (origLocals.push val).size
        { st with out := st.out.push newInst, localMap := st.localMap.push st.out.size } :=
      ⟨by simp [hinv.wf.map_size], instsWF_push hinv.wf.out_wf hni,
       fun j hj => array_push_lt_all hinv.wf.map_size
         (fun k hk => Nat.lt_trans (hinv.wf.map_lt k hk) (by simp)) (by simp) j (by simpa using hj),
       fun entry hmem => Nat.lt_trans (hinv.wf.cache_lt entry hmem) (by simp)⟩
    have hpushVal :
        (evalExprLocals rawBufs (st.out.push newInst) flat (some coord) r)[st.out.size]! =
        val := by
      rw [evalExprLocals_push_eq, ← hszOut]
      have hlt : (evalExprLocals rawBufs st.out flat (some coord) r).size <
          ((evalExprLocals rawBufs st.out flat (some coord) r).push
            (evalScalarOp rawBufs flat (some coord) r
              (evalExprLocals rawBufs st.out flat (some coord) r) newInst)).size := by simp
      rw [array_getElem!_eq _ _ hlt, Array.getElem_push_eq, hval]
    refine ⟨⟨hwf', ?_, ?_⟩, by simp, ?_⟩
    · intro j hj
      dsimp only
      by_cases hlt : j < origLocals.size
      · have hmapj :
            (st.localMap.push st.out.size)[j]'(by simp [hinv.wf.map_size]; simpa using hj) =
            st.localMap[j]'(hinv.wf.map_size ▸ hlt) :=
          Array.getElem_push_lt (hinv.wf.map_size ▸ hlt)
        rw [hmapj, Array.getElem_push_lt hlt, evalExprLocals_push_eq,
          array_push_getElem!_left _ _ _ (hszOut ▸ hinv.wf.map_lt j hlt)]
        exact hinv.map_val j hlt
      · have heq : j = origLocals.size := by simp at hj; omega
        subst heq
        have hmapn : (st.localMap.push st.out.size)[origLocals.size]'(by simp [hinv.wf.map_size]) =
            st.out.size := by
          have h1 : (st.localMap.push st.out.size)[origLocals.size]'(by simp [hinv.wf.map_size]) =
              (st.localMap.push st.out.size)[st.localMap.size]'(by simp) := by
            congr 1; exact hinv.wf.map_size.symm
          rw [h1, Array.getElem_push_eq]
        rw [hmapn, Array.getElem_push_eq, hpushVal]
    · intro entry hmem
      dsimp only at hmem ⊢
      rw [evalExprLocals_push_eq,
        array_push_getElem!_left _ _ _ (hszOut ▸ hinv.wf.cache_lt entry hmem)]
      exact hinv.cache_val entry hmem
    · unfold evalExpr
      have hsz1 : (evalExprLocals rawBufs (st.out.push newInst) flat (some coord) r).size =
          st.out.size + 1 := by
        rw [evalExprLocals_size]; simp
      rw [array_back!_eq _ (by rw [hsz1]; omega),
        ← array_getElem!_eq _ _ (Nat.sub_lt (by rw [hsz1]; omega) Nat.zero_lt_one),
        hsz1]
      simpa using hpushVal
  unfold inlineInst
  cases inst with
  | load view =>
    dsimp only
    cases hCache : allowCache with
    | true =>
      simp only [↓reduceIte]
      cases hlook : lookupInlined st.cache view with
      | some lid =>
        obtain ⟨entry, hmem, hbuf, hbeq, rfl⟩ := lookupInlined_some_mem hlook
        have hwf' : InlineWFInv shapes allowReduced
            (origLocals.push
              (evalScalarOp rawBufs flat (some coord) r origLocals (.load view))).size
            { st with localMap := st.localMap.push entry.localId } :=
          ⟨by simp [hinv.wf.map_size], hinv.wf.out_wf,
           fun j hj => array_push_lt_all hinv.wf.map_size hinv.wf.map_lt
             (hinv.wf.cache_lt entry hmem) j (by simpa using hj),
           hinv.wf.cache_lt⟩
        refine ⟨⟨hwf', ?_, hinv.cache_val⟩, fun hf => Bool.noConfusion hf⟩
        intro j hj
        dsimp only
        by_cases hlt : j < origLocals.size
        · have hmapj : (st.localMap.push entry.localId)[j]'(by
              simp [hinv.wf.map_size]; simpa using hj) =
              st.localMap[j]'(hinv.wf.map_size ▸ hlt) :=
            Array.getElem_push_lt (hinv.wf.map_size ▸ hlt)
          rw [hmapj, Array.getElem_push_lt hlt]
          exact hinv.map_val j hlt
        · have heq : j = origLocals.size := by simp at hj; omega
          subst heq
          have hmapn : (st.localMap.push entry.localId)[origLocals.size]'(by
              simp [hinv.wf.map_size]) = entry.localId := by
            have h1 : (st.localMap.push entry.localId)[origLocals.size]'(by
                simp [hinv.wf.map_size]) =
                (st.localMap.push entry.localId)[st.localMap.size]'(by simp) := by
              congr 1; exact hinv.wf.map_size.symm
            rw [h1, Array.getElem_push_eq]
          rw [hmapn, Array.getElem_push_eq, hinv.cache_val entry hmem,
            evalScalarOp_load_idx rawBufs view hinst hPos flat hflat r origLocals,
            hbuf, axisMap_beq_eq_linearIndex entry.axes view.axes hbeq coord]
      | none =>
        have h := hFreshLoad view hinst (fun rId rEpi hAb => hAbsorbContig rId rEpi view hAb rfl)
        exact ⟨h.1, fun _ => h.2⟩
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      have h := hFreshLoad view hinst (fun rId rEpi hAb => hAbsorbContig rId rEpi view hAb rfl)
      exact ⟨h.1, fun _ => h.2⟩
  | const v =>
    have h := hPushOp (.const v) v trivial rfl
    exact ⟨h.1, fun _ => h.2⟩
  | reduced =>
    have h := hPushOp .reduced r hinst rfl
    exact ⟨h.1, fun _ => h.2⟩
  | op operator args =>
    have hArgsLt : ∀ j, st.localMap[args j]! < st.out.size := by
      intro j
      have hj : args j < origLocals.size := hinst j
      rw [array_getElem!_eq st.localMap (args j) (hinv.wf.map_size ▸ hj)]
      exact hinv.wf.map_lt (args j) hj
    have hOpEq : evalScalarOp rawBufs flat (some coord) r
        (evalExprLocals rawBufs st.out flat (some coord) r)
        (.op operator fun j => st.localMap[args j]!) =
        evalScalarOp rawBufs flat (some coord) r origLocals (.op operator args) := by
      simp only [evalScalarOp]
      congr 1
      funext j
      have hj : args j < origLocals.size := hinst j
      rw [array_getElem!_eq st.localMap (args j) (hinv.wf.map_size ▸ hj),
        hinv.map_val (args j) hj, array_getElem!_eq origLocals (args j) hj]
    have h := hPushOp (.op operator fun j => st.localMap[args j]!) _ hArgsLt hOpEq
    exact ⟨h.1, fun _ => h.2⟩

private theorem inlineExpr_eval
    {DType : Type}
    [Datatype DType]
    {I : (Shape → Type) → Type}
    [PyTree I]
    {inputs : I (Value DType)}
    {steps : Array (Step (PyTree.Pos I) DType)}
    {bufs : Buffers DType}
    (henv : StepEnv inputs steps bufs)
    (counts : Array Nat)
    (isOutput : Array Bool)
    {shape : Shape}
    {aOrig aOut : Bool}
    (ha : aOrig = true → aOut = true)
    (absorbReduce : Option (BufferId × Expr DType shape))
    (hPos : 0 < shape.numel)
    (flat : Nat)
    (hflat : flat < shape.numel)
    (r : DType)
    (hAbsorb : match absorbReduce with
      | none => True
      | some (rId, rEpi) =>
          aOut = true ∧
          ExprWF (steps.map (·.shape)) true rEpi ∧
          (∀ (v : View shape), v.buffer = rId → ViewWF (steps.map (·.shape)) v →
            v.contiguous = true →
            (have : Inhabited DType := ⟨Datatype.zero⟩;
              (bufs.map (·.2.toArray))[rId]![flat]!) =
              evalExpr (bufs.map (·.2.toArray)) rEpi flat
                (some (decodeIndex shape hPos (Accessor.contiguous shape).pitch flat)) r))
    (expr : Expr DType shape)
    (he : ExprWF (steps.map (·.shape)) aOrig expr)
    (hAbsorbContig : ∀ rId rEpi, absorbReduce = some (rId, rEpi) →
      allLoadsContiguous expr rId = true)
  : let rawBufs := bufs.map (·.2.toArray)
    let coord := decodeIndex shape hPos (Accessor.contiguous shape).pitch flat
    evalExpr rawBufs (inlineExpr steps counts isOutput absorbReduce expr) flat (some coord) r =
      evalExpr rawBufs expr flat (some coord) r := by
  letI : Inhabited DType := ⟨Datatype.zero⟩
  let shapes := steps.map (·.shape)
  let rawBufs := bufs.map (·.2.toArray)
  let coord := decodeIndex shape hPos (Accessor.contiguous shape).pitch flat
  have he' : ExprWF shapes aOut expr :=
    exprWF_weaken (Nat.le_refl _) (fun _ _ => rfl) ha he
  have hContigInst : ∀ (k : Nat) (hk : k < expr.size) rId rEpi v,
      absorbReduce = some (rId, rEpi) →
      expr[k] = .load v → v.buffer = rId → v.contiguous = true := by
    intro k hk rId rEpi v hAb hinst hEq
    have hAll := hAbsorbContig rId rEpi hAb
    unfold allLoadsContiguous at hAll
    rw [Array.all_eq_true] at hAll
    have hall := hAll k hk
    simp only [hinst, Bool.or_eq_true, bne_iff_ne] at hall
    rcases hall with hne | hc
    · exact absurd hEq hne
    · exact hc
  have hgen : ∀ (k : Nat) (l : List (ScalarOp DType shape × Nat))
      (st : InlineState DType shape) (origLocals : Array DType)
      (hlen : k + l.length = expr.size),
      (∀ (i : Nat) (hi : i < l.length), l[i] = (expr[k + i]'(by omega), k + i)) →
      origLocals.size = k →
      InlineEvalInv shapes rawBufs aOut flat coord r origLocals st →
      (l = [] → 0 < st.out.size ∧ evalExpr rawBufs st.out flat (some coord) r = origLocals.back!) →
      let stEnd := l.foldl (init := st) fun st p =>
        inlineInst steps counts isOutput absorbReduce (p.2 + 1 < expr.size) st p.1
      let origEnd := l.foldl (init := origLocals) fun locals p =>
        locals.push (evalScalarOp rawBufs flat (some coord) r locals p.1)
      evalExpr rawBufs stEnd.out flat (some coord) r = origEnd.back! := by
    intro k l
    induction l generalizing k with
    | nil =>
      intro st origLocals _ _ _ _ hnil
      exact (hnil rfl).2
    | cons hd tl ih =>
      intro st origLocals hlen hget hsz hinv _
      have hk : k < expr.size := by simp at hlen; omega
      have hhd : hd = (expr[k], k) := by
        have h0 := hget 0 (by simp)
        simpa [List.getElem_cons_zero] using h0
      rw [hhd]
      simp only [List.foldl_cons]
      have hinst : match expr[k] with
          | .load v => ViewWF shapes v
          | .const _ => True
          | .reduced => aOut = true
          | .op _ args => ∀ j, args j < origLocals.size := by
        have h0 := he'.inst_wf k hk
        cases hcase : expr[k] with
        | load v => simp only [hcase] at h0; exact h0
        | const _ => trivial
        | reduced => simp only [hcase] at h0; exact h0
        | op _ args => simp only [hcase] at h0; intro j; rw [hsz]; exact h0 j
      have hstep := inlineInst_eval henv counts isOutput absorbReduce hPos flat hflat r hAbsorb
        (k + 1 < expr.size) hinv expr[k] hinst (hContigInst k hk)
      apply ih (k + 1) _ _ (by simp at hlen; omega)
      · intro i hi
        have := hget (i + 1) (by simp; omega)
        simpa [Nat.add_assoc, Nat.add_comm 1 i] using this
      · simp [hsz]
      · exact hstep.1
      · intro hnil
        have hlast : ¬(k + 1 < expr.size) := by simp [hnil] at hlen; omega
        have h2 := hstep.2 (by simp [hlast])
        refine ⟨h2.1, ?_⟩
        rw [h2.2]
        have hback : (origLocals.push
            (evalScalarOp rawBufs flat (some coord) r origLocals expr[k])).back! =
            evalScalarOp rawBufs flat (some coord) r origLocals expr[k] := by
          rw [array_back!_eq _ (by simp)]
          simp
        exact hback.symm
  have hinit : InlineEvalInv shapes rawBufs aOut flat coord r #[]
      (⟨#[], #[], #[]⟩ : InlineState DType shape) :=
    ⟨⟨rfl, fun _ hi => absurd hi (Nat.not_lt_zero _),
      fun _ hj => absurd hj (Nat.not_lt_zero _), by simp⟩,
     fun _ hj => absurd hj (Nat.not_lt_zero _), by simp⟩
  have hres := hgen 0 expr.toList.zipIdx ⟨#[], #[], #[]⟩ #[] (by simp)
    (fun i hi => by simp [List.getElem_zipIdx, Array.getElem_toList])
    rfl hinit (fun hnil => by
      have : expr.size = 0 := by
        have := congrArg List.length hnil
        simpa using this
      have := he.nonempty
      omega)
  have hfoldOrig : ∀ (l : List (ScalarOp DType shape)) (k : Nat) (init : Array DType),
      (l.zipIdx k).foldl (init := init)
        (fun locals p => locals.push (evalScalarOp rawBufs flat (some coord) r locals p.1)) =
      l.foldl (init := init)
        (fun locals inst =>
          locals.push (evalScalarOp rawBufs flat (some coord) r locals inst)) := by
    intro l
    induction l with
    | nil => intro _ _; rfl
    | cons hd tl ih => intro k init; simp [List.zipIdx_cons, ih]
  unfold inlineExpr
  dsimp only
  rw [← Array.foldl_toList]
  have hzip : (expr.zipIdx).toList = expr.toList.zipIdx := by simp
  rw [hzip, hres, hfoldOrig expr.toList 0 #[]]
  unfold evalExpr evalExprLocals
  rw [← Array.foldl_toList]

--
-- Layer 4: Step-level fusion soundness (`fuseStepOp` and `fuseSteps`)
--

private theorem evalExpr_contig_eq
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (rawBufs : Array (Array DType))
    (expr : Expr DType shape)
    (hPos : 0 < shape.numel)
    (strides : Vector Nat shape.size)
    (hStrides : strides = (Accessor.contiguous shape).pitch)
    (flat : Nat)
    (r : DType)
  : (let coord? := if expr.allContiguous then none else some (decodeIndex shape hPos strides flat)
     evalExpr rawBufs expr flat coord? r) =
    evalExpr rawBufs expr flat
      (some (decodeIndex shape hPos (Accessor.contiguous shape).pitch flat)) r := by
  cases hct : expr.allContiguous with
  | true =>
    simp only [↓reduceIte]
    exact evalExpr_none_eq_some rawBufs expr hct hPos flat r
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte, hStrides]

private theorem rawBuf_prefix_eq
    {DType : Type}
    [Datatype DType]
    {I : (Shape → Type) → Type}
    [PyTree I]
    {inputs : I (Value DType)}
    {steps : Array (Step (PyTree.Pos I) DType)}
    {bufs : Buffers DType}
    (henv : StepEnv inputs steps bufs)
    {b : Nat}
    (hb : b < steps.size)
  : ∀ x, x < ((steps.extract 0 b).map (·.shape)).size →
      ((bufs.extract 0 b).map (·.2.toArray))[x]! = (bufs.map (·.2.toArray))[x]! := by
  intro x hx
  simp only [Array.size_map, Array.size_extract] at hx
  have hxb : x < b := by omega
  have hx1 : x < ((bufs.extract 0 b).map (·.2.toArray)).size := by simp [henv.size_eq]; omega
  have hx2 : x < (bufs.map (·.2.toArray)).size := by simp [henv.size_eq]; omega
  rw [getElem!_pos _ x hx1, getElem!_pos _ x hx2, Array.getElem_map, Array.getElem_map,
      Array.getElem_extract]
  have hidx : bufs[0 + x]'(by simp [henv.size_eq] at hx1 ⊢; omega) =
      bufs[x]'(by simp [henv.size_eq] at hx2 ⊢; omega) := by
    congr 1; omega
  rw [hidx]

private theorem reduce_inFlat_lt
    (inputShape : Shape)
    (axis : Fin inputShape.size)
    (hInPos : 0 < inputShape.numel)
    (outFlat : Nat)
    (hOutFlat : outFlat < (inputShape.eraseAxis axis).numel)
    (r : Nat)
    (hr : r < inputShape[axis])
  : let innerStride := inputShape.tailNumel (axis.val + 1)
    let axisDim := inputShape[axis]
    (outFlat / innerStride * axisDim + r) * innerStride + outFlat % innerStride <
      inputShape.numel := by
  dsimp only
  let innerStride := inputShape.tailNumel (axis.val + 1)
  let axisDim := inputShape[axis]
  let prefNumel := (inputShape.toList.take axis.val).foldl (· * ·) 1
  have hInnerPos : 0 < innerStride := tailNumel_pos inputShape hInPos (axis.val + 1)
  have hOutEq : (inputShape.eraseAxis axis).numel = prefNumel * innerStride := by
    rw [Shape.numel, ← Array.foldl_toList]
    have herase : (inputShape.eraseAxis axis).toList =
        inputShape.toList.take axis.val ++ inputShape.toList.drop (axis.val + 1) := by
      simp [Shape.eraseAxis, Array.toList_eraseIdx, List.eraseIdx_eq_take_drop_succ]
    rw [herase, List.foldl_append, foldl_mul_init, ← tailNumel_eq_drop]
  have hDivLt : outFlat / innerStride < prefNumel := by
    rw [hOutEq, Nat.mul_comm] at hOutFlat
    exact Nat.div_lt_of_lt_mul hOutFlat
  have hModLt : outFlat % innerStride < innerStride := Nat.mod_lt outFlat hInnerPos
  have hBlockLe : outFlat / innerStride * axisDim + r + 1 ≤ prefNumel * axisDim := by
    have h1 : (outFlat / innerStride + 1) * axisDim ≤ prefNumel * axisDim :=
      Nat.mul_le_mul_right axisDim hDivLt
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega
  have hMulLe : (outFlat / innerStride * axisDim + r + 1) * innerStride ≤
      (prefNumel * axisDim) * innerStride :=
    Nat.mul_le_mul_right innerStride hBlockLe
  have hTotalEq : (prefNumel * axisDim) * innerStride = inputShape.numel := by
    calc (prefNumel * axisDim) * innerStride
        = (prefNumel * innerStride) * axisDim := Nat.mul_right_comm _ _ _
      _ = (inputShape.eraseAxis axis).numel * inputShape[axis] := by rw [← hOutEq]
      _ = inputShape.numel := numel_eraseAxis_mul inputShape axis
  rw [Nat.add_mul, Nat.one_mul] at hMulLe
  change (outFlat / innerStride * axisDim + r) * innerStride + outFlat % innerStride <
    inputShape.numel
  omega

private theorem evalReduce_ok_decompose
    {DType : Type}
    [Datatype DType]
    {I : (Shape → Type) → Type}
    [PyTree I]
    {inputs : I (Value DType)}
    {steps : Array (Step (PyTree.Pos I) DType)}
    {bufs : Buffers DType}
    (henv : StepEnv inputs steps bufs)
    {b : Nat}
    (hb : b < steps.size)
    {inShape : Shape}
    {axis : Fin inShape.size}
    {sNumel : Nat}
    {sNumelEq : sNumel = (inShape.eraseAxis axis).numel}
    {sStrides : Vector Nat (inShape.eraseAxis axis).size}
    {body : Expr DType inShape}
    {op : ReduceOp}
    {inStrides : Vector Nat inShape.size}
    {axisDim innerStride : Nat}
    {epi : Expr DType (inShape.eraseAxis axis)}
    (hs : steps[b] = ⟨inShape.eraseAxis axis, sNumel, sNumelEq, sStrides,
      .reduce body op axis inStrides axisDim innerStride epi⟩)
    (hOutPos : 0 < (inShape.eraseAxis axis).numel)
  : (axisDim = 0 →
      ∃ acc : DType, emptyReduction op = .ok acc ∧
        ∀ (flat : Nat), flat < (inShape.eraseAxis axis).numel →
          (have : Inhabited DType := ⟨Datatype.zero⟩;
            (bufs.map (·.2.toArray))[b]![flat]!) =
            evalExpr (bufs.map (·.2.toArray)) epi flat
              (some (decodeIndex (inShape.eraseAxis axis) hOutPos
                (Accessor.contiguous (inShape.eraseAxis axis)).pitch flat)) acc) ∧
    (axisDim ≠ 0 →
      ∃ hInPos : 0 < inShape.numel,
        ∀ (flat : Nat), flat < (inShape.eraseAxis axis).numel →
          let rawBufs := bufs.map (·.2.toArray)
          let evalBody (r : Nat) : DType :=
            let inFlat := (flat / innerStride * axisDim + r) * innerStride + flat % innerStride
            evalExpr rawBufs body inFlat
              (some (decodeIndex inShape hInPos (Accessor.contiguous inShape).pitch inFlat))
              Datatype.zero
          let acc := Fin.foldl (axisDim - 1)
            (fun acc r => evalReduceOp op acc (evalBody (r.val + 1))) (evalBody 0)
          (have : Inhabited DType := ⟨Datatype.zero⟩;
            rawBufs[b]![flat]!) =
            evalExpr rawBufs epi flat
              (some (decodeIndex (inShape.eraseAxis axis) hOutPos
                (Accessor.contiguous (inShape.eraseAxis axis)).pitch flat)) acc) := by
  letI : Inhabited DType := ⟨Datatype.zero⟩
  let outShape := inShape.eraseAxis axis
  let rawBufs := bufs.map (·.2.toArray)
  let prefBufs := (bufs.extract 0 b).map (·.2.toArray)
  have hwf := henv.wf b hb
  have heval := henv.eval_eq b hb
  rw [hs] at hwf heval
  obtain ⟨hBodyWF, hEpiWF, hInStrides, hAxisDim, _⟩ := hwf.op_wf
  have hOutStrides : sStrides = (Accessor.contiguous outShape).pitch := hwf.strides_eq
  have hBufsSz : (bufs.extract 0 b).size = ((steps.extract 0 b).map (·.shape)).size := by
    simp [henv.size_eq]
  have hCheckBody : checkBuffers (bufs.extract 0 b) body.loadBuffers = .ok () :=
    checkBuffers_ok _ _ fun x hx => hBufsSz ▸ loadBuffers_lt_of_exprWF hBodyWF x hx
  have hCheckEpi : checkBuffers (bufs.extract 0 b) epi.loadBuffers = .ok () :=
    checkBuffers_ok _ _ fun x hx => hBufsSz ▸ loadBuffers_lt_of_exprWF hEpiWF x hx
  have hNumelNe : sNumel ≠ 0 := by omega
  have hbuflt : b < rawBufs.size := by simp [rawBufs, henv.size_eq, hb]
  have hPref := rawBuf_prefix_eq henv hb
  have hEpiPref : ∀ fl c? rv, evalExpr prefBufs epi fl c? rv = evalExpr rawBufs epi fl c? rv :=
    fun fl c? rv => by
      unfold evalExpr
      exact congrArg Array.back! (evalExprLocals_prefix_eq _ _ _ epi hEpiWF hPref fl c? rv)
  have hBodyPref : ∀ fl c? rv, evalExpr prefBufs body fl c? rv = evalExpr rawBufs body fl c? rv :=
    fun fl c? rv => by
      unfold evalExpr
      exact congrArg Array.back! (evalExprLocals_prefix_eq _ _ _ body hBodyWF hPref fl c? rv)
  simp only [evalStepOne, evalStepOp, evalReduce, hCheckBody, hCheckEpi, bind, Except.bind,
    hNumelNe, ↓reduceDIte] at heval
  constructor
  · intro hAz
    simp only [hAz, ↓reduceDIte] at heval
    cases hEmpty : (emptyReduction (DType := DType) op) with
    | error e => simp [hEmpty] at heval
    | ok acc =>
      simp only [hEmpty, pure, Except.pure, Except.ok.injEq] at heval
      refine ⟨acc, rfl, fun flat hflat => ?_⟩
      have hflat' : flat < sNumel := by omega
      have hbufRaw : rawBufs[b]! = (Vector.ofFn (n := sNumel) fun outFlat =>
          let coord? :=
            if epi.allContiguous then none
            else some (decodeIndex outShape hOutPos sStrides outFlat.val)
          evalExpr prefBufs epi outFlat.val coord? acc).toArray := by
        rw [getElem!_pos rawBufs b hbuflt, Array.getElem_map, ← heval]
        rfl
      dsimp only
      rw [hbufRaw]
      have hltArr : flat < (Vector.ofFn (n := sNumel) fun outFlat =>
          let coord? :=
            if epi.allContiguous then none
            else some (decodeIndex outShape hOutPos sStrides outFlat.val)
          evalExpr prefBufs epi outFlat.val coord? acc).toArray.size := by simp [hflat']
      rw [getElem!_pos _ flat hltArr, Vector.getElem_toArray, Vector.getElem_ofFn]
      dsimp only
      rw [evalExpr_contig_eq prefBufs epi hOutPos sStrides hOutStrides flat acc, hEpiPref]
  · intro hAzNe
    have hInPos : 0 < inShape.numel := by
      have hmul := numel_eraseAxis_mul inShape axis
      have hdimPos : 0 < inShape[axis] := by omega
      have := Nat.mul_pos hOutPos hdimPos
      omega
    simp only [hAzNe, ↓reduceDIte, hInPos, pure, Except.pure, Except.ok.injEq] at heval
    refine ⟨hInPos, fun flat hflat => ?_⟩
    have hflat' : flat < sNumel := by omega
    have hbufRaw : rawBufs[b]! = (Vector.ofFn (n := sNumel) fun outFlat =>
        let evalBody (r : Nat) : DType :=
          let inFlat := (outFlat.val / innerStride * axisDim + r) * innerStride +
            outFlat.val % innerStride
          let coord? :=
            if body.allContiguous then none else some (decodeIndex inShape hInPos inStrides inFlat)
          evalExpr prefBufs body inFlat coord? Datatype.zero
        let acc := Fin.foldl (axisDim - 1)
          (fun acc r => evalReduceOp op acc (evalBody (r.val + 1))) (evalBody 0)
        let coord? :=
          if epi.allContiguous then none
          else some (decodeIndex outShape hOutPos sStrides outFlat.val)
        evalExpr prefBufs epi outFlat.val coord? acc).toArray := by
      rw [getElem!_pos rawBufs b hbuflt, Array.getElem_map, ← heval]
      rfl
    dsimp only
    rw [hbufRaw]
    have hltArr : flat < (Vector.ofFn (n := sNumel) fun outFlat =>
        let evalBody (r : Nat) : DType :=
          let inFlat := (outFlat.val / innerStride * axisDim + r) * innerStride +
            outFlat.val % innerStride
          let coord? :=
            if body.allContiguous then none else some (decodeIndex inShape hInPos inStrides inFlat)
          evalExpr prefBufs body inFlat coord? Datatype.zero
        let acc := Fin.foldl (axisDim - 1)
          (fun acc r => evalReduceOp op acc (evalBody (r.val + 1))) (evalBody 0)
        let coord? :=
          if epi.allContiguous then none
          else some (decodeIndex outShape hOutPos sStrides outFlat.val)
        evalExpr prefBufs epi outFlat.val coord? acc).toArray.size := by simp [hflat']
    rw [getElem!_pos _ flat hltArr, Vector.getElem_toArray, Vector.getElem_ofFn]
    dsimp only
    rw [evalExpr_contig_eq prefBufs epi hOutPos sStrides hOutStrides flat, hEpiPref]
    have hBodyEq : ∀ r : Nat,
        (let inFlat := (flat / innerStride * axisDim + r) * innerStride + flat % innerStride
         let coord? :=
           if body.allContiguous then none else some (decodeIndex inShape hInPos inStrides inFlat)
         evalExpr prefBufs body inFlat coord? Datatype.zero) =
        (let inFlat := (flat / innerStride * axisDim + r) * innerStride + flat % innerStride
         evalExpr rawBufs body inFlat
           (some (decodeIndex inShape hInPos (Accessor.contiguous inShape).pitch inFlat))
           Datatype.zero) := fun r => by
      dsimp only
      rw [evalExpr_contig_eq prefBufs body hInPos inStrides hInStrides, hBodyPref]
    have hFoldEq : ∀ (n : Nat) (init1 init2 : DType) (f1 f2 : DType → Fin n → DType),
        init1 = init2 → (∀ a i, f1 a i = f2 a i) →
        Fin.foldl n f1 init1 = Fin.foldl n f2 init2 := by
      intro n init1 init2 f1 f2 hinit hf
      subst hinit
      have : f1 = f2 := funext fun a => funext fun i => hf a i
      rw [this]
    congr 1
    apply hFoldEq
    · exact hBodyEq 0
    · intro a i; rw [hBodyEq (i.val + 1)]

private theorem vector_cast_ofFn_ext
    {α : Type}
    {n m k : Nat}
    (h1 : n = k)
    (h2 : m = k)
    (f : Fin n → α)
    (g : Fin m → α)
    (hfg : ∀ (i : Nat) (hi : i < k), f ⟨i, h1 ▸ hi⟩ = g ⟨i, h2 ▸ hi⟩)
  : (Vector.ofFn f).cast h1 = (Vector.ofFn g).cast h2 := by
  ext i hi
  simp only [Vector.getElem_cast, Vector.getElem_ofFn]
  exact hfg i hi

private theorem findAbsorbableReduce_some
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    {steps : Array (Step In DType)}
    {counts : Array Nat}
    {isOutput : Array Bool}
    {expr : Expr DType shape}
    {rId : BufferId}
    (hfind : findAbsorbableReduce steps counts isOutput expr = some rId)
  : allLoadsContiguous expr rId = true := by
  unfold findAbsorbableReduce at hfind
  rw [← Array.find?_toList] at hfind
  have hpred := List.find?_some (p := fun (b : BufferId) =>
    if isOutput[b]! || counts[b]! != 1 || !allLoadsContiguous expr b then
      false
    else
      match steps[b]? with
      | some step => isReduceOp step.op && step.shape == shape
      | none => false) hfind
  by_cases hc : allLoadsContiguous expr rId = true
  · exact hc
  · have hcf : allLoadsContiguous expr rId = false := by
      cases h : allLoadsContiguous expr rId <;> simp_all
    simp [hcf] at hpred

private theorem tryAbsorbReduce_sound
    {DType : Type}
    [Datatype DType]
    {I : (Shape → Type) → Type}
    [PyTree I]
    {inputs : I (Value DType)}
    {steps : Array (Step (PyTree.Pos I) DType)}
    {bufs : Buffers DType}
    (henv : StepEnv inputs steps bufs)
    (counts : Array Nat)
    (isOutput : Array Bool)
    {shape : Shape}
    {numel : Nat}
    {numel_eq : numel = shape.numel}
    {strides : Vector Nat shape.size}
    {expr : Expr DType shape}
    (hStrides : strides = (Accessor.contiguous shape).pitch)
    (hExprWF : ExprWF (steps.map (·.shape)) false expr)
    {val : (s : Shape) × Value DType s}
    (heval : evalStepOne inputs bufs ⟨shape, numel, numel_eq, strides, .elementwise expr⟩ = .ok val)
    {rId : BufferId}
    (hrId : rId < steps.size)
    (hContig : allLoadsContiguous expr rId = true)
    {fused : Step (PyTree.Pos I) DType}
    (hTry : tryAbsorbReduce steps counts isOutput rId expr steps[rId].op = some fused)
  : fused.shape = shape ∧
    StepWF (steps.map (·.shape)) fused ∧
    evalStepOne inputs bufs fused = .ok val := by
  letI : Inhabited DType := ⟨Datatype.zero⟩
  let shapes := steps.map (·.shape)
  let rawBufs := bufs.map (·.2.toArray)
  cases hs : steps[rId]'hrId with
  | mk rShape rNumel rNumelEq rStrides rOp =>
    rw [hs] at hTry
    cases rOp with
    | input _ => simp [tryAbsorbReduce] at hTry
    | literal _ => simp [tryAbsorbReduce] at hTry
    | elementwise _ => simp [tryAbsorbReduce] at hTry
    | reduce body op axis inStrides axisDim innerStride epi =>
      rename_i inShape
      unfold tryAbsorbReduce at hTry
      dsimp only at hTry
      split at hTry
      · rename_i hShapeEq
        injection hTry with hFusedEq
        subst hFusedEq
        subst hShapeEq
        have hRStepWF := henv.wf rId hrId
        rw [hs] at hRStepWF
        obtain ⟨hBodyWF0, hEpiWF0, hInStrides, hAxisDim, hInnerStride⟩ := hRStepWF.op_wf
        have hPref := extract_shapes_prefix steps rId (Nat.le_of_lt hrId)
        have hBodyWF : ExprWF shapes false body :=
          exprWF_weaken hPref.1 hPref.2 (fun h => h) hBodyWF0
        have hEpiWF : ExprWF shapes true epi :=
          exprWF_weaken hPref.1 hPref.2 (fun h => h) hEpiWF0
        let fusedEpi := inlineExpr steps counts isOutput (some (rId, epi)) expr
        have hFusedEpiWF : ExprWF shapes true fusedEpi :=
          inlineExpr_wf henv.wf counts isOutput (fun h => Bool.noConfusion h)
            (some (rId, epi)) ⟨rfl, hEpiWF⟩ expr hExprWF
        have hFusedStepWF : StepWF shapes
            (mkStep (In := PyTree.Pos I)
              (.reduce body op axis inStrides axisDim innerStride fusedEpi)) :=
          ⟨rfl, by
            simp only [mkStep, LowerOpWF]
            exact ⟨hBodyWF, hFusedEpiWF, hInStrides, hAxisDim, hInnerStride⟩⟩
        refine ⟨rfl, hFusedStepWF, ?_⟩
        have hBufsSz : bufs.size = shapes.size := by simp [shapes, henv.size_eq]
        have hCheckExpr : checkBuffers bufs expr.loadBuffers = .ok () :=
          checkBuffers_ok _ _ fun x hx => hBufsSz ▸ loadBuffers_lt_of_exprWF hExprWF x hx
        have hCheckBody : checkBuffers bufs body.loadBuffers = .ok () :=
          checkBuffers_ok _ _ fun x hx => hBufsSz ▸ loadBuffers_lt_of_exprWF hBodyWF x hx
        have hCheckFusedEpi : checkBuffers bufs fusedEpi.loadBuffers = .ok () :=
          checkBuffers_ok _ _ fun x hx => hBufsSz ▸ loadBuffers_lt_of_exprWF hFusedEpiWF x hx
        simp only [evalStepOne, evalStepOp, evalElementwise, hCheckExpr, bind, Except.bind] at heval
        simp only [mkStep, evalStepOne, evalStepOp, evalReduce, hCheckBody, bind, Except.bind]
        rw [hCheckFusedEpi]
        dsimp only
        by_cases hOutZero : (inShape.eraseAxis axis).numel = 0
        · have hNumelZero : numel = 0 := by omega
          simp only [hNumelZero, ↓reduceDIte, pure, Except.pure, Except.ok.injEq] at heval
          simp only [hOutZero, ↓reduceDIte, pure, Except.pure, Except.ok.injEq]
          rw [← heval]
        · have hOutPos : 0 < (inShape.eraseAxis axis).numel := by omega
          have hNumelNe : numel ≠ 0 := by omega
          simp only [hNumelNe, ↓reduceDIte, pure, Except.pure, Except.ok.injEq] at heval
          simp only [hOutZero, ↓reduceDIte]
          have hDecomp := evalReduce_ok_decompose henv hrId hs hOutPos
          by_cases hAz : axisDim = 0
          · obtain ⟨acc, hEmpty, hRawEq⟩ := hDecomp.1 hAz
            simp only [hAz, ↓reduceDIte, hEmpty, pure, Except.pure, Except.ok.injEq]
            rw [← heval]
            congr 1
            refine vector_cast_ofFn_ext _ _ _ _ fun flat hflat => ?_
            dsimp only
            rw [evalExpr_contig_eq rawBufs fusedEpi hOutPos _ rfl flat acc,
                evalExpr_contig_eq rawBufs expr hOutPos strides hStrides flat Datatype.zero]
            have hInl := inlineExpr_eval henv counts isOutput (fun h => Bool.noConfusion h)
              (some (rId, epi)) hOutPos flat hflat acc
              ⟨rfl, hEpiWF, fun _ _ _ _ => hRawEq flat hflat⟩ expr hExprWF
              (fun _ _ hEq => by injection hEq with hEq'; cases hEq'; exact hContig)
            rw [hInl]
            unfold evalExpr
            rw [evalExprLocals_noReduced_irrel rawBufs expr hExprWF flat _ acc Datatype.zero]
          · obtain ⟨hInPos, hRawEq⟩ := hDecomp.2 hAz
            simp only [hAz, ↓reduceDIte, hInPos, pure, Except.pure, Except.ok.injEq]
            rw [← heval]
            congr 1
            refine vector_cast_ofFn_ext _ _ _ _ fun flat hflat => ?_
            dsimp only
            rw [evalExpr_contig_eq rawBufs fusedEpi hOutPos _ rfl flat,
                evalExpr_contig_eq rawBufs expr hOutPos strides hStrides flat Datatype.zero]
            let evalBody (r : Nat) : DType :=
              let inFlat := (flat / innerStride * axisDim + r) * innerStride + flat % innerStride
              evalExpr rawBufs body inFlat
                (some (decodeIndex inShape hInPos (Accessor.contiguous inShape).pitch inFlat))
                Datatype.zero
            let acc := Fin.foldl (axisDim - 1)
              (fun acc r => evalReduceOp op acc (evalBody (r.val + 1))) (evalBody 0)
            have hAccEq :
                Fin.foldl (axisDim - 1)
                  (fun a r => evalReduceOp op a
                    (let inFlat := (flat / innerStride * axisDim + (r.val + 1)) * innerStride +
                        flat % innerStride
                     let coord? := if body.allContiguous then none
                       else some (decodeIndex inShape hInPos inStrides inFlat)
                     evalExpr rawBufs body inFlat coord? Datatype.zero))
                  (let inFlat := (flat / innerStride * axisDim + 0) * innerStride +
                      flat % innerStride
                   let coord? := if body.allContiguous then none
                     else some (decodeIndex inShape hInPos inStrides inFlat)
                   evalExpr rawBufs body inFlat coord? Datatype.zero) = acc := by
              have hBodyEq : ∀ r : Nat,
                  (let inFlat := (flat / innerStride * axisDim + r) * innerStride +
                      flat % innerStride
                   let coord? := if body.allContiguous then none
                     else some (decodeIndex inShape hInPos inStrides inFlat)
                   evalExpr rawBufs body inFlat coord? Datatype.zero) = evalBody r := fun r => by
                dsimp only [evalBody]
                exact evalExpr_contig_eq rawBufs body hInPos inStrides hInStrides _ Datatype.zero
              have hFoldEq : ∀ (n : Nat) (i1 i2 : DType) (f1 f2 : DType → Fin n → DType),
                  i1 = i2 → (∀ a j, f1 a j = f2 a j) → Fin.foldl n f1 i1 = Fin.foldl n f2 i2 := by
                intro n i1 i2 f1 f2 hi hf; subst hi
                have : f1 = f2 := funext fun a => funext fun j => hf a j; rw [this]
              apply hFoldEq
              · exact hBodyEq 0
              · intro a j; rw [hBodyEq (j.val + 1)]
            rw [hAccEq]
            have hInl := inlineExpr_eval henv counts isOutput (fun h => Bool.noConfusion h)
              (some (rId, epi)) hOutPos flat hflat acc
              ⟨rfl, hEpiWF, fun _ _ _ _ => hRawEq flat hflat⟩ expr hExprWF
              (fun _ _ hEq => by injection hEq with hEq'; cases hEq'; exact hContig)
            rw [hInl]
            unfold evalExpr
            rw [evalExprLocals_noReduced_irrel rawBufs expr hExprWF flat _ acc Datatype.zero]
      · simp at hTry

private theorem fuseStepOp_sound
    {DType : Type}
    [Datatype DType]
    {I : (Shape → Type) → Type}
    [PyTree I]
    {inputs : I (Value DType)}
    {steps : Array (Step (PyTree.Pos I) DType)}
    {bufs : Buffers DType}
    (henv : StepEnv inputs steps bufs)
    (counts : Array Nat)
    (isOutput : Array Bool)
    (step : Step (PyTree.Pos I) DType)
    (hstepWF : StepWF (steps.map (·.shape)) step)
    {val : (s : Shape) × Value DType s}
    (heval : evalStepOne inputs bufs step = .ok val)
  : let fused := fuseStepOp steps counts isOutput step.op
    fused.shape = step.shape ∧
    StepWF (steps.map (·.shape)) fused ∧
    evalStepOne inputs bufs fused = .ok val := by
  let shapes := steps.map (·.shape)
  let rawBufs := bufs.map (·.2.toArray)
  have hBufsSz : bufs.size = shapes.size := by simp [shapes, henv.size_eq]
  cases step with
  | mk shape numel numel_eq strides op =>
    have hStrides : strides = (Accessor.contiguous shape).pitch := hstepWF.strides_eq
    cases op with
    | input name =>
      refine ⟨rfl, ⟨rfl, trivial⟩, ?_⟩
      simpa [fuseStepOp, mkStep, evalStepOne, evalStepOp] using heval
    | literal value =>
      refine ⟨rfl, ⟨rfl, trivial⟩, ?_⟩
      simpa [fuseStepOp, mkStep, evalStepOne, evalStepOp] using heval
    | elementwise expr =>
      have hExprWF : ExprWF shapes false expr := hstepWF.op_wf
      unfold fuseStepOp
      dsimp only
      have hNotAbsorbed :
          let fusedExpr := inlineExpr steps counts isOutput none expr
          let fused := mkStep (.elementwise fusedExpr)
          fused.shape = shape ∧ StepWF shapes fused ∧ evalStepOne inputs bufs fused = .ok val := by
        let fusedExpr := inlineExpr steps counts isOutput none expr
        have hFusedWF : ExprWF shapes false fusedExpr :=
          inlineExpr_wf henv.wf counts isOutput (fun h => h) none trivial expr hExprWF
        refine ⟨rfl, ⟨rfl, hFusedWF⟩, ?_⟩
        have hCheck1 : checkBuffers bufs expr.loadBuffers = .ok () :=
          checkBuffers_ok _ _ fun x hx => hBufsSz ▸ loadBuffers_lt_of_exprWF hExprWF x hx
        have hCheck2 : checkBuffers bufs fusedExpr.loadBuffers = .ok () :=
          checkBuffers_ok _ _ fun x hx => hBufsSz ▸ loadBuffers_lt_of_exprWF hFusedWF x hx
        simp only [evalStepOne, evalStepOp, evalElementwise, hCheck1, bind, Except.bind] at heval
        simp only [mkStep, evalStepOne, evalStepOp, evalElementwise, bind, Except.bind]
        rw [hCheck2]
        dsimp only
        by_cases hZero : shape.numel = 0
        · have hNZero : numel = 0 := by omega
          simp only [hNZero, ↓reduceDIte, pure, Except.pure, Except.ok.injEq] at heval
          simp only [hZero, ↓reduceDIte, pure, Except.pure, Except.ok.injEq]
          rw [← heval]
        · have hPos : 0 < shape.numel := by omega
          have hNNe : numel ≠ 0 := by omega
          simp only [hNNe, ↓reduceDIte, pure, Except.pure, Except.ok.injEq] at heval
          simp only [hZero, ↓reduceDIte, pure, Except.pure, Except.ok.injEq]
          rw [← heval]; congr 1
          refine vector_cast_ofFn_ext _ _ _ _ fun flat hflat => ?_
          dsimp only
          rw [evalExpr_contig_eq rawBufs fusedExpr hPos _ rfl flat Datatype.zero,
              evalExpr_contig_eq rawBufs expr hPos strides hStrides flat Datatype.zero]
          exact inlineExpr_eval henv counts isOutput (fun h => h) none hPos flat hflat
            Datatype.zero trivial expr hExprWF (fun _ _ h => nomatch h)
      cases hFind : findAbsorbableReduce steps counts isOutput expr with
      | none => simpa [bind, Option.bind] using hNotAbsorbed
      | some rId =>
        simp only [bind, Option.bind]
        by_cases hrId : rId < steps.size
        · rw [Array.getElem?_eq_getElem hrId]
          dsimp only
          cases hTry : tryAbsorbReduce steps counts isOutput rId expr steps[rId].op with
          | none => exact hNotAbsorbed
          | some fused =>
            exact tryAbsorbReduce_sound henv counts isOutput hStrides hExprWF heval hrId
              (findAbsorbableReduce_some hFind) hTry
        · rw [Array.getElem?_eq_none (Nat.le_of_not_lt hrId)]
          exact hNotAbsorbed
    | reduce body operator axis inStrides axisDim innerStride epi =>
      rename_i inShape
      obtain ⟨hBodyWF, hEpiWF, hInStrides, hAxisDim, hInnerStride⟩ := hstepWF.op_wf
      let fusedBody := inlineExpr steps counts isOutput none body
      let fusedEpi := inlineExpr steps counts isOutput none epi
      have hFusedBodyWF : ExprWF shapes false fusedBody :=
        inlineExpr_wf henv.wf counts isOutput (fun h => h) none trivial body hBodyWF
      have hFusedEpiWF : ExprWF shapes true fusedEpi :=
        inlineExpr_wf henv.wf counts isOutput (fun h => h) none trivial epi hEpiWF
      refine ⟨rfl, ⟨rfl, hFusedBodyWF, hFusedEpiWF, hInStrides, hAxisDim, hInnerStride⟩, ?_⟩
      have hCB1 : checkBuffers bufs body.loadBuffers = .ok () :=
        checkBuffers_ok _ _ fun x hx => hBufsSz ▸ loadBuffers_lt_of_exprWF hBodyWF x hx
      have hCE1 : checkBuffers bufs epi.loadBuffers = .ok () :=
        checkBuffers_ok _ _ fun x hx => hBufsSz ▸ loadBuffers_lt_of_exprWF hEpiWF x hx
      have hCB2 : checkBuffers bufs fusedBody.loadBuffers = .ok () :=
        checkBuffers_ok _ _ fun x hx => hBufsSz ▸ loadBuffers_lt_of_exprWF hFusedBodyWF x hx
      have hCE2 : checkBuffers bufs fusedEpi.loadBuffers = .ok () :=
        checkBuffers_ok _ _ fun x hx => hBufsSz ▸ loadBuffers_lt_of_exprWF hFusedEpiWF x hx
      simp only [evalStepOne, evalStepOp, evalReduce, hCB1, hCE1, bind, Except.bind] at heval
      simp only [fuseStepOp, mkStep, evalStepOne, evalStepOp, evalReduce, bind, Except.bind]
      rw [hCB2]
      dsimp only
      rw [hCE2]
      dsimp only
      by_cases hOutZero : (inShape.eraseAxis axis).numel = 0
      · have hNZero : numel = 0 := by omega
        simp only [hNZero, ↓reduceDIte, pure, Except.pure, Except.ok.injEq] at heval
        simp only [hOutZero, ↓reduceDIte, pure, Except.pure, Except.ok.injEq]
        rw [← heval]
      · have hOutPos : 0 < (inShape.eraseAxis axis).numel := by omega
        have hNNe : numel ≠ 0 := by omega
        simp only [hNNe, ↓reduceDIte] at heval
        simp only [hOutZero, ↓reduceDIte]
        by_cases hAz : axisDim = 0
        · simp only [hAz, ↓reduceDIte] at heval ⊢
          cases hEmpty : (emptyReduction (DType := DType) operator) with
          | error e => simp [hEmpty] at heval
          | ok acc =>
            simp only [hEmpty, pure, Except.pure, Except.ok.injEq] at heval ⊢
            rw [← heval]; congr 1
            refine vector_cast_ofFn_ext _ _ _ _ fun flat hflat => ?_
            dsimp only
            rw [evalExpr_contig_eq rawBufs fusedEpi hOutPos _ rfl flat acc,
                evalExpr_contig_eq rawBufs epi hOutPos strides hStrides flat acc]
            exact inlineExpr_eval henv counts isOutput (fun h => h) none hOutPos flat hflat acc
              trivial epi hEpiWF (fun _ _ h => nomatch h)
        · have hInPos : 0 < inShape.numel := by
            have hmul := numel_eraseAxis_mul inShape axis
            have hdimPos : 0 < inShape[axis] := by omega
            have := Nat.mul_pos hOutPos hdimPos
            omega
          simp only [hAz, ↓reduceDIte, hInPos, pure, Except.pure, Except.ok.injEq] at heval ⊢
          rw [← heval]; congr 1
          refine vector_cast_ofFn_ext _ _ _ _ fun flat hflat => ?_
          dsimp only
          rw [evalExpr_contig_eq rawBufs fusedEpi hOutPos _ rfl flat,
              evalExpr_contig_eq rawBufs epi hOutPos strides hStrides flat]
          have hBodyEq : ∀ (r : Nat), r < axisDim →
              (let inFlat := (flat / innerStride * axisDim + r) * innerStride + flat % innerStride
               let coord? := if fusedBody.allContiguous then none
                 else some (decodeIndex inShape hInPos inStrides inFlat)
               evalExpr rawBufs fusedBody inFlat coord? Datatype.zero) =
              (let inFlat := (flat / innerStride * axisDim + r) * innerStride + flat % innerStride
               let coord? := if body.allContiguous then none
                 else some (decodeIndex inShape hInPos inStrides inFlat)
               evalExpr rawBufs body inFlat coord? Datatype.zero) := by
            intro r hr
            dsimp only
            rw [evalExpr_contig_eq rawBufs fusedBody hInPos inStrides hInStrides _ Datatype.zero,
                evalExpr_contig_eq rawBufs body hInPos inStrides hInStrides _ Datatype.zero]
            have hInLt : (flat / innerStride * axisDim + r) * innerStride + flat % innerStride <
                inShape.numel := by
              rw [hAxisDim, hInnerStride]
              exact reduce_inFlat_lt inShape axis hInPos flat hflat r (by omega)
            exact inlineExpr_eval henv counts isOutput (fun h => h) none hInPos _ hInLt
              Datatype.zero trivial body hBodyWF (fun _ _ h => nomatch h)
          have hAccEq :
              Fin.foldl (axisDim - 1)
                (fun a r => evalReduceOp operator a
                  (let inFlat := (flat / innerStride * axisDim + (r.val + 1)) * innerStride +
                      flat % innerStride
                   let coord? := if fusedBody.allContiguous then none
                     else some (decodeIndex inShape hInPos inStrides inFlat)
                   evalExpr rawBufs fusedBody inFlat coord? Datatype.zero))
                (let inFlat := (flat / innerStride * axisDim + 0) * innerStride +
                    flat % innerStride
                 let coord? := if fusedBody.allContiguous then none
                   else some (decodeIndex inShape hInPos inStrides inFlat)
                 evalExpr rawBufs fusedBody inFlat coord? Datatype.zero) =
              Fin.foldl (axisDim - 1)
                (fun a r => evalReduceOp operator a
                  (let inFlat := (flat / innerStride * axisDim + (r.val + 1)) * innerStride +
                      flat % innerStride
                   let coord? := if body.allContiguous then none
                     else some (decodeIndex inShape hInPos inStrides inFlat)
                   evalExpr rawBufs body inFlat coord? Datatype.zero))
                (let inFlat := (flat / innerStride * axisDim + 0) * innerStride +
                    flat % innerStride
                 let coord? := if body.allContiguous then none
                   else some (decodeIndex inShape hInPos inStrides inFlat)
                 evalExpr rawBufs body inFlat coord? Datatype.zero) := by
            have hFoldEq : ∀ (n : Nat) (i1 i2 : DType) (f1 f2 : DType → Fin n → DType),
                i1 = i2 → (∀ a j, f1 a j = f2 a j) → Fin.foldl n f1 i1 = Fin.foldl n f2 i2 := by
              intro n i1 i2 f1 f2 hi hf; subst hi
              have : f1 = f2 := funext fun a => funext fun j => hf a j; rw [this]
            apply hFoldEq
            · exact hBodyEq 0 (by omega)
            · intro a j; rw [hBodyEq (j.val + 1) (by omega)]
          rw [hAccEq]
          exact inlineExpr_eval henv counts isOutput (fun h => h) none hOutPos flat hflat _
            trivial epi hEpiWF (fun _ _ h => nomatch h)

private theorem array_extract_push_le
    {α : Type}
    (a : Array α)
    (x : α)
    (b : Nat)
    (hb : b ≤ a.size)
  : (a.push x).extract 0 b = a.extract 0 b := by
  apply Array.ext
  · simp; omega
  · intro i hi1 hi2
    simp only [Array.getElem_extract, Nat.zero_add]
    have hia : i < a.size := by simp at hi2; omega
    exact Array.getElem_push_lt hia

private theorem array_extract_self
    {α : Type}
    (a : Array α)
  : a.extract 0 a.size = a := by
  apply Array.ext
  · simp
  · intro i hi1 hi2; simp

private theorem stepEnv_push
    {DType : Type}
    [Datatype DType]
    {I : (Shape → Type) → Type}
    [PyTree I]
    {inputs : I (Value DType)}
    {steps : Array (Step (PyTree.Pos I) DType)}
    {bufs : Buffers DType}
    (henv : StepEnv inputs steps bufs)
    (step : Step (PyTree.Pos I) DType)
    (hstepWF : StepWF (steps.map (·.shape)) step)
    (val : (s : Shape) × Value DType s)
    (heval : evalStepOne inputs bufs step = .ok val)
  : StepEnv inputs (steps.push step) (bufs.push val) := by
  have hvalShape : val.1 = step.shape := by
    unfold evalStepOne at heval
    cases h : evalStepOp inputs bufs step.op step.numel step.numel_eq step.strides with
    | error e => simp [h, bind, Except.bind] at heval
    | ok v =>
      simp only [h, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at heval
      rw [← heval]
  refine ⟨by simp [henv.size_eq], ?_, ?_, ?_⟩
  · intro b hb
    by_cases hlt : b < steps.size
    · rw [Array.getElem_push_lt hlt, Array.getElem_push_lt (henv.size_eq ▸ hlt)]
      exact henv.shape_eq b hlt
    · have heq : b = steps.size := by simp at hb; omega
      subst heq
      have h1 : (bufs.push val)[steps.size]'(by simp [henv.size_eq]) =
          (bufs.push val)[bufs.size]'(by simp) := by congr 1; exact henv.size_eq.symm
      rw [h1, Array.getElem_push_eq, Array.getElem_push_eq]
      exact hvalShape
  · intro b hb
    by_cases hlt : b < steps.size
    · rw [Array.getElem_push_lt hlt, array_extract_push_le steps step b (Nat.le_of_lt hlt)]
      exact henv.wf b hlt
    · have heq : b = steps.size := by simp at hb; omega
      subst heq
      rw [Array.getElem_push_eq, array_extract_push_le steps step steps.size (Nat.le_refl _),
          array_extract_self]
      exact hstepWF
  · intro b hb
    by_cases hlt : b < steps.size
    · rw [Array.getElem_push_lt hlt, Array.getElem_push_lt (henv.size_eq ▸ hlt),
          array_extract_push_le bufs val b (by rw [henv.size_eq]; omega)]
      exact henv.eval_eq b hlt
    · have heq : b = steps.size := by simp at hb; omega
      subst heq
      have h1 : (bufs.push val)[steps.size]'(by simp [henv.size_eq]) =
          (bufs.push val)[bufs.size]'(by simp) := by congr 1; exact henv.size_eq.symm
      rw [h1, Array.getElem_push_eq, Array.getElem_push_eq,
          array_extract_push_le bufs val steps.size (by rw [henv.size_eq]; exact Nat.le_refl _),
          ← henv.size_eq, array_extract_self]
      exact heval

private theorem evalSteps_eq_foldlM
    {DType : Type}
    [Datatype DType]
    {I : (Shape → Type) → Type}
    [PyTree I]
    (steps : Array (Step (PyTree.Pos I) DType))
    (inputs : I (Value DType))
  : evalSteps steps inputs =
    steps.toList.foldlM (init := #[]) (fun bufs step => do
      let val ← evalStepOne inputs bufs step
      pure (bufs.push val)) := by
  unfold evalSteps
  rw [← Array.foldlM_toList]
  congr 1
  funext bufs step
  unfold evalStepOne
  cases evalStepOp inputs bufs step.op step.numel step.numel_eq step.strides <;>
    simp [bind, Except.bind, pure, Except.pure]

private theorem fuseSteps_sound
    {DType : Type}
    [Datatype DType]
    {I : (Shape → Type) → Type}
    [PyTree I]
    (steps : Array (Step (PyTree.Pos I) DType))
    (hStepsWF : ∀ (i : Nat) (hi : i < steps.size),
      StepWF ((steps.extract 0 i).map (·.shape)) steps[i])
    (counts : Array Nat)
    (isOutput : Array Bool)
    (inputs : I (Value DType))
    {bufs : Buffers DType}
    (hok : evalSteps steps inputs = .ok bufs)
  : let fused := fuseSteps steps counts isOutput
    fused.size = steps.size ∧
    fused.map (·.shape) = steps.map (·.shape) ∧
    StepEnv inputs fused bufs ∧
    evalSteps fused inputs = .ok bufs := by
  let stepFn : Buffers DType → Step (PyTree.Pos I) DType → Except String (Buffers DType) :=
    fun b s => do let val ← evalStepOne inputs b s; pure (b.push val)
  have hgen : ∀ (k : Nat) (l : List (Step (PyTree.Pos I) DType))
      (fusedAcc : Array (Step (PyTree.Pos I) DType)) (bufsAcc : Buffers DType)
      (hlen : k + l.length = steps.size),
      (∀ (i : Nat) (hi : i < l.length), l[i] = steps[k + i]'(by omega)) →
      fusedAcc.size = k →
      fusedAcc.map (·.shape) = (steps.extract 0 k).map (·.shape) →
      StepEnv inputs fusedAcc bufsAcc →
      evalSteps fusedAcc inputs = .ok bufsAcc →
      l.foldlM (init := bufsAcc) stepFn = .ok bufs →
      let fusedEnd := l.foldl (init := fusedAcc) fun acc s =>
        acc.push (fuseStepOp acc counts isOutput s.op)
      fusedEnd.size = steps.size ∧
      fusedEnd.map (·.shape) = steps.map (·.shape) ∧
      StepEnv inputs fusedEnd bufs ∧
      evalSteps fusedEnd inputs = .ok bufs := by
    intro k l
    induction l generalizing k with
    | nil =>
      intro fusedAcc bufsAcc hlen _ hsz hsh henv hEvalF hEvalO
      have hk : k = steps.size := by simp at hlen; exact hlen
      subst hk
      simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at hEvalO
      subst hEvalO
      rw [array_extract_self] at hsh
      exact ⟨hsz, hsh, henv, hEvalF⟩
    | cons hd tl ih =>
      intro fusedAcc bufsAcc hlen hget hsz hsh henv hEvalF hEvalO
      have hk : k < steps.size := by simp at hlen; omega
      have hhd : hd = steps[k] := by
        have h0 := hget 0 (by simp)
        simpa [List.getElem_cons_zero] using h0
      simp only [List.foldlM_cons, stepFn, bind, Except.bind] at hEvalO
      cases hOne : evalStepOne inputs bufsAcc hd with
      | error e => simp [hOne] at hEvalO
      | ok val =>
        simp only [hOne, pure, Except.pure] at hEvalO
        have hWFhd : StepWF (fusedAcc.map (·.shape)) hd := by
          rw [hsh, hhd]; exact hStepsWF k hk
        obtain ⟨hFShape, hFWF, hFEval⟩ :=
          fuseStepOp_sound henv counts isOutput hd hWFhd hOne
        let fusedStep := fuseStepOp fusedAcc counts isOutput hd.op
        have hNextSh : (fusedAcc.push fusedStep).map (·.shape) =
            (steps.extract 0 (k + 1)).map (·.shape) := by
          apply Array.ext
          · simp [hsz]; omega
          · intro i hi1 hi2
            simp only [Array.getElem_map, Array.getElem_extract, Nat.zero_add]
            by_cases hlt : i < k
            · have hiA : i < fusedAcc.size := by omega
              rw [Array.getElem_push_lt hiA]
              have hEqI := congrArg (fun a => a[i]?) hsh
              have h1 : i < (fusedAcc.map (·.shape)).size := by simp [hiA]
              have h2 : i < ((steps.extract 0 k).map (·.shape)).size := by simp; omega
              rw [Array.getElem?_eq_getElem h1, Array.getElem?_eq_getElem h2] at hEqI
              injection hEqI with hEqI'
              simpa [Array.getElem_map, Array.getElem_extract] using hEqI'
            · have heq : i = k := by simp [hsz] at hi1; omega
              subst heq
              have h1 : (fusedAcc.push fusedStep)[i]'(by simp [hsz]) =
                  (fusedAcc.push fusedStep)[fusedAcc.size]'(by simp) := by
                congr 1; exact hsz.symm
              rw [h1, Array.getElem_push_eq, hFShape, hhd]
        have hNextEvalF : evalSteps (fusedAcc.push fusedStep) inputs = .ok (bufsAcc.push val) := by
          rw [evalSteps_eq_foldlM] at hEvalF ⊢
          rw [Array.toList_push, List.foldlM_append, hEvalF]
          simp [fusedStep, bind, Except.bind, pure, Except.pure, hFEval]
        simp only [List.foldl_cons]
        apply ih (k + 1) (fusedAcc.push fusedStep) (bufsAcc.push val) (by simp at hlen; omega)
          (fun i hi => by
            have := hget (i + 1) (by simp; omega)
            simpa [Nat.add_assoc, Nat.add_comm 1 i] using this)
          (by simp [hsz]) hNextSh
          (stepEnv_push henv fusedStep hFWF val hFEval)
          hNextEvalF hEvalO
  have hInitEnv : StepEnv inputs (#[] : Array (Step (PyTree.Pos I) DType)) (#[] : Buffers DType) :=
    ⟨rfl, fun _ hb => absurd hb (Nat.not_lt_zero _),
     fun _ hb => absurd hb (Nat.not_lt_zero _),
     fun _ hb => absurd hb (Nat.not_lt_zero _)⟩
  have hInitEval : evalSteps (#[] : Array (Step (PyTree.Pos I) DType)) inputs = .ok #[] := by
    rw [evalSteps_eq_foldlM]; rfl
  have hInitSh : (#[] : Array (Step (PyTree.Pos I) DType)).map (·.shape) =
      (steps.extract 0 0).map (·.shape) := by simp
  rw [evalSteps_eq_foldlM] at hok
  unfold fuseSteps
  rw [← Array.foldl_toList]
  exact hgen 0 steps.toList #[] #[] (by simp)
    (fun i hi => by simp [Array.getElem_toList])
    rfl hInitSh hInitEnv hInitEval hok

--
-- Layer 5: Dead-code elimination (`demandSteps`, `compactProgram`) and `Program.fuse_sound`
--

private theorem array_set!_size {α : Type} (a : Array α) (i : Nat) (v : α) :
    (a.set! i v).size = a.size := by
  simp [Array.set!]

private theorem array_set!_getElem!_self
    (a : Array Bool)
    (i : Nat)
    (hi : i < a.size)
  : (a.set! i true)[i]! = true := by
  have hlt : i < (a.set! i true).size := by rw [array_set!_size]; exact hi
  rw [array_getElem!_eq _ i hlt]
  simp [Array.set!, Array.setIfInBounds, hi]

private theorem array_set!_getElem!_ne
    (a : Array Bool)
    (i j : Nat)
    (hne : j ≠ i)
  : (a.set! i true)[j]! = a[j]! := by
  by_cases hj : j < a.size
  · have hj' : j < (a.set! i true).size := by rw [array_set!_size]; exact hj
    rw [array_getElem!_eq _ j hj', array_getElem!_eq a j hj]
    by_cases hi : i < a.size
    · simp only [Array.set!, Array.setIfInBounds, hi, ↓reduceDIte]
      exact Array.getElem_set_ne hi hj (Ne.symm hne)
    · simp [Array.set!, Array.setIfInBounds, hi]
  · have hj' : ¬(j < (a.set! i true).size) := by rw [array_set!_size]; exact hj
    rw [getElem!_neg _ j hj', getElem!_neg a j hj]

private theorem array_set!_mono
    (a : Array Bool)
    (i j : Nat)
    (hj : a[j]! = true)
  : (a.set! i true)[j]! = true := by
  by_cases heq : j = i
  · subst heq
    by_cases hi : j < a.size
    · exact array_set!_getElem!_self a j hi
    · rw [getElem!_neg a j hi] at hj; exact Bool.noConfusion hj
  · rw [array_set!_getElem!_ne a i j heq]; exact hj

private theorem markList_props
    (bs : List BufferId)
    (a : Array Bool)
  : let res := bs.foldl (init := a) fun m b => m.set! b true
    res.size = a.size ∧
    (∀ (j : Nat), a[j]! = true → res[j]! = true) ∧
    (∀ b ∈ bs, b < a.size → res[b]! = true) ∧
    (∀ (j : Nat), (∀ b ∈ bs, b ≠ j) → res[j]! = a[j]!) := by
  induction bs generalizing a with
  | nil => exact ⟨rfl, fun _ h => h, fun _ hm => by simp at hm, fun _ _ => rfl⟩
  | cons x xs ih =>
    simp only [List.foldl_cons]
    obtain ⟨hsz, hmono, hmem, hne⟩ := ih (a.set! x true)
    refine ⟨by rw [hsz, array_set!_size],
      fun j hj => hmono j (array_set!_mono a x j hj),
      fun b hb hblt => ?_,
      fun j hj => ?_⟩
    · simp only [List.mem_cons] at hb
      rcases hb with rfl | htl
      · exact hmono b (array_set!_getElem!_self a b hblt)
      · exact hmem b htl (by rw [array_set!_size]; exact hblt)
    · rw [hne j (fun b hb => hj b (List.mem_cons_of_mem x hb)),
          array_set!_getElem!_ne a x j (Ne.symm (hj x (List.mem_cons_self ..)))]

private theorem mem_loadBuffers_of_mem
    {DType : Type}
    {shape : Shape}
    (expr : Expr DType shape)
    {v : View shape}
    (hmem : ScalarOp.load v ∈ expr.toList)
  : v.buffer ∈ expr.loadBuffers.toList := by
  unfold Expr.loadBuffers
  rw [← Array.foldl_toList]
  have hgen : ∀ (l : List (ScalarOp DType shape)) (acc : Array BufferId),
      (v.buffer ∈ acc.toList ∨ ScalarOp.load v ∈ l) →
      v.buffer ∈ (l.foldl (init := acc) fun acc inst =>
        match inst with
        | .load view => if acc.contains view.buffer then acc else acc.push view.buffer
        | _ => acc).toList := by
    intro l
    induction l with
    | nil =>
      intro acc h
      rcases h with h1 | h2
      · exact h1
      · cases h2
    | cons x xs ih =>
      intro acc h
      simp only [List.foldl_cons]
      apply ih
      have hpres : ∀ (inst : ScalarOp DType shape), v.buffer ∈ acc.toList →
          v.buffer ∈ (match inst with
            | .load view => if acc.contains view.buffer then acc else acc.push view.buffer
            | _ => acc).toList := by
        intro inst hm
        cases inst with
        | load view =>
          dsimp only
          split
          · exact hm
          · simp [hm]
        | const _ => exact hm
        | reduced => exact hm
        | op _ _ => exact hm
      rcases h with h1 | h2
      · exact Or.inl (hpres x h1)
      · simp only [List.mem_cons] at h2
        rcases h2 with rfl | htl
        · left
          dsimp only
          cases hc : acc.contains v.buffer with
          | true =>
            simp only [↓reduceIte]
            exact Array.mem_toList_iff.mpr (Array.contains_iff_mem.mp hc)
          | false =>
            simp only [Bool.false_eq_true, ↓reduceIte, Array.toList_push, List.mem_append,
              List.mem_singleton]
            exact Or.inr trivial
        · exact Or.inr htl
  exact hgen expr.toList #[] (Or.inr hmem)

private theorem reduce_loadBuffers_mem
    {In : Shape → Type}
    {DType : Type}
    {inputShape : Shape}
    (body : Expr DType inputShape)
    (op : ReduceOp)
    (axis : Fin inputShape.size)
    (inStrides : Vector Nat inputShape.size)
    (axisDim innerStride : Nat)
    (epi : Expr DType (inputShape.eraseAxis axis))
  : let ids :=
      (LowerOp.reduce (In := In) body op axis inStrides axisDim innerStride epi).loadBuffers
    (∀ b ∈ body.loadBuffers.toList, b ∈ ids.toList) ∧
    (∀ b ∈ epi.loadBuffers.toList, b ∈ ids.toList) ∧
    (∀ b ∈ ids.toList, b ∈ body.loadBuffers.toList ∨ b ∈ epi.loadBuffers.toList) := by
  dsimp only [LowerOp.loadBuffers]
  rw [← Array.foldl_toList]
  have hgen : ∀ (l : List BufferId) (acc : Array BufferId),
      let res := l.foldl (init := acc) fun acc b => if acc.contains b then acc else acc.push b
      (∀ b ∈ acc.toList, b ∈ res.toList) ∧
      (∀ b ∈ l, b ∈ res.toList) ∧
      (∀ b ∈ res.toList, b ∈ acc.toList ∨ b ∈ l) := by
    intro l
    induction l with
    | nil =>
      intro acc
      exact ⟨fun _ h => h, fun _ h => by simp at h, fun _ h => Or.inl h⟩
    | cons x xs ih =>
      intro acc
      simp only [List.foldl_cons]
      let acc' := if acc.contains x then acc else acc.push x
      obtain ⟨h1, h2, h3⟩ := ih acc'
      have hxIn : x ∈ acc'.toList := by
        dsimp only [acc']
        cases hc : acc.contains x with
        | true =>
          simp only [↓reduceIte]
          exact Array.mem_toList_iff.mpr (Array.contains_iff_mem.mp hc)
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte, Array.toList_push, List.mem_append,
            List.mem_singleton]
          exact Or.inr trivial
      have hsub : ∀ b ∈ acc.toList, b ∈ acc'.toList := by
        intro b hb
        dsimp only [acc']
        split
        · exact hb
        · simp [hb]
      refine ⟨fun b hb => h1 b (hsub b hb), fun b hb => ?_, fun b hb => ?_⟩
      · simp only [List.mem_cons] at hb
        rcases hb with rfl | htl
        · exact h1 b hxIn
        · exact h2 b htl
      · rcases h3 b hb with hA | hT
        · dsimp only [acc'] at hA
          split at hA
          · exact Or.inl hA
          · simp only [Array.toList_push, List.mem_append, List.mem_singleton] at hA
            rcases hA with hOld | rfl
            · exact Or.inl hOld
            · exact Or.inr (List.mem_cons_self ..)
        · exact Or.inr (List.mem_cons_of_mem x hT)
  exact hgen epi.loadBuffers.toList body.loadBuffers

private theorem lowerOp_loadBuffers_lt
    {In : Shape → Type}
    {DType : Type}
    {shapes : Array Shape}
    {shape : Shape}
    {op : LowerOp In DType shape}
    (hwf : LowerOpWF shapes op)
  : ∀ b ∈ op.loadBuffers.toList, b < shapes.size := by
  cases op with
  | input _ => simp [LowerOp.loadBuffers]
  | literal _ => simp [LowerOp.loadBuffers]
  | elementwise expr => exact loadBuffers_lt_of_exprWF hwf
  | reduce body operator axis inStrides axisDim innerStride epi =>
    obtain ⟨hBodyWF, hEpiWF, _, _, _⟩ := hwf
    have hmem := (reduce_loadBuffers_mem (In := In) body operator axis inStrides axisDim
      innerStride epi).2.2
    intro b hb
    rcases hmem b hb with hB | hE
    · exact loadBuffers_lt_of_exprWF hBodyWF b hB
    · exact loadBuffers_lt_of_exprWF hEpiWF b hE

private theorem demandSteps_spec
    {In : Shape → Type}
    {DType : Type}
    (steps : Array (Step In DType))
    (hStepsWF : ∀ (i : Nat) (hi : i < steps.size),
      StepWF ((steps.extract 0 i).map (·.shape)) steps[i])
    (roots : List BufferId)
  : let d := demandSteps steps roots
    d.size = steps.size ∧
    (∀ b ∈ roots, b < steps.size → d[b]! = true) ∧
    (∀ (i : Nat) (hi : i < steps.size), d[i]! = true →
      ∀ b ∈ steps[i].op.loadBuffers.toList, d[b]! = true) := by
  unfold demandSteps
  dsimp only
  let init := roots.foldl (init := Array.replicate steps.size false) fun m b => m.set! b true
  have hInitProps := markList_props roots (Array.replicate steps.size false)
  have hInitSz : init.size = steps.size := by simpa [init] using hInitProps.1
  have hInitRoot : ∀ b ∈ roots, b < steps.size → init[b]! = true := by
    intro b hb hlt
    exact hInitProps.2.2.1 b hb (by simpa using hlt)
  rw [← Array.foldr_toList]
  have hzip : (steps.zipIdx).toList = steps.toList.zipIdx := by simp
  rw [hzip]
  have hgen : ∀ (k : Nat) (l : List (Step In DType × Nat))
      (hlen : k + l.length = steps.size),
      (∀ (i : Nat) (hi : i < l.length), l[i] = (steps[k + i]'(by omega), k + i)) →
      let res := l.foldr (init := init) fun p marked =>
        if marked[p.2]! then p.1.op.loadBuffers.foldl (fun m b => m.set! b true) marked else marked
      res.size = steps.size ∧
      (∀ (j : Nat), init[j]! = true → res[j]! = true) ∧
      (∀ (i : Nat) (hi : i < steps.size), k ≤ i → res[i]! = true →
        ∀ b ∈ steps[i].op.loadBuffers.toList, res[b]! = true) := by
    intro k l
    induction l generalizing k with
    | nil =>
      intro hlen _
      have hk : k = steps.size := by simp at hlen; exact hlen
      exact ⟨hInitSz, fun _ h => h, fun i hi hge => by omega⟩
    | cons hd tl ih =>
      intro hlen hget
      have hk : k < steps.size := by simp at hlen; omega
      have hhd : hd = (steps[k], k) := by
        have h0 := hget 0 (by simp)
        simpa [List.getElem_cons_zero] using h0
      rw [hhd]
      simp only [List.foldr_cons]
      obtain ⟨hsz, hmono, hclose⟩ := ih (k + 1) (by simp at hlen; omega) (fun i hi => by
        have := hget (i + 1) (by simp; omega)
        simpa [Nat.add_assoc, Nat.add_comm 1 i] using this)
      let prev := tl.foldr (init := init) fun p marked =>
        if marked[p.2]! then p.1.op.loadBuffers.foldl (fun m b => m.set! b true) marked else marked
      have hLoadLt : ∀ b ∈ steps[k].op.loadBuffers.toList, b < k := by
        intro b hb
        have hlt := lowerOp_loadBuffers_lt (hStepsWF k hk).op_wf b hb
        simp only [Array.size_map, Array.size_extract, Nat.sub_zero] at hlt
        exact Nat.lt_of_lt_of_le hlt (Nat.min_le_left k steps.size)
      cases hmk : prev[k]! with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        refine ⟨hsz, hmono, fun i hi hge hdi b hb => ?_⟩
        by_cases heq : i = k
        · subst heq; rw [hmk] at hdi; exact Bool.noConfusion hdi
        · exact hclose i hi (by omega) hdi b hb
      | true =>
        simp only [↓reduceIte]
        rw [← Array.foldl_toList]
        obtain ⟨hsz', hmono', hmem', hne'⟩ := markList_props steps[k].op.loadBuffers.toList prev
        refine ⟨by rw [hsz', hsz], fun j hj => hmono' j (hmono j hj), fun i hi hge hdi b hb => ?_⟩
        by_cases heq : i = k
        · subst heq
          exact hmem' b hb (by rw [hsz]; exact Nat.lt_trans (hLoadLt b hb) hk)
        · have hgt : k + 1 ≤ i := by omega
          have hNoTouch : ∀ x ∈ steps[k].op.loadBuffers.toList, x ≠ i := fun x hx =>
            Nat.ne_of_lt (Nat.lt_of_lt_of_le (hLoadLt x hx) (Nat.le_of_lt hgt))
          have hprevI : prev[i]! = true := by rw [← hne' i hNoTouch]; exact hdi
          exact hmono' b (hclose i hi hgt hprevI b hb)
  obtain ⟨hsz, hmono, hclose⟩ := hgen 0 steps.toList.zipIdx (by simp)
    (fun i hi => by simp [List.getElem_zipIdx, Array.getElem_toList])
  exact ⟨hsz, fun b hb hlt => hmono b (hInitRoot b hb hlt),
    fun i hi => hclose i hi (Nat.zero_le _)⟩

private theorem allContiguous_remapBuffer
    {DType : Type}
    {shape : Shape}
    (expr : Expr DType shape)
    (f : BufferId → BufferId)
  : Expr.allContiguous (expr.map (·.remapBuffer f)) = expr.allContiguous := by
  unfold Expr.allContiguous
  rw [Bool.eq_iff_iff, Array.all_eq_true, Array.all_eq_true]
  constructor
  · intro h i hi
    have h1 := h i (by simpa using hi)
    simp only [Array.getElem_map] at h1
    cases hcase : expr[i]'hi with
    | load v => simp [hcase, ScalarOp.remapBuffer, View.remapBuffer] at h1 ⊢; exact h1
    | const _ => rfl
    | reduced => rfl
    | op _ _ => rfl
  · intro h i hi
    have hi' : i < expr.size := by simpa using hi
    have h1 := h i hi'
    simp only [Array.getElem_map]
    cases hcase : expr[i]'hi' with
    | load v => simp [hcase, ScalarOp.remapBuffer, View.remapBuffer] at h1 ⊢; exact h1
    | const _ => simp [ScalarOp.remapBuffer]
    | reduced => simp [ScalarOp.remapBuffer]
    | op _ _ => simp [ScalarOp.remapBuffer]

private theorem evalExprLocals_remapBuffer
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (rawBufs1 rawBufs2 : Array (Array DType))
    (f : BufferId → BufferId)
    (expr : Expr DType shape)
    (hbuf : ∀ (v : View shape), ScalarOp.load v ∈ expr.toList →
      rawBufs2[f v.buffer]! = rawBufs1[v.buffer]!)
    (flat : Nat)
    (coord? : Option (Index shape))
    (r : DType)
  : evalExprLocals rawBufs2 (expr.map (·.remapBuffer f)) flat coord? r =
    evalExprLocals rawBufs1 expr flat coord? r := by
  unfold evalExprLocals
  rw [← Array.foldl_toList, ← Array.foldl_toList, Array.toList_map]
  have hgen : ∀ (l : List (ScalarOp DType shape)) (acc : Array DType),
      (∀ v, ScalarOp.load v ∈ l → rawBufs2[f v.buffer]! = rawBufs1[v.buffer]!) →
      (l.map (·.remapBuffer f)).foldl (init := acc)
        (fun locals inst => locals.push (evalScalarOp rawBufs2 flat coord? r locals inst)) =
      l.foldl (init := acc)
        (fun locals inst => locals.push (evalScalarOp rawBufs1 flat coord? r locals inst)) := by
    intro l
    induction l with
    | nil => intro _ _; rfl
    | cons x xs ih =>
      intro acc hx
      simp only [List.map_cons, List.foldl_cons]
      have hstep : evalScalarOp rawBufs2 flat coord? r acc (x.remapBuffer f) =
          evalScalarOp rawBufs1 flat coord? r acc x := by
        cases x with
        | load v =>
          have hv := hx v (List.mem_cons_self ..)
          simp [ScalarOp.remapBuffer, View.remapBuffer, evalScalarOp, hv]
        | const _ => rfl
        | reduced => rfl
        | op _ _ => rfl
      rw [hstep]
      exact ih _ (fun v hm => hx v (List.mem_cons_of_mem x hm))
  exact hgen expr.toList #[] hbuf

private theorem loadBuffers_remapBuffer_mem
    {DType : Type}
    {shape : Shape}
    (expr : Expr DType shape)
    (f : BufferId → BufferId)
  : ∀ b' ∈ (Expr.loadBuffers (expr.map (·.remapBuffer f))).toList,
      ∃ b ∈ expr.loadBuffers.toList, b' = f b := by
  intro b' hb'
  have hLoadMem : ∀ (e : Expr DType shape) (x : BufferId),
      x ∈ e.loadBuffers.toList → ∃ v : View shape, ScalarOp.load v ∈ e.toList ∧ v.buffer = x := by
    intro e x hx
    unfold Expr.loadBuffers at hx
    rw [← Array.foldl_toList] at hx
    have hgen : ∀ (l : List (ScalarOp DType shape)) (acc : Array BufferId),
        x ∈ (l.foldl (init := acc) fun acc inst =>
          match inst with
          | .load view => if acc.contains view.buffer then acc else acc.push view.buffer
          | _ => acc).toList →
        x ∈ acc.toList ∨ ∃ v : View shape, ScalarOp.load v ∈ l ∧ v.buffer = x := by
      intro l
      induction l with
      | nil => intro acc h; exact Or.inl h
      | cons inst tl ih =>
        intro acc h
        simp only [List.foldl_cons] at h
        rcases ih _ h with hAcc | ⟨v, hmem, hbuf⟩
        · cases inst with
          | load view =>
            dsimp only at hAcc
            split at hAcc
            · exact Or.inl hAcc
            · simp only [Array.toList_push, List.mem_append, List.mem_singleton] at hAcc
              rcases hAcc with hOld | rfl
              · exact Or.inl hOld
              · exact Or.inr ⟨view, List.mem_cons_self .., rfl⟩
          | const _ => exact Or.inl hAcc
          | reduced => exact Or.inl hAcc
          | op _ _ => exact Or.inl hAcc
        · exact Or.inr ⟨v, List.mem_cons_of_mem inst hmem, hbuf⟩
    rcases hgen e.toList #[] hx with hEmpty | hFound
    · simp at hEmpty
    · exact hFound
  obtain ⟨v', hv'Mem, hv'Buf⟩ := hLoadMem (expr.map (·.remapBuffer f)) b' hb'
  rw [Array.toList_map, List.mem_map] at hv'Mem
  obtain ⟨inst, hInstMem, hInstEq⟩ := hv'Mem
  cases inst with
  | load v =>
    simp only [ScalarOp.remapBuffer, ScalarOp.load.injEq] at hInstEq
    subst hInstEq
    exact ⟨v.buffer, mem_loadBuffers_of_mem expr hInstMem, hv'Buf.symm⟩
  | const _ => simp [ScalarOp.remapBuffer] at hInstEq
  | reduced => simp [ScalarOp.remapBuffer] at hInstEq
  | op _ _ => simp [ScalarOp.remapBuffer] at hInstEq

private theorem evalStepOne_remapBuffers
    {DType : Type}
    [Datatype DType]
    {I : (Shape → Type) → Type}
    [PyTree I]
    (inputs : I (Value DType))
    (bufs1 bufs2 : Buffers DType)
    (step : Step (PyTree.Pos I) DType)
    (f : BufferId → BufferId)
    (hbuf : ∀ b ∈ step.op.loadBuffers.toList,
      b < bufs1.size ∧ f b < bufs2.size ∧
      (bufs2.map (·.2.toArray))[f b]! = (bufs1.map (·.2.toArray))[b]!)
  : evalStepOne inputs bufs2 { step with op := step.op.remapBuffers f } =
    evalStepOne inputs bufs1 step := by
  cases step with
  | mk shape numel numel_eq strides op =>
    cases op with
    | input name => rfl
    | literal value => rfl
    | elementwise expr =>
      have hC1 : checkBuffers bufs1 expr.loadBuffers = .ok () :=
        checkBuffers_ok _ _ fun b hb => (hbuf b hb).1
      have hC2 : checkBuffers bufs2 (Expr.loadBuffers (expr.map (·.remapBuffer f))) = .ok () := by
        apply checkBuffers_ok
        intro b' hb'
        obtain ⟨b, hb, rfl⟩ := loadBuffers_remapBuffer_mem expr f b' hb'
        exact (hbuf b hb).2.1
      have hEval : ∀ fl c? rv,
          evalExpr (bufs2.map (·.2.toArray)) (expr.map (·.remapBuffer f)) fl c? rv =
          evalExpr (bufs1.map (·.2.toArray)) expr fl c? rv := fun fl c? rv => by
        unfold evalExpr
        rw [evalExprLocals_remapBuffer _ _ f expr
          (fun v hv => (hbuf v.buffer (mem_loadBuffers_of_mem expr hv)).2.2) fl c? rv]
      simp only [LowerOp.remapBuffers, evalStepOne, evalStepOp, evalElementwise,
        hC1, hC2, bind, Except.bind, allContiguous_remapBuffer, hEval]
    | reduce body operator axis inStrides axisDim innerStride epi =>
      have hMem := reduce_loadBuffers_mem (In := PyTree.Pos I) body operator axis inStrides
        axisDim innerStride epi
      have hCB1 : checkBuffers bufs1 body.loadBuffers = .ok () :=
        checkBuffers_ok _ _ fun b hb => (hbuf b (hMem.1 b hb)).1
      have hCE1 : checkBuffers bufs1 epi.loadBuffers = .ok () :=
        checkBuffers_ok _ _ fun b hb => (hbuf b (hMem.2.1 b hb)).1
      have hCB2 : checkBuffers bufs2 (Expr.loadBuffers (body.map (·.remapBuffer f))) = .ok () := by
        apply checkBuffers_ok
        intro b' hb'
        obtain ⟨b, hb, rfl⟩ := loadBuffers_remapBuffer_mem body f b' hb'
        exact (hbuf b (hMem.1 b hb)).2.1
      have hCE2 : checkBuffers bufs2 (Expr.loadBuffers (epi.map (·.remapBuffer f))) = .ok () := by
        apply checkBuffers_ok
        intro b' hb'
        obtain ⟨b, hb, rfl⟩ := loadBuffers_remapBuffer_mem epi f b' hb'
        exact (hbuf b (hMem.2.1 b hb)).2.1
      have hEvalB : ∀ fl c? rv,
          evalExpr (bufs2.map (·.2.toArray)) (body.map (·.remapBuffer f)) fl c? rv =
          evalExpr (bufs1.map (·.2.toArray)) body fl c? rv := fun fl c? rv => by
        unfold evalExpr
        rw [evalExprLocals_remapBuffer _ _ f body
          (fun v hv => (hbuf v.buffer (hMem.1 _ (mem_loadBuffers_of_mem body hv))).2.2) fl c? rv]
      have hEvalE : ∀ fl c? rv,
          evalExpr (bufs2.map (·.2.toArray)) (epi.map (·.remapBuffer f)) fl c? rv =
          evalExpr (bufs1.map (·.2.toArray)) epi fl c? rv := fun fl c? rv => by
        unfold evalExpr
        rw [evalExprLocals_remapBuffer _ _ f epi
          (fun v hv => (hbuf v.buffer (hMem.2.1 _ (mem_loadBuffers_of_mem epi hv))).2.2) fl c? rv]
      simp only [LowerOp.remapBuffers, evalStepOne, evalStepOp, evalReduce,
        hCB1, hCE1, hCB2, hCE2, bind, Except.bind, allContiguous_remapBuffer, hEvalB, hEvalE]

class LawfulPyTree (P : (Shape → Type) → Type) [PyTree P] : Prop where
  get_generate : ∀ {F : Shape → Type}
    (leaf : (shape : Shape) → PyTree.Pos P shape → F shape)
    (shape : Shape) (pos : PyTree.Pos P shape),
    PyTree.get (PyTree.generate leaf) pos = leaf shape pos
  mem_toList : ∀ {F : Shape → Type} {α : Type}
    (f : (shape : Shape) → F shape → α) (a : P F)
    (shape : Shape) (pos : PyTree.Pos P shape),
    f shape (PyTree.get a pos) ∈ PyTree.toList f a

private theorem readOutput_remapBuffer
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (bufs cBufs : Buffers DType)
    (f : BufferId → BufferId)
    (v : View shape)
    (hv1 : v.buffer < bufs.size)
    (hv2 : f v.buffer < cBufs.size)
    (heq : cBufs[f v.buffer]'hv2 = bufs[v.buffer]'hv1)
  : readOutput cBufs (v.remapBuffer f) = readOutput bufs v := by
  unfold readOutput
  simp only [View.remapBuffer, Array.getElem?_eq_getElem hv1, Array.getElem?_eq_getElem hv2, heq]
  rfl

private theorem compactProgram_sound
    {DType : Type}
    [Datatype DType]
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    [LawfulPyTree O]
    (steps : Array (Step (PyTree.Pos I) DType))
    (outputs : O View)
    (inputs : I (Value DType))
    {bufs : Buffers DType}
    (henv : StepEnv inputs steps bufs)
    (hOutLt : ∀ (shape : Shape) (pos : PyTree.Pos O shape),
      (PyTree.get outputs pos).buffer < steps.size)
    {out : O (Value DType)}
    (hRead : PyTree.mapM (fun _ v => readOutput bufs v) outputs = .ok out)
  : Interp.run (compactProgram steps outputs) inputs = .ok out := by
  let roots := PyTree.toList (fun _ v => v.buffer) outputs
  let demand := demandSteps steps roots
  obtain ⟨hDemSz, hDemRoot, hDemClose⟩ := demandSteps_spec steps henv.wf roots
  have hgen : ∀ (k : Nat) (l : List (Step (PyTree.Pos I) DType × Nat))
      (acc : Array (Step (PyTree.Pos I) DType)) (remap : Array BufferId) (cBufs : Buffers DType)
      (hlen : k + l.length = steps.size),
      (∀ (i : Nat) (hi : i < l.length), l[i] = (steps[k + i]'(by omega), k + i)) →
      remap.size = k →
      evalSteps acc inputs = .ok cBufs →
      cBufs.size = acc.size →
      (∀ (j : Nat) (hj : j < k), demand[j]! = true →
        ∃ hlt : remap[j]! < cBufs.size,
          cBufs[remap[j]!]'hlt = bufs[j]'(by rw [henv.size_eq]; omega)) →
      let res := l.foldl (init := (acc, remap)) fun (acc, remap) (step, id) =>
        if demand[id]! then
          let remappedOp := step.op.remapBuffers fun b => remap[b]!
          let newStep : Step (PyTree.Pos I) DType := { step with op := remappedOp }
          (acc.push newStep, remap.push acc.size)
        else
          (acc, remap.push 0)
      ∃ cBufsEnd : Buffers DType,
        evalSteps res.1 inputs = .ok cBufsEnd ∧
        cBufsEnd.size = res.1.size ∧
        res.2.size = steps.size ∧
        (∀ (j : Nat) (hj : j < steps.size), demand[j]! = true →
          ∃ hlt : res.2[j]! < cBufsEnd.size,
            cBufsEnd[res.2[j]!]'hlt = bufs[j]'(henv.size_eq ▸ hj)) := by
    intro k l
    induction l generalizing k with
    | nil =>
      intro acc remap cBufs hlen _ hRemSz hEvalAcc hCBufSz hMap
      have hk : k = steps.size := by simp at hlen; exact hlen
      subst hk
      exact ⟨cBufs, hEvalAcc, hCBufSz, hRemSz, hMap⟩
    | cons hd tl ih =>
      intro acc remap cBufs hlen hget hRemSz hEvalAcc hCBufSz hMap
      have hk : k < steps.size := by simp at hlen; omega
      have hhd : hd = (steps[k], k) := by
        have h0 := hget 0 (by simp)
        simpa [List.getElem_cons_zero] using h0
      rw [hhd]
      simp only [List.foldl_cons]
      have htlGet : ∀ (i : Nat) (hi : i < tl.length),
          tl[i] = (steps[(k + 1) + i]'(by simp at hlen; omega), (k + 1) + i) := by
        intro i hi
        have := hget (i + 1) (by simp; omega)
        simpa [Nat.add_assoc, Nat.add_comm 1 i] using this
      by_cases hdk : demand[k]! = true
      · simp only [hdk]
        let newStep : Step (PyTree.Pos I) DType :=
          { steps[k] with op := steps[k].op.remapBuffers fun b => remap[b]! }
        have hLoadBufs : ∀ b ∈ steps[k].op.loadBuffers.toList,
            b < (bufs.extract 0 k).size ∧ remap[b]! < cBufs.size ∧
            (cBufs.map (·.2.toArray))[remap[b]!]! =
              ((bufs.extract 0 k).map (·.2.toArray))[b]! := by
          intro b hb
          have hblt : b < k := by
            have h1 := lowerOp_loadBuffers_lt (henv.wf k hk).op_wf b hb
            simp only [Array.size_map, Array.size_extract, Nat.sub_zero] at h1
            exact Nat.lt_of_lt_of_le h1 (Nat.min_le_left k steps.size)
          have hdb : demand[b]! = true := hDemClose k hk hdk b hb
          obtain ⟨hltC, hEqC⟩ := hMap b hblt hdb
          have hbExt : b < (bufs.extract 0 k).size := by
            simp only [Array.size_extract, Nat.sub_zero, henv.size_eq]
            exact Nat.lt_min.mpr ⟨hblt, Nat.lt_trans hblt hk⟩
          refine ⟨hbExt, hltC, ?_⟩
          have h1 : remap[b]! < (cBufs.map (·.2.toArray)).size := by simpa using hltC
          have h2 : b < ((bufs.extract 0 k).map (·.2.toArray)).size := by simpa using hbExt
          rw [array_getElem!_eq _ _ h1, array_getElem!_eq _ _ h2,
              Array.getElem_map, Array.getElem_map, Array.getElem_extract, hEqC]
          have hidx : bufs[b]'(by rw [henv.size_eq]; exact Nat.lt_trans hblt hk) =
              bufs[0 + b]'(by rw [henv.size_eq, Nat.zero_add]; exact Nat.lt_trans hblt hk) := by
            congr 1; exact (Nat.zero_add b).symm
          rw [hidx]
        have hStepEval : evalStepOne inputs cBufs newStep = .ok (bufs[k]'(henv.size_eq ▸ hk)) := by
          rw [evalStepOne_remapBuffers inputs (bufs.extract 0 k) cBufs steps[k] (fun b => remap[b]!)
            hLoadBufs]
          exact henv.eval_eq k hk
        have hNextEval : evalSteps (acc.push newStep) inputs =
            .ok (cBufs.push (bufs[k]'(henv.size_eq ▸ hk))) := by
          rw [evalSteps_eq_foldlM] at hEvalAcc ⊢
          rw [Array.toList_push, List.foldlM_append, hEvalAcc]
          simp [bind, Except.bind, pure, Except.pure, hStepEval]
        apply ih (k + 1) (acc.push newStep) (remap.push acc.size)
          (cBufs.push (bufs[k]'(henv.size_eq ▸ hk))) (by simp at hlen; omega) htlGet
          (by simp [hRemSz]) hNextEval (by simp [hCBufSz])
        intro j hj hdj
        by_cases hjk : j < k
        · have hRemJ : (remap.push acc.size)[j]! = remap[j]! :=
            array_push_getElem!_left remap acc.size j (hRemSz ▸ hjk)
          obtain ⟨hltC, hEqC⟩ := hMap j hjk hdj
          have hltP : remap[j]! < (cBufs.push (bufs[k]'(henv.size_eq ▸ hk))).size := by
            rw [Array.size_push]; exact Nat.lt_trans hltC (Nat.lt_succ_self _)
          refine ⟨by rw [hRemJ]; exact hltP, ?_⟩
          have h1 : (cBufs.push (bufs[k]'(henv.size_eq ▸ hk)))[(remap.push acc.size)[j]!]'(by
              rw [hRemJ]; exact hltP) =
              (cBufs.push (bufs[k]'(henv.size_eq ▸ hk)))[remap[j]!]'hltP := by
            congr 1
          rw [h1, Array.getElem_push_lt hltC, hEqC]
        · have heq : j = k := by omega
          subst heq
          have hRemK : (remap.push acc.size)[j]! = cBufs.size := by
            have hlt : j < (remap.push acc.size).size := by simp [hRemSz]
            rw [array_getElem!_eq _ j hlt]
            have h1 :
                (remap.push acc.size)[j]'hlt = (remap.push acc.size)[remap.size]'(by simp) := by
              congr 1; exact hRemSz.symm
            rw [h1, Array.getElem_push_eq, hCBufSz]
          refine ⟨by rw [hRemK]; simp, ?_⟩
          have h1 : (cBufs.push (bufs[j]'(henv.size_eq ▸ hk)))[(remap.push acc.size)[j]!]'(by
              rw [hRemK]; simp) =
              (cBufs.push (bufs[j]'(henv.size_eq ▸ hk)))[cBufs.size]'(by simp) := by
            congr 1
          rw [h1, Array.getElem_push_eq]
      · simp only [hdk]
        apply ih (k + 1) acc (remap.push 0) cBufs (by simp at hlen; omega) htlGet
          (by simp [hRemSz]) hEvalAcc hCBufSz
        intro j hj hdj
        have hjk : j < k := by
          by_cases heq : j = k
          · subst heq; exact absurd hdj hdk
          · omega
        have hRemJ : (remap.push 0)[j]! = remap[j]! :=
          array_push_getElem!_left remap 0 j (hRemSz ▸ hjk)
        rw [hRemJ]
        exact hMap j hjk hdj
  have hInitEval : evalSteps (#[] : Array (Step (PyTree.Pos I) DType)) inputs = .ok #[] := by
    rw [evalSteps_eq_foldlM]; rfl
  obtain ⟨cBufsEnd, hEvalEnd, _, _, hMapEnd⟩ :=
    hgen 0 steps.toList.zipIdx #[] #[] #[] (by simp)
      (fun i hi => by simp [List.getElem_zipIdx, Array.getElem_toList])
      rfl hInitEval rfl (fun _ hj => absurd hj (Nat.not_lt_zero _))
  unfold Interp.run compactProgram
  dsimp only at hEvalEnd hMapEnd ⊢
  rw [← Array.foldl_toList]
  have hzip : (steps.zipIdx).toList = steps.toList.zipIdx := by simp
  rw [hzip]
  rw [hEvalEnd]
  simp only [bind, Except.bind]
  rw [← hRead]
  unfold PyTree.mapM PyTree.map
  congr 1
  funext shape pos
  rw [LawfulPyTree.get_generate]
  let v := PyTree.get outputs pos
  have hvLt : v.buffer < steps.size := hOutLt shape pos
  have hvMem : v.buffer ∈ roots := LawfulPyTree.mem_toList (fun _ v => v.buffer) outputs shape pos
  have hvDem : demand[v.buffer]! = true := hDemRoot v.buffer hvMem hvLt
  obtain ⟨hltC, hEqC⟩ := hMapEnd v.buffer hvLt hvDem
  exact readOutput_remapBuffer bufs cBufsEnd _ v (henv.size_eq ▸ hvLt) hltC hEqC

/--
General soundness theorem for kernel fusion (`Program.fuse`): for every well-formed program `p`,
lawful output pytree `O`, and input assignment `inputs`, if interpreting `p` succeeds with `out`,
then interpreting `p.fuse` succeeds with the exact same `out`.
-/
theorem Program.fuse_sound
    {DType : Type}
    [Datatype DType]
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    [LawfulPyTree O]
    (p : Program DType I O)
    (hwf : ProgramWF p)
    (inputs : I (Value DType))
    {out : O (Value DType)}
    (hok : Interp.run p inputs = .ok out)
  : Interp.run p.fuse inputs = .ok out := by
  unfold Interp.run at hok
  cases hEval : evalSteps p.steps inputs with
  | error e => simp [hEval, bind, Except.bind] at hok
  | ok bufs =>
    simp only [hEval, bind, Except.bind] at hok
    let counts := consumerCounts p.steps
    let isOutput := outputFlags p.steps.size p.outputs
    obtain ⟨hFusedSz, _, hFusedEnv, _⟩ :=
      fuseSteps_sound p.steps hwf.steps_wf counts isOutput inputs hEval
    have hOutLt : ∀ (shape : Shape) (pos : PyTree.Pos O shape),
        (PyTree.get p.outputs pos).buffer < (fuseSteps p.steps counts isOutput).size := by
      intro shape pos
      rw [hFusedSz]
      have h := (hwf.outputs_wf shape pos).buf_lt
      simpa using h
    exact compactProgram_sound (fuseSteps p.steps counts isOutput) p.outputs inputs
      hFusedEnv hOutLt hok

end Glean.Lower.FuseProof

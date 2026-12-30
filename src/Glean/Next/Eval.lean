import Glean.Next.Value

namespace Glean.Next

/-!
What a program gives, worked out on the host by what each term says. It is slow, and has its floats
in 64 bits, so that there is something to hold a gradient or a device to.
-/

/-- A number on the host: a float has 64 bits, whatever it has on a device. -/
abbrev Wide : DType → Type
  | .f32 | .f16 => Float
  | .i32 => Int32
  | .u32 => UInt32

@[reducible] def Ty.Host : Ty → Type
  | .num d => Wide d
  | .unit => Unit
  | .pair s t => s.Host × t.Host
  | .array n t => Vector t.Host n

--
-- Numbers
--

private def Wide.ofFloat : {d : DType} → Float → Wide d
  | .f32, x | .f16, x => x
  | .i32, x => x.toInt32
  | .u32, x => x.toUInt32

private def Wide.toFloat : {d : DType} → Wide d → Float
  | .f32, x | .f16, x => x
  | .i32, x => Int32.toFloat x
  | .u32, x => UInt32.toFloat x

/-- `f` of floats, of signed integers, or of unsigned ones. -/
private def Wide.map₂ (f : Float → Float → Float) (g : Int32 → Int32 → Int32)
    (h : UInt32 → UInt32 → UInt32)
  : {d : DType} → Wide d → Wide d → Wide d
  | .f32, x, y | .f16, x, y => f x y
  | .i32, x, y => g x y
  | .u32, x, y => h x y

private def Wide.add {d : DType} : Wide d → Wide d → Wide d := map₂ (· + ·) (· + ·) (· + ·)

private def Wide.lt : {d : DType} → Wide d → Wide d → Bool
  | .f32, x, y | .f16, x, y => x < y
  | .i32, x, y => x < y
  | .u32, x, y => x < y

private def one : {a d : DType} → ScalarFn [a] d → Wide a → Wide d
  | _, _, .neg, x => Wide.map₂ (· - ·) (· - ·) (· - ·) (Wide.ofFloat 0) x
  | _, _, .exp, x => Wide.ofFloat (Wide.toFloat x).exp
  | _, _, .log, x => Wide.ofFloat (Wide.toFloat x).log
  | _, _, .sqrt, x => Wide.ofFloat (Wide.toFloat x).sqrt
  | _, _, .convert .value _, x => Wide.ofFloat (Wide.toFloat x)
  | a, d, .convert .bits _, x =>
    let bits := DType.toBits (d := a) (DType.ofFloat (Wide.toFloat x))
    Wide.ofFloat (DType.toFloat (DType.ofBits (d := d) bits))

private def two : {a b d : DType} → ScalarFn [a, b] d → Wide a → Wide b → Wide d
  | _, _, _, .add, x, y => Wide.add x y
  | _, _, _, .sub, x, y => Wide.map₂ (· - ·) (· - ·) (· - ·) x y
  | _, _, _, .mul, x, y => Wide.map₂ (· * ·) (· * ·) (· * ·) x y
  -- An integer by 0 is itself, as in WGSL.
  | _, _, _, .div, x, y =>
    Wide.map₂ (· / ·) (fun x y => if y == 0 then x else x / y)
      (fun x y => if y == 0 then x else x / y) x y
  | _, _, _, .lt, x, y => if Wide.lt x y then 1 else 0

--
-- Values
--

namespace Ty

def zero : (t : Ty) → t.Host
  | .num _ => Wide.ofFloat 0
  | .unit => ()
  | .pair s t => (zero s, zero t)
  | .array _ t => .replicate _ (zero t)

instance {t : Ty} : Inhabited t.Host := ⟨t.zero⟩

def plus : (t : Ty) → t.Host → t.Host → t.Host
  | .num _, x, y => Wide.add x y
  | .unit, _, _ => ()
  | .pair s t, x, y => (plus s x.1 y.1, plus t x.2 y.2)
  | .array _ t, x, y => .zipWith (plus t) x y

/-- `x` with `f` of each float in it, one after another. -/
def mapFloats {M : Type → Type} [Monad M] (f : Float → M Float) : (t : Ty) → t.Host → M t.Host
  | .num .f32, x | .num .f16, x => f x
  | .num .i32, x => pure x
  | .num .u32, x => pure x
  | .unit, x => pure x
  | .pair s t, x => return (← mapFloats f s x.1, ← mapFloats f t x.2)
  | .array _ t, x => x.mapM (mapFloats f t)

/-- The floats in `x`, one after another. -/
def floats (t : Ty) (x : t.Host) : Array Float :=
  ((t.mapFloats (M := StateM (Array Float)) (fun x => do modify (·.push x); pure x) x).run #[]).2

end Ty

--
-- Terms
--

private structure AnyHost where
  {t : Ty}
  value : t.Host

private def AnyHost.as (any : AnyHost) (t : Ty) : t.Host :=
  if same : any.t = t then same ▸ any.value
  else panic! "eval: a value is not of the type of its term"

/-- A variable with its value, and those of the terms that are a function of it. -/
private structure Scope where
  name : Nat
  value : AnyHost
  known : Std.HashMap AnyTerm AnyHost := {}

private abbrev EvalM := StateM (Array Scope)

private def inScope {α : Type} (name : Nat) {t : Ty} (value : t.Host) (x : EvalM α) : EvalM α := do
  modify (·.push { name, value := ⟨value⟩ })
  let made ← x
  modify (·.pop)
  pure made

/-- The innermost scope whose variable `x` is a function of. -/
private def scopeOf {t : Ty} (x : Term t) : EvalM Nat := do
  let scopes ← get
  pure ((List.range scopes.size).reverse.find? (scopes[·]?.any (x.uses ·.name)) |>.getD 0)

mutual
  private partial def eval {t : Ty} (x : Term t) : EvalM t.Host := do
    let scope ← scopeOf x
    if let some known := (← get)[scope]?.bind (·.known[AnyTerm.mk x]?) then return known.as t
    let value ← compute x
    modify fun scopes => scopes.modify scope fun scope =>
      { scope with known := scope.known.insert ⟨x⟩ ⟨value⟩ }
    pure value

  private partial def compute : {t : Ty} → Term t → EvalM t.Host
    | _, .var name t => do
      match (← get).reverse.find? (·.name == name) with
      | some scope => pure (scope.value.as t)
      | none => panic! s!"eval: nothing gives the variable {name}"
    | _, .lit value => pure (Wide.ofFloat (DType.toFloat value))
    | _, .one f x => return one f (← eval x)
    | _, .two f x y => return two f (← eval x) (← eval y)
    | _, .unit => pure ()
    | _, .pair x y => return (← eval x, ← eval y)
    | _, .fst x => return (← eval x).1
    | _, .snd x => return (← eval x).2
    | _, .choose mask x y => do if (← eval mask) == (0 : Int32) then eval y else eval x
    | _, .array _ place x =>
      Vector.ofFnM fun i => inScope (t := .num .i32) place i.val.toInt32 (eval x)
    | t, .get xs i => do
      let i : Int32 ← eval i
      let xs ← eval xs
      pure (if i < 0 then t.zero else xs[i.toInt.toNat]?.getD t.zero)
    | .pair _ (.array _ s), .loop most count start turn state done next => do
      let count : Int32 ← eval count
      let mut now ← eval start
      let mut states : Vector s.Host (most + 1) := (Ty.array (most + 1) s).zero
      let mut turns := 0
      for k in [0:min most count.toInt.toNat] do
        let next ← inScope (t := .num .i32) turn k.toInt32 <| inScope state now do
          if (← eval done) != (0 : Int32) then pure none else return some (← eval next)
        let some next := next | break
        states := states.set! k now
        now := next
        turns := k + 1
      pure (turns.toInt32, states.set! turns now)
    | t, x => addTo x t.zero

  /-- `total` and `x` added, which takes no longer than there is something in `x` to add. -/
  private partial def addTo : {t : Ty} → Term t → t.Host → EvalM t.Host
    | .array n t, .oneHot i x, total => do
      let i : Int32 ← eval i
      if inside : 0 ≤ i.toInt ∧ i.toInt.toNat < n then
        let place : Fin n := ⟨i.toInt.toNat, inside.2⟩
        let old := total[place]
        let total := total.set place t.zero
        return total.set place (← addTo x old)
      else pure total
    | _, .add x y, total => do addTo y (← addTo x total)
    | _, .sum place count x, total => do
      let count : Int32 ← eval count
      (List.range count.toInt.toNat).foldlM (init := total) fun total i =>
        inScope (t := .num .i32) place i.toInt32 (addTo x total)
    | .pair _ _, .pair x y, total => return (← addTo x total.1, ← addTo y total.2)
    | t, x, total => return t.plus total (← eval x)
end

/-- What `x` gives if its variables have the values `known`. -/
private def Term.valueIn {t : Ty} (x : Term t) (known : List (Nat × (s : Ty) × s.Host)) : t.Host :=
  let scopes := known.map fun (name, ⟨_, value⟩) => { name, value := ⟨value⟩ : Scope }
  ((eval (ShareCommon.shareCommon' x)).run scopes.toArray).1

/-- What `f` gives for `x`. -/
def run {α β : Type} [Value α] [Value β] (f : α → β) (x : (Value.ty α).Host)
  : (Value.ty β).Host :=
  let at_ (name : Nat) := Value.term (f (Value.ofTerm (.var name (Value.ty α))))
  let name := (at_ 0).names + 1
  (at_ name).valueIn [(name, ⟨_, x⟩)]

end Glean.Next

import Glean.Next.Value

namespace Glean.Next

open Numbers

/-!
Optimizers, for a value of any type: all parameters of a model at once, or one element of an array,
each of which then takes its step by itself.
-/

variable {α : Type} [Value α]

/-- `x` a step on by momentum, and how fast it moves now. -/
def momentum (rate decay : Float) (x gradient velocity : α) : α × α :=
  let velocity := Value.zipWith (fun v g => .float decay * v + g) velocity gradient
  (Value.zipWith (fun x v => x - .float rate * v) x velocity, velocity)

/-- What Adam knows of a value: running means of its gradient, and of the square of that. -/
structure Adam (α : Type) [Value α] where
  mean : α
  square : α
deriving Next.Value

/--
`x` a step on by Adam (Kingma and Ba, 2015): along the running mean of its gradient, over the root
of the running mean of its square, so that each number moves about its own of the `rates`, whatever
the scale of its gradient. `taken` is how many steps there were before.
-/
def Adam.step (state : Adam α) (rates : α) (taken : i32) (x gradient : α)
    (meanDecay : Float := 0.9) (squareDecay : Float := 0.999) (epsilon : Float := 1e-8)
  : α × Adam α :=
  let mean := Value.zipWith (fun m g => .float meanDecay * m + .float (1 - meanDecay) * g)
    state.mean gradient
  let square := Value.zipWith
    (fun s g => .float squareDecay * s + .float (1 - squareDecay) * (g * g)) state.square gradient
  -- Both start at 0, and are still too small by what is left of that.
  let steps := cast .f32 (taken + 1)
  let grown (decay : Float) : f32 := 1 - exp (steps * .float decay.log)
  let (meanGrown, squareGrown) := (grown meanDecay, grown squareDecay)
  let step := Value.zipWith
    (fun m s => m / meanGrown / (sqrt (s / squareGrown) + .float epsilon)) mean square
  let moved := Value.zipWith (fun x step => x - step) x (Value.zipWith (· * ·) rates step)
  (moved, { mean, square })

end Glean.Next

import Glean.Next.Value

namespace Glean.Next

open Numbers

variable {n : Nat}

--
-- Running sums
--

/--
For each element, the sum of those before it: of its part of 16, and of all parts before that.
-/
partial def sumsBefore {α : Type} [Value α] {n : Nat} (x : Arr n α) : Arr n α :=
  let part := 16
  if n ≤ part then for i => sum (slice x 0 i) else
    let parts : Arr ((n + part - 1) / part) α := for p => sum (slice x (p * part) part)
    let starts := sumsBefore parts
    for i => Value.plus starts[i / part] (sum (slice x (i / part * part) (i % part)))

--
-- Sorting
--

/--
Where a stable sort by `digit`, one of `digits`, moves each element. It counts each digit in blocks
of as many elements as there are digits, and sums these counts, the first digit of all blocks first.
-/
private def placesBy (digits : Nat) (digit : i32[n]) : i32[n] :=
  let blocks := (n + digits - 1) / digits
  let count : i32[digits * blocks] := sum (for i => oneHot (digit[i] * blocks + i / digits) 1)
  let start := sumsBefore count
  for i =>
    let mine := digit[i]
    let earlier := slice digit (i / digits * digits) (i % digits)
    start[mine * blocks + i / digits] +
      sum (earlier.map fun other => 1 - lt other mine - lt mine other)

/--
The places of `keys`, which are below `2 ^ bits`, in the order of these. Equal ones stay in order.
It sorts by up to 8 bits at a time, the lowest first.
-/
def argsort (bits : Nat) (keys : i32[n]) : i32[n] :=
  let passes := (bits + 7) / 8
  let digits := 2 ^ ((bits + passes - 1) / passes)
  (List.range passes).foldl (init := for i => (i : i32)) fun order pass =>
    let place := placesBy digits (for i => keys[order[i]] / (digits ^ pass : Nat) % digits)
    sum (for i => oneHot place[i] order[i])

--
-- Lists for each of many
--

/-- A list for each of `n`, one behind another in one array, which has room for `room`. -/
structure Rows (n room : Nat) (α : Type) [Value α] where
  first : i32[n]
  count : i32[n]
  all : Arr room α
deriving Next.Value

def Rows.row {α : Type} [Value α] {room : Nat} (rows : Rows n room α) (i : i32) : Seq α :=
  slice rows.all rows.first[i] rows.count[i]

/--
For each of `n`, the numbers below `m` for which `holds` is 1 and not 0, in order. What there is no
`room` for is left out.
-/
def Rows.of {m : Nat} (room : Nat) (holds : i32 → i32 → i32) : Rows n room i32 :=
  let held : i32[n * m] := for p => holds (p / m) (p % m)
  let place := sumsBefore held
  let first : i32[n] := for i => place[i * m]
  { first
    count := for i =>
      let last := i * m + (m - 1 : Nat)
      minimum (place[last] + held[last]) room - minimum first[i] room
    all := sum (for p => oneHot (choose held[p] place[p] (-1)) (p % m)) }

end Glean.Next

import Glean.Std.Scan

namespace Glean.Std

--
-- Keys
--

/--
A key for each float that orders as the floats do: its bits, with the sign bit set for a
positive float and every bit flipped for a negative one, whose bits fall as it rises.
-/
def _root_.Glean.Tensor.sortKey {shape : Shape} (x : Tensor .f32 shape) : Tensor .u32 shape :=
  let bits := x.bitcast .u32
  let sign : Tensor .u32 shape := 0x80000000
  Tensor.select (bits.lt sign) (bits + sign) (0xffffffff - bits)

--
-- Radix sort
--

/--
Where a stable sort by `digit`, one of `digits`, moves each element: after those of every lesser
digit, and those of its own that come before it.

Cut the elements into blocks, and count each digit in each. In the order of digits, and of blocks
for one digit, a running sum of the counts says where the first of a digit in a block goes. An
element goes as many places on from there as its digit comes before it in its block.
-/
private def split {n : Nat} (digits : Nat) (digit : Tensor .i32 #[n]) : Tensor .i32 #[n] :=
  -- With as many elements to a block as there are digits, there is one count for each element.
  let blocks := (n + digits - 1) / digits
  let block := coordinate #[n] 0 / fill _ digits.toInt32
  let counted := digit * fill _ blocks.toInt32 + block
  let counts := (1 : Tensor .i32 #[n]).scatter .add #[digits * blocks] counted
  let ofElement {among : Nat} (x : Tensor .i32 #[n]) : Tensor .i32 #[n, among] :=
    x.broadcastTrailing #[among]
  let other := ofElement (block * fill _ digits.toInt32) + coordinate #[n, digits] 1
  let earlier := other.lt (coordinate _ 0)
  let alike := earlier * (digit.gather other).equal (ofElement digit)
  let inBlock : Tensor .i32 #[n] := alike.reduce .add 1
  (counts.before .add 0).gather counted + inBlock

/--
The order that sorts `keys` by their lowest `bits` bits: the index of the least, then of the next,
with equal keys in the order they are in. It is a radix sort, whose passes are stable and sort by a
digit of eight bits at most, the lowest first.
-/
def argsort {n : Nat} (keys : Tensor .u32 #[n]) (bits : Nat := 32) : Tensor .i32 #[n] :=
  let passes := (bits + 7) / 8
  let digits := 2 ^ ((bits + passes - 1) / passes)
  (List.range passes).foldl (init := coordinate #[n] 0) fun order pass =>
    let digit := keys.gather order / fill _ (digits ^ pass).toUInt32 % fill _ digits.toUInt32
    order.scatter .add #[n] (split digits (digit.cast .i32))

end Glean.Std

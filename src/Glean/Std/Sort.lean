import Glean.Basic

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

/-- How many bits of a key one pass sorts by. -/
private def digitBits : Nat := 8

private def buckets : Nat := 2 ^ digitBits

/--
Where a stable sort by `digit` moves each element: after the elements of every lesser digit, which a
running sum of how many each digit has counts, and after those of its own digit that come before it,
which a running sum along the elements counts for every digit at once.
-/
private def split {n : Nat} (digit : Tensor .i32 #[n]) : Tensor .i32 #[n] :=
  let count : Tensor .i32 #[buckets] := (1 : Tensor .i32 #[n]).scatter .add #[buckets] digit
  let digits : Tensor .i32 #[n, buckets] := digit.insertBroadcast 1 buckets
  let before := (digits.equal (coordinate #[n, buckets] 1)).sumBefore 0
  let own := coordinate #[n] 0 * fill _ buckets.toInt32 + digit
  (count.sumBefore 0).gather digit + before.gather own

/-- `order` once a stable sort by the `pass`th digit of the keys it names has moved it. -/
private def sortPass
    {n : Nat}
    (keys : Tensor .u32 #[n])
    (order : Tensor .i32 #[n])
    (pass : Nat)
  : Tensor .i32 #[n] :=
  let digit := keys.gather order / fill #[n] (buckets ^ pass).toUInt32 % fill #[n] buckets.toUInt32
  order.scatter .add #[n] (split (digit.cast .i32))

/--
The order that sorts `keys`: the index of the least, then of the next, with equal keys in the
order they are in. It is a radix sort, least digit first, each pass of which is stable.
-/
def argsort {n : Nat} (keys : Tensor .u32 #[n]) : Tensor .i32 #[n] :=
  (List.range (32 / digitBits)).foldl (sortPass keys) (coordinate #[n] 0)

end Glean.Std

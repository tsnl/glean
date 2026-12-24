import Glean.Std.Scan

namespace Glean.Std

--
-- Keys
--

/--
A key for each float that orders as the floats do: its bits, with the sign bit set for a
positive float and every bit flipped for a negative one, whose bits fall as it rises.
-/
def _root_.Glean.Rep.sortKey {shape : Shape} (x : Sym.Tensor .f32 shape) : Sym.Tensor .u32 shape :=
  let bits := x.bitcast .u32
  let sign : Sym.Tensor .u32 shape := 0x80000000
  Rep.select (bits.lt sign) (bits + sign) (0xffffffff - bits)

--
-- Radix sort
--

/-- How many bits of a key one pass sorts by. -/
private def digitBits : Nat := 8

private def buckets : Nat := 2 ^ digitBits

/-- `1` where `a` equals `b`, and `0` elsewhere. -/
private def equal {shape : Shape} (a b : Sym.Tensor .i32 shape) : Sym.Tensor .i32 shape :=
  1 - a.lt b - b.lt a

/--
Where a stable sort by `digit` moves each element: Blelloch's split, for a digit of several bits.
An element goes after those of every lesser digit, which `start` counts, and after those of its
own digit that come before it, which a scan counts.
-/
private def split {n : Nat} (digit : Sym.Tensor .i32 #[n]) : Sym.Tensor .i32 #[n] :=
  let digits : Sym.Tensor .i32 #[n, buckets] := digit.insertBroadcast 1 buckets
  let has := equal digits (coordinate #[n, buckets] 1)
  let before := has.scan .add 0 - has
  let total : Sym.Tensor .i32 #[buckets] := has.reduce .add 0
  -- One kernel over a small table, where a scan of the totals would be dozens of kernels.
  let lesser : Sym.Tensor .i32 #[buckets, buckets] :=
    (coordinate #[buckets, buckets] 1).lt (coordinate #[buckets, buckets] 0)
  let totals : Sym.Tensor .i32 #[buckets, buckets] := total.broadcast #[buckets]
  let start : Sym.Tensor .i32 #[buckets] := (lesser * totals).reduce .add 1
  let starts : Sym.Tensor .i32 #[n, buckets] := start.broadcast #[n]
  (has * (starts + before)).reduce .add 1

/-- `order` once a stable sort by the `pass`th digit of the keys it names has moved it. -/
private def sortPass
    {n : Nat}
    (keys : Sym.Tensor .u32 #[n])
    (order : Sym.Tensor .i32 #[n])
    (pass : Nat)
  : Sym.Tensor .i32 #[n] :=
  let digit := keys.gather order / fill #[n] (buckets ^ pass).toUInt32 % fill #[n] buckets.toUInt32
  order.scatterAddAt #[n] (split (digit.cast .i32))

/--
The order that sorts `keys`: the index of the least, then of the next, with equal keys in the
order they are in. It is a radix sort, least digit first, each pass of which is stable.
-/
def argsort {n : Nat} (keys : Sym.Tensor .u32 #[n]) : Sym.Tensor .i32 #[n] :=
  (List.range (32 / digitBits)).foldl (sortPass keys) (coordinate #[n] 0)

end Glean.Std

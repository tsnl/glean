namespace Splat

--
-- PNG files, with their pixels stored and not compressed
--

private def crcTable : Array UInt32 :=
  Array.ofFn fun i : Fin 256 =>
    (List.range 8).foldl (init := i.val.toUInt32) fun crc _ =>
      if crc &&& 1 == 1 then (0xedb88320 : UInt32) ^^^ (crc >>> 1) else crc >>> 1

private def crc32 (bytes : ByteArray) : UInt32 :=
  let crc := bytes.foldl (init := 0xffffffff) fun crc byte =>
    crcTable[((crc ^^^ byte.toUInt32) &&& 0xff).toNat]! ^^^ (crc >>> 8)
  crc ^^^ 0xffffffff

private def adler32 (bytes : ByteArray) : UInt32 :=
  let (a, b) := bytes.foldl (init := (1, 0)) fun (a, b) byte =>
    let a := (a + byte.toNat) % 65521
    (a, (b + a) % 65521)
  (b * 65536 + a).toUInt32

private def bigEndian (value : UInt32) : ByteArray :=
  ⟨#[(value >>> 24).toUInt8, (value >>> 16).toUInt8, (value >>> 8).toUInt8, value.toUInt8]⟩

private def chunk (name : String) (data : ByteArray) : ByteArray :=
  let body := name.toUTF8 ++ data
  bigEndian data.size.toUInt32 ++ body ++ bigEndian (crc32 body)

/-- `bytes` as a zlib stream of stored blocks, each of which holds 65535 bytes at most. -/
private def stored (bytes : ByteArray) : ByteArray :=
  let blocks := (bytes.size + 65534) / 65535
  let body := (List.range blocks).foldl (init := ByteArray.empty) fun body block =>
    let start := block * 65535
    let size := min 65535 (bytes.size - start)
    let last : UInt8 := if block + 1 == blocks then 1 else 0
    let header : ByteArray := ⟨#[last, size.toUInt8, (size >>> 8).toUInt8,
      (65535 - size).toUInt8, ((65535 - size) >>> 8).toUInt8]⟩
    body ++ header ++ bytes.extract start (start + size)
  ⟨#[0x78, 0x01]⟩ ++ body ++ bigEndian (adler32 bytes)

/-- Write `pixels`, the red, green and blue of each pixel in [0, 1] and row by row, as a PNG. -/
def writePng (path : System.FilePath) (width height : Nat) (pixels : Array Float) : IO Unit := do
  let byte (value : Float) := (min 255 (max 0 (value * 255 + 0.5))).toUInt8
  let rows := (List.range height).foldl (init := ByteArray.empty) fun rows y =>
    -- Each row starts with the filter it is stored under: none.
    (List.range (width * 3)).foldl (init := rows.push 0) fun rows x =>
      rows.push (byte pixels[y * width * 3 + x]!)
  let header := bigEndian width.toUInt32 ++ bigEndian height.toUInt32 ++ ⟨#[8, 2, 0, 0, 0]⟩
  let signature : ByteArray := ⟨#[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]⟩
  IO.FS.writeBinFile path
    (signature ++ chunk "IHDR" header ++ chunk "IDAT" (stored rows) ++ chunk "IEND" .empty)

end Splat

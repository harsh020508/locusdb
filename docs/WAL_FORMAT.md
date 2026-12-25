# LocusDB WAL & Snapshot Binary Format

> Normative specification for the on-disk format. Version **1**.
> All multi-byte integers are **little-endian**. All CRCs are **CRC-32/ISO-HDLC**
> (a.k.a. IEEE 802.3: reflected polynomial `0xEDB88320`, init `0xFFFFFFFF`, final XOR
> `0xFFFFFFFF`) — the same variant as `zlib.crc32` and Rust's `crc32fast`.
> Offsets are in bytes unless stated otherwise.

---

## 1. Directory Layout

```text
<data-dir>/
├── LOCK                                # advisory lock (PID + host), prevents double-open
├── MANIFEST                            # 512 B, atomic-renamed pointer to current generation
├── snapshot.0000000000000007.locus       # immutable snapshot, generation 7
├── wal.0000000000000007.wal            # WAL for generation 7
└── snapshot.0000000000000006.locus       # previous generation, unlinked after readers drop
```

> The `.wal` and `.locus` extensions match the repository's `.gitignore` entries, so runtime data
> directories are never committed by accident.

Rules:

- **Exactly one active WAL** per generation. A checkpoint rotates the generation and starts a
  fresh WAL, so replay never has to walk an unbounded history.
- **Snapshot files are never modified in place.** They are written to `*.tmp`, fsynced, then
  renamed. A reader that already mapped generation *N* keeps reading it until it drops the map.
- **The MANIFEST is the only mutable pointer.** It is replaced via `write tmp → fsync → rename →
  fsync(dir)`, which is atomic on POSIX and on Windows (`MoveFileExW` with
  `MOVEFILE_REPLACE_EXISTING`).
- Generation numbers are `u64`, monotonically increasing, never reused.

---

## 2. WAL Frame Layout

Every record is a single frame. Frames are **packed** (no alignment padding, no inter-frame
gap); the next frame starts immediately at `frame_start + 19 + payload_len`.

```text
 offset  size  field         encoding      notes
 ──────  ────  ────────────  ────────────  ─────────────────────────────────────────────
   0      2    magic         u8[2]         always 0x4C 0x58  ("LX")
   2      4    crc32         u32 LE        CRC over bytes [6, 19 + payload_len)
   6      4    payload_len   u32 LE        N, length of payload only; 0 <= N <= 64 MiB
  10      1    op_type       u8            0x01 Insert/Upsert, 0x02 Delete, 0x03 Checkpoint
  11      8    lsn           u64 LE        log sequence number, strictly increasing
  19      N    payload       bytes         op-specific, see §3
 ──────  ────  ────────────  ────────────  ─────────────────────────────────────────────
 total: 19 + N bytes
```

**CRC coverage.** The CRC starts at offset **6** and covers `payload_len`, `op_type`, `lsn` and
the payload. It deliberately excludes the `magic` and the `crc32` field itself. Covering
`payload_len` matters: a corrupted length must fail the checksum *before* the reader trusts it to
size the next read.

```text
crc32 = CRC32( file[frame_start + 6 .. frame_start + 19 + payload_len] )
```

**Constants.**

| Constant | Value | Rationale |
| --- | --- | --- |
| `MAGIC` | `0x4C 0x58` (`u16` LE `0x4C58`) | Cheap resync / torn-tail detection |
| `HEADER_LEN` | `19` | `2 + 4 + 4 + 1 + 8` |
| `MAX_PAYLOAD_LEN` | `67_108_864` (64 MiB) | Bounds allocation from a corrupt length |
| `MAX_FRAME_LEN` | `67_108_883` | `19 + 64 MiB` |
| `MAX_TEXT_LEN` | `16_777_216` (16 MiB) | Validation limit for indexed BM25 text |
| `MAX_DIM` | `4096` | Validation limit |
| `MAX_META_LEN` | `1_048_576` (1 MiB) | Validation limit |
| `FIRST_LSN` | `1` | `0` is reserved for "no writes" |

The first two constants are exported by `locusdb-core` as `WAL_MAGIC: u16 = 0x4C58` and
`WAL_HEADER_LEN: usize = 19`. The op byte decodes to `WalOp`:

| Byte | `WalOp` variant | Meaning |
| --- | --- | --- |
| `0x01` | `WalOp::Insert` | Insert or overwrite a point record (upsert) |
| `0x02` | `WalOp::Delete` | Tombstone-delete a point by external ID |
| `0x03` | `WalOp::Checkpoint` | Snapshot checkpoint marker |
| other | — | `LocusError::CorruptWal` (unknown opcode) |

**Invariants.**

1. `lsn` is strictly increasing within a WAL file and never reused across generations.
2. A frame is written with a single `write_all` of the full `19 + N` bytes; partial writes are
   handled by the loop, not by emitting a second frame.
3. `payload_len` must equal the exact payload size implied by `op_type`; a mismatch is
   corruption, not a recoverable condition.
4. Frames are only acknowledged after `fsync` of the WAL file descriptor (§6).

---

## 3. Payload Encoding

Every payload begins with a 1-byte `payload_version` so the op encoding can evolve without
changing the frame layout. Version `0x01` is defined below. A reader that encounters an unknown
version must refuse to replay that frame (and report the LSN) rather than guess.

`WalStorage` treats `WalEntry.payload` as opaque bytes; the encodings below are the
collection-layer v1 payloads for each `WalOp`. Types referenced here (`ExternalId = u64`,
`InternalId = u32`, `Metadata = BTreeMap<String, MetadataValue>`) are defined in
`locusdb-core::types`.

### 3.1 `0x01` — Insert / Upsert (`WalOp::Insert`)

```text
 offset        size          field
 ────────────  ────────────  ────────────────────────────────────────────────────────────
  0             1            payload_version = 0x01
  1             1            flags            bit0 = has_metadata, bit1 = has_text,
                                                bit2 = pre_normalized
                                                (all other bits reserved, must be 0)
  2             2            dim              u16 LE, 1..=4096, must equal collection dim
  4             8            external_id      u64 LE (`PointRecord::id: ExternalId`)
 12             dim*4         vector           f32 LE per component, row-major, no padding
 12 + dim*4     4            meta_len         u32 LE, 0..=1 MiB
 ...            meta_len     metadata         deterministic CBOR map; empty if meta_len = 0
 ...            4            text_len         u32 LE, 0..=16 MiB
 ...            text_len     text             UTF-8 source text for BM25; empty if text_len = 0
```

Total payload length:

```text
N = 20 + (dim * 4) + meta_len + text_len
```

`flags` is advisory for the ingest path: `has_metadata` must agree with `meta_len > 0`,
`has_text` with `text_len > 0`, and `pre_normalized` tells the ingest path that a cosine
collection can skip re-normalization.

**Metadata encoding (CBOR).** Deterministic CBOR (RFC 8949 §4.2): definite-length map with keys
sorted bytewise (matching `Metadata = BTreeMap<String, MetadataValue>`). Values encode as:
`MetadataValue::String` → text string, `Int64` → integer, `Float64` → float64, `Bool` → simple
value, `Tags` → definite-length array of text strings.

### 3.2 `0x02` — Delete (`WalOp::Delete`)

```text
 offset        size          field
 ────────────  ────────────  ────────────────────────────────────────────────────────────
  0             1            payload_version = 0x01
  1             1            flags            bit0 = hard_delete (purge, no tombstone)
                                                (reserved otherwise, must be 0)
  2             2            reserved         must be 0
  4             8            external_id      u64 LE
```

```text
N = 12
```

Deletes are **idempotent**: replaying a delete for an already-absent id is a no-op, not an
error. Soft deletes set a bit in the liveness `RoaringBitmap`; hard deletes additionally clear
the id→row mapping and schedule the row for reuse by the next snapshot generation.

### 3.3 `0x03` — Checkpoint (`WalOp::Checkpoint`)

A checkpoint frame is a **commit marker**, not data. It records which snapshot the writer
rotated to, so recovery can validate that the WAL it is replaying belongs to the expected
generation.

```text
 offset        size          field
 ────────────  ────────────  ────────────────────────────────────────────────────────────
  0             1            payload_version = 0x01
  1             1            flags            reserved, must be 0
  2             2            reserved         must be 0
  4             8            snapshot_lsn     u64 LE, highest LSN fully contained in snapshot
 12             8            generation       u64 LE, snapshot generation number
 20             2            name_len         u16 LE, 1..=200
 22             name_len     snapshot_name    UTF-8 file name, no path separators
 22+name_len    4            snapshot_crc32   u32 LE, CRC of the whole snapshot file
 26+name_len    8            live_count       u64 LE, informational (recovery cross-check)
```

```text
N = 34 + name_len
```

Replay **skips** checkpoint frames. They exist so that a WAL whose snapshot was lost can be
diagnosed precisely ("WAL expects snapshot generation 7 with CRC X, found generation 6") instead
of silently replaying onto the wrong base.

---

## 4. Worked Example

Insert (`WalOp::Insert`) with `external_id = 7`, `dim = 3`, `vector = [1.0, 2.0, 3.0]`, no
metadata, no text, `lsn = 42`:

```text
payload (32 bytes):
01              payload_version
00              flags (no metadata, no text, not pre-normalized)
03 00           dim = 3
07 00 00 00 00 00 00 00   external_id = 7 (u64 LE)
00 00 80 3F     1.0f32
00 00 00 40     2.0f32
00 00 40 40     3.0f32
00 00 00 00     meta_len = 0
00 00 00 00     text_len = 0

frame (51 bytes), crc32 = 0x8DF6DB2A:
offset  0: 4C 58                          magic "LX"
offset  2: 2A DB F6 8D                    crc32 LE (0x8DF6DB2A)
offset  6: 20 00 00 00                    payload_len = 32
offset 10: 01                             op_type = 0x01 Insert (WalOp::Insert)
offset 11: 2A 00 00 00 00 00 00 00        lsn = 42
offset 19: 01 00 03 00 07 00 00 00
           00 00 00 00 00 00 80 3F
           00 00 00 40 00 00 40 40
           00 00 00 00 00 00 00 00
```

Full hex (51 bytes):

```text
4C 58 2A DB F6 8D 20 00 00 00 01 2A 00 00 00 00 00 00 00
01 00 03 00 07 00 00 00 00 00 00 00 00 00 80 3F 00 00 00 40
00 00 40 40 00 00 00 00 00 00 00 00
```

Verification (any language):

```python
import struct, zlib

buf = bytes.fromhex(
    "4C582ADBF68D20000000012A00000000000000010003000700000000000000"
    "0000803F00000040000040400000000000000000"
)
magic, crc, n, op, lsn = struct.unpack("<2sIIBQ", buf[:19])
assert magic == b"LX" and op == 0x01 and lsn == 42
assert n == len(buf) - 19 == 32 and len(buf) == 51
assert zlib.crc32(buf[6:]) & 0xFFFFFFFF == crc   # 0x8DF6DB2A
```

---

## 5. Snapshot Format (`.locus`)

A snapshot is a **single self-describing file**: a 4 KiB header, then 64-byte-aligned sections,
then a 32-byte trailer. It contains no pointers, so it can be `mmap`'d and used in place on any
machine with the same endianness.

### 5.1 Header (4096 bytes)

```text
 offset  size  field            notes
 ──────  ────  ───────────────  ─────────────────────────────────────────────────────────
   0      8    magic            "LXSNAP01"
   8      4    version          u32 LE = 1
  12      4    header_len       u32 LE = 4096
  16      8    lsn              u64 LE, highest LSN included in this snapshot
  24      8    generation       u64 LE
  32      4    dim              u32 LE, 1..=4096
  36      1    metric           0x00 cosine, 0x01 dot (negative IP), 0x02 l2
  37      1    quant            bitmask: 0x01 FP32, 0x02 SQ8, 0x04 Binary present
  38      2    flags            reserved, must be 0
  40      8    live_count       u64 LE
  48      8    tombstone_count  u64 LE
  56      4    section_count    u32 LE, 1..=63
  60      4    reserved         must be 0
  64     32×63 section table    entries, zero-filled after section_count
2080   2016    reserved         must be 0
```

Section table entry (32 bytes, starting at offset 64):

```text
 offset  size  field        notes
 ──────  ────  ───────────  ─────────────────────────────────────────────────────────────
   0      4    section_id   see §5.2
   4      1    elem_type    0x01 f32, 0x02 i8/u8, 0x03 u32, 0x04 u64, 0x05 u8 (bytes),
                            0x06 CBOR, 0x07 Roaring-serialized, 0x08 graph struct
   5      1    flags        bit0 = mmap-required, bit1 = pageable (madvise DONTNEED ok)
   6      2    reserved     must be 0
   8      8    offset       u64 LE, absolute file offset, **multiple of 64**
  16      8    byte_len     u64 LE
  24      8    count        u64 LE, element count (rows, nodes, bytes)
```

For vector sections, the row stride is derived, never stored:

```text
row_stride = byte_len / count        // must divide exactly, must be a multiple of 64
```

### 5.2 Section IDs

| ID | Name | elem_type | Contents |
| --- | --- | --- | --- |
| `0x01` | `IDS_OFFSETS` | `u64` | `count+1` offsets into `IDS_BLOB` (prefix-sum, last = blob length) |
| `0x02` | `IDS_BLOB` | `u8` | Concatenated UTF-8 ids, byte-exact |
| `0x03` | `VEC_FP32` | `f32` | Canonical slab, `dim` f32 per row, 64 B aligned rows |
| `0x04` | `VEC_SQ8` | `u8` | Quantized slab, `dim` bytes per row, 64 B aligned rows |
| `0x05` | `VEC_BQ1` | `u8` | Bit-packed sign codes, `ceil(dim/8)` bytes per row, 64 B aligned |
| `0x06` | `SQ8_PARAMS` | `f32` | `2 × dim` f32: per-dim `scale`, `bias` (`x ≈ q*scale + bias`) |
| `0x07` | `GRAPH_LEVELS` | `u8` | One level byte per node |
| `0x08` | `GRAPH_ADJ_L0` | `u32` | Level-0 adjacency, `M0` u32 per node (`0xFFFFFFFF` = empty slot) |
| `0x09` | `GRAPH_ADJ_UP` | `u32` | Upper-level adjacency, `M` u32 per node per level, level-major |
| `0x0A` | `GRAPH_META` | `u8` | 32 B: entry_point u32, max_level u32, M u32, M0 u32, reserved |
| `0x0B` | `TOMBSTONES` | `u8` | Portable Roaring serialization (liveness bitmap) |
| `0x0C` | `METADATA` | `u8` | CBOR array, one map per live row, in row order |
| `0x0D` | `BM25_TERMS` | `u8` | Sorted term dictionary (front-coded) |
| `0x0E` | `BM25_POSTINGS` | `u8` | Delta + varint postings, doc-id ascending, block-max table |
| `0x0F` | `BM25_STATS` | `u64` | Per-term doc freq + collection length stats |

Sections not present are simply absent from the table; `quant` tells the reader which vector
tiers to expect. A reader must reject a snapshot that is missing `IDS_OFFSETS`, `IDS_BLOB`,
`VEC_FP32`, or `GRAPH_META`.

### 5.3 Vector slab layout

```text
VEC_FP32 section:
  offset          = S, where S % 64 == 0
  row_stride      = round_up(dim * 4, 64)
  row i address   = S + i * row_stride
  row i payload   = dim f32 LE, then (row_stride - dim*4) zero padding

  i = 0        i = 1                    i = n-1
  ┌──────────┐ ┌──────────┐            ┌──────────┐
  │ dim × f32│ │ dim × f32│    ...     │ dim × f32│   each row starts on a 64 B boundary
  └──────────┘ └──────────┘            └──────────┘
  |<-- row_stride (multiple of 64) --->|
```

`VEC_SQ8` uses `row_stride = round_up(dim, 64)`; `VEC_BQ1` uses
`row_stride = round_up(ceil(dim / 8), 64)`.

Why the padding: it makes every row naturally aligned for 32-byte AVX2 and 64-byte AVX-512
loads, guarantees a row never straddles a cache line pair, and keeps the `mmap` page mapping
arithmetic trivial. Overhead is at most 63 bytes per row (<2% at `dim ≥ 32`).

### 5.4 Trailer (32 bytes, at EOF)

```text
 offset  size  field        notes
 ──────  ────  ───────────  ─────────────────────────────────────────────────────────────
   0      8    magic        "LXEND001"
   8      4    crc32        u32 LE, CRC of bytes [0, trailer_offset)
  12      4    reserved     must be 0
  16      8    file_len     u64 LE, must equal actual file size
  24      8    reserved     must be 0
```

### 5.5 Validation order

1. File size `>= 4096 + 32`.
2. Header magic, `version`, `header_len`, `dim`, `metric`, `quant`, `section_count`.
3. Trailer magic and `file_len == actual size`.
4. Trailer CRC over the whole body (this is the expensive check, ~GB/s with `crc32fast`; it can
   be skipped with `--fast-start` and deferred to a background scrub).
5. Every section: `offset % 64 == 0`, `offset + byte_len <= trailer_offset`, no overlaps,
   `byte_len / count` exact for vector sections.
6. `IDS_OFFSETS` monotonic, `last == IDS_BLOB.byte_len`.

Any failure demotes the snapshot; recovery falls back to generation `N-1` and replays the WAL.

---

## 6. Write Path and Durability Contract

### 6.1 Group commit

```text
writer task                          WAL fd
───────────                          ──────
batch = collect(max 1024 rows | 4 MiB)
lock(write)
for row in batch: append frame  ───►  write_all(19+N)   (buffered)
fsync(fd)                   ───►  flush to stable storage
apply to memory
unlock(write)
ack batch
```

- `WalStorage::sync` calls `fsync` on the WAL descriptor, and `WalStorage::append_batch` issues
  one sync for the whole batch. `CollectionConfig::wal_sync_on_write` (default `true`) controls
  whether each append syncs before returning; disabling it is for tests only.
- The acknowledgement is emitted **after** `fsync` returns, so the contract is
  "acknowledged ⇒ durable". A crash before the sync loses the batch, which was never acked.
- `fdatasync` is a valid future optimization when the file is preallocated; v1 specifies `fsync`
  so behavior is identical across Linux, macOS, and Windows.
- Throughput scales with batch size: `rows/s ≈ batch_rows / fsync_latency`.

### 6.2 Checkpoint

```text
1. quiesce writes (writer takes the lock, no new batches admitted)
2. gen' = gen + 1
3. write snapshot.<gen'>.tmp  (sections + trailer), fsync
4. rename snapshot.<gen'>.tmp -> snapshot.<gen'>.locus
5. fsync(dir)
6. create wal.<gen'>.wal, fsync
7. append Checkpoint frame to wal.<gen> with (snapshot_lsn, gen', name, crc)
8. fsync(wal.<gen>)
9. write MANIFEST.tmp -> fsync -> rename -> fsync(dir)
10. resume writes on wal.<gen'>
11. after readers of gen drain: unlink snapshot.<gen> and wal.<gen>
```

Step 9 is the commit point: before it, the old generation is authoritative; after it, the new
one is. A crash anywhere in 1–8 leaves a harmless orphan file that startup cleans up.

---

## 7. Crash Recovery State Machine

```text
                    ┌──────────────┐
                    │   STARTUP    │
                    └──────┬───────┘
                           ▼
                  ┌─────────────────┐   lock held by another pid
                  │ ACQUIRE_LOCK    │──────────────────────────► FAIL (AlreadyOpen)
                  └────────┬────────┘
                           ▼
                  ┌─────────────────┐   missing/unreadable
                  │ LOAD_MANIFEST   │──────────────┐
                  └────────┬────────┘              │
                           ▼                       ▼
                  ┌─────────────────┐      ┌──────────────────┐
                  │ VALIDATE_SNAP   │ fail │ SCAN_FOR_NEWEST  │
                  └────────┬────────┘─────►│ (fallback)       │
                           │ ok            └────────┬─────────┘
                           ▼                        │
                  ┌─────────────────┐◄──────────────┘
                  │  MAP_SNAPSHOT   │
                  └────────┬────────┘
                           ▼
                  ┌─────────────────┐
                  │   SCAN_WAL      │  frame-by-frame CRC validation
                  └────────┬────────┘
             valid         │            invalid / short / zero-tail
                    ┌──────┴───────────┐
                    ▼                  ▼
             ┌──────────────┐ ┌──────────────────┐
             │    REPLAY    │ │ TRUNCATE_TORN    │
             │ lsn > snap   │ │ at last_good_off │
             └──────┬───────┘ └────────┬─────────┘
                    │                  │
                    └────────┬─────────┘
                             ▼
                    ┌─────────────────┐
                    │      READY      │  resume at last_lsn + 1
                    └─────────────────┘
```

### 7.1 Frame scan

```text
last_good   = 0
last_lsn    = snapshot.lsn
offset      = 0
while offset + 19 <= file_len:
    magic = file[offset .. offset+2]
    if magic != "LX":
        if all_zero(file[offset .. file_len]): -> TORN_TAIL at last_good
        else:                                   -> CORRUPT at offset
    crc, n, op, lsn = parse header
    if n > MAX_PAYLOAD_LEN:            -> CORRUPT at offset
    if offset + 19 + n > file_len:     -> TORN_TAIL at last_good
    if crc32(file[offset+6 .. offset+19+n]) != crc:
                                       -> TORN_TAIL at last_good   (tail)
                                       -> CORRUPT at offset        (if valid frames follow)
    if lsn <= last_lsn:                -> CORRUPT (non-monotonic LSN)
    if op not in {1,2,3}:              -> CORRUPT at offset
    last_good = offset + 19 + n
    last_lsn  = lsn
    offset    = last_good
if offset != file_len:                 -> TORN_TAIL at last_good (dangling < 19 bytes)
```

### 7.2 Torn-write taxonomy

| Observation | Diagnosis | Action |
| --- | --- | --- |
| Fewer than 19 bytes remain | Partial header write | Truncate at `last_good` |
| Magic mismatch, rest of file all zero | Filesystem zero-fill after crash | Truncate at `last_good` |
| Magic mismatch, non-zero bytes follow | Real corruption (bit rot, wrong file) | Refuse to start; `--repair` truncates |
| `payload_len` exceeds 64 MiB or frame exceeds EOF | Torn payload / corrupt length | Truncate at `last_good` |
| CRC mismatch on the final frame | Torn payload | Truncate at `last_good` |
| CRC mismatch with valid frames after it | Mid-file corruption | Refuse to start; `--repair` required |
| Valid CRC but non-monotonic LSN | WAL from a different generation appended | Refuse to start |

`SIGKILL` deserves a note: killing the process does **not** lose page-cache data, so a `SIGKILL`
mid-write typically leaves a *complete* frame that was never acknowledged. Replay applies it,
which is safe because all operations are idempotent (last-write-wins upsert, idempotent delete).
Power loss is the case that produces genuine torn tails, and that is what the CRC + truncation
path handles.

### 7.3 Truncation

```text
ftruncate(wal_fd, last_good)
fsync(wal_fd)
fsync(dir)
```

Truncation is only ever at a frame boundary, never mid-frame, and the WAL is never rewritten in
place. After truncation the file is byte-identical to a WAL that was cleanly closed at that
point, so the operation is idempotent under a crash during recovery.

### 7.4 Replay

```text
for frame in replay_from(snapshot.lsn + 1):
    if frame.lsn <= snapshot.lsn: continue          // already in the base image
    match frame.op:
        Insert     -> if external_id exists: overwrite row, bump version
                      else: append row, assign InternalId, insert id
        Delete     -> set tombstone bit; clear id map (hard delete also frees row)
        Checkpoint -> validate (generation, snapshot_lsn, crc); no state change
    state.lsn = frame.lsn
```

Replay runs **without** taking the query lock (there are no queries yet), builds the HNSW and
BM25 structures in bulk, and only then publishes the collection. For large WALs, replay is
parallelized by id partition with a deterministic merge by `(lsn, id)` so the final state is
identical to serial replay.

`WalStorage::replay_from(from_lsn)` implements the scan + replay for `entry.lsn >= from_lsn`,
stopping cleanly at a truncated tail after validating magic and CRC32. `truncate_before(lsn)`
drops WAL segments strictly older than `lsn` once a checkpoint has made them redundant.

### 7.5 MANIFEST format (512 bytes)

```text
 offset  size  field              notes
 ──────  ────  ─────────────────  ───────────────────────────────────────────────────────
   0      8    magic              "LXMAN001"
   8      4    version            u32 LE = 1
  12      4    reserved           must be 0
  16      8    generation         u64 LE
  24      8    snapshot_lsn       u64 LE
  32      8    snapshot_size      u64 LE, bytes
  40      4    snapshot_crc32     u32 LE, CRC of the snapshot file
  44      4    reserved           must be 0
  48      2    snapshot_name_len  u16 LE
  50      2    wal_name_len       u16 LE
  52      4    reserved           must be 0
  56    200    snapshot_name      UTF-8, NUL-padded, no path separators
 256    200    wal_name           UTF-8, NUL-padded, no path separators
 456     52    reserved           must be 0
 508      4    crc32              u32 LE, CRC of bytes [0, 508)
```

If the MANIFEST fails validation, startup scans the directory for the highest-generation
`snapshot.*.locus` that passes §5.5, replays the matching WAL, and rewrites the MANIFEST. This is
the "manifest lost" recovery path and is why snapshot names are self-describing.

---

## 8. Reference Structures

Non-normative; included to make the byte layout unambiguous.

```rust
#[repr(C, packed)]
pub struct FrameHeader {
    pub magic: [u8; 2],      // 0x4C 0x58
    pub crc32: u32,          // LE
    pub payload_len: u32,    // LE
    pub op_type: u8,
    pub lsn: u64,            // LE
}                            // size_of == 19

pub const OP_UPSERT: u8 = 0x01;
pub const OP_DELETE: u8 = 0x02;
pub const OP_CHECKPOINT: u8 = 0x03;
```

> Do not derive `Deserialize` on `FrameHeader` directly: the struct is packed, so field
> references are unaligned. Read the 19 bytes into an array and decode with
> `u32::from_le_bytes` / `u64::from_le_bytes`.

---

## 9. Compatibility Rules

1. **Additive only within a version.** New op types may be added; existing op codes and payload
   layouts are frozen. Unknown op types are a hard error, not a skip.
2. **`payload_version` gates payload evolution**, independent of the file version. A v1 reader
   rejects a v2 payload for an op it understands rather than misparsing it.
3. **Snapshot `version` gates the header/section table.** A newer major version is refused;
   section IDs are append-only.
4. **Endianness is fixed little-endian.** Snapshots are not portable to big-endian hosts without
   a byte-swapping pass, which v1 does not implement.
5. **CRC variant is frozen.** Changing the polynomial or coverage would silently invalidate
   every existing file, so it is part of the format identity.

---

## 10. Operational Notes

- **WAL size** is bounded by `checkpoint_interval` (default: 256 MiB or 5 minutes, whichever
  comes first). A checkpoint rotates the generation rather than rewriting the WAL.
- **Disk-full behaviour**: a write that cannot be appended is rejected before the lock is
  released and before acknowledgement; the engine never truncates a valid WAL to make room.
- **Scrubbing**: `locusdb scrub <data-dir>` runs §5.5 and §7.1 without starting the engine, and
  reports the first bad offset. Useful before/after copying a data directory.
- **Backup**: copy `MANIFEST`, the referenced `snapshot.*.locus`, and `wal.*.wal` while the engine
  is stopped, or take a filesystem snapshot. A live copy of a growing WAL may end in a torn tail,
  which recovery handles, but it may also miss frames written during the copy.

# ATLAS Packer - Draft Technical Specification

> **Status (2026-12-31):** This document is a design specification for 2-bit ternary payload packing. This repository now includes a minimal reference `atlas_packer.py` (synthetic benchmark / roundtrip) that implements the payload packing described here. The BitNet fork also contains an experimental [`utils/atlas_ternary_packer.py`](https://github.com/xxxn3m3s1sxxx/BitNet/blob/main/utils/atlas_ternary_packer.py).

## Overview

Bit-packing scheme for tensors whose values have already been mapped to ternary states `{-1, 0, +1}`.

## Encoding (4 states -> 2 bits)

Mapping one ternary symbol to a 2-bit code:

```text
-1         -> 0b00
 0         -> 0b01
+1         -> 0b10
(reserved) -> 0b11
```

`0b11` is currently decoded to `0` by the reference implementation (reserved/unused). Padding uses ternary `0` (`0b01`), not `0b11`, and `unpack_ternary(..., count)` truncates padding back to the original length.

## Packing

Pack **4 symbols into 1 byte** (8 bits total, 2 bits per symbol):

```text
byte = code(v0) | (code(v1) << 2) | (code(v2) << 4) | (code(v3) << 6)
```

Equivalently, four codes per byte = `0.25 bytes/symbol = 2 bits/symbol`. Lengths not divisible by 4 are zero-padded (ternary `0` -> `0b01`) up to a multiple of 4; the original length is passed to `unpack_ternary` so unpacking truncates padding.

### Critical implementation detail: store 1 byte, not a 32-bit word

An early pre-D2 inline draft (`workflows/heartbeat.yml`, historical) wrote `struct.pack('<I', bits)` per 4 symbols. `<I` emits a **4-byte unsigned integer**, turning 4 symbols into 4 bytes (**8 bits/symbol**) instead of 1 byte (**2 bits/symbol**). Packing must store one byte per 4 codes (e.g. `bytearray.append(byte)` / `struct.pack('<B', bits)` / `np.uint8`).

**Current verified state (master):** `workflows/heartbeat.yml` and `workflows/bitnet-test.yml` are reference drafts under `workflows/` (not `.github/workflows/`, so not executed by GitHub Actions). Their current inline Python uses 2-bit payload packing (1 byte per 4 codes), imports/checks `atlas_packer.py`, and the extracted inline blocks run with exit code 0 on master. The historical pre-D2 4-byte `<I` / `ratio >= 3.9` behavior is fixed.

## Payload Arithmetic (raw weights only, excluding scales/headers)

For **1.58 billion** ternary values (`1.58 * 10^9` weights):

| Source / target representation | Size for 1.58B weights | Ratio |
|---|---:|---|
| Float32 source (`4` bytes/weight) | `6.32 GB` | - |
| Float16 / BF16 source (`2` bytes/weight) | `3.16 GB` | - |
| True 2-bit packed (`0.25` bytes/weight) | `0.395 GB` | **16x** smaller than FP32, **8x** smaller than FP16 |

Corresponding reduction in raw weight buffer size:
- vs FP32: `1 - 0.395 / 6.32 = 93.75%`
- vs FP16: `1 - 0.395 / 3.16 = 87.5%`

Historical pre-D2 draft note: earlier draft code claimed `4x` / `75%` against FP32 and packed 4 bytes per 4 symbols (`struct.pack('<I', ...)`, `8 bits/value`). Those numbers matched each other but not 2-bit payload packing. Current reference code and workflow drafts use 2-bit payload packing (4 values/byte, 16x vs FP32 payload-only).

End-to-end model file or VRAM savings also depend on scales, quantization metadata, tensor alignment and runtime kernels; this table covers **only the raw ternary weight payload**.

## Lossless Packing vs. Lossy Quantization

- `unpack_ternary(pack_ternary(t), len(t))` is **lossless** when `t` already contains only `{-1, 0, +1}`.
- `quantize_ternary(w)` maps arbitrary floats to `{-1, 0, +1}` (default threshold `0.1`) and is **lossy**: original magnitudes (e.g. `0.42`) cannot be recovered from `1`. A round-trip check must therefore compare unpacked values against `quantize_ternary(w)` to validate bit-packing, not claim lossless reconstruction of original floats.

## Python API (local module in this repository)

The local reference module is [`atlas_packer.py`](../atlas_packer.py) in this repository root:

```python
from atlas_packer import quantize_ternary, pack_ternary, unpack_ternary, compression_ratio_fp32

# 1. Map floats to ternary {-1, 0, +1} (lossy quantization step)
ternary = quantize_ternary(weights, threshold=0.1)

# 2. Pack ternary values to payload bytes (2 bits/value, lossless w.r.t. ternary)
packed = pack_ternary(ternary)

# 3. Unpack back to int8 ternary array of original length
restored_ternary = unpack_ternary(packed, len(ternary))

# 4. Payload-only ratio vs FP32
ratio = compression_ratio_fp32(len(ternary), packed)
```

Signatures / behavior:
- `quantize_ternary(values, threshold: float = 0.1) -> np.ndarray` returns `np.int8` in `{-1, 0, +1}`. `threshold` must be `>= 0` (otherwise `ValueError`). Comparisons are strict (`> threshold` / `< -threshold`).
- `pack_ternary(values: Iterable[int]) -> bytes` returns payload bytes (4 values/byte). It accepts integer values in `{-1, 0, +1}` (`numbers.Integral`, excluding `bool`/`np.bool_`); floats, strings, booleans and out-of-range integers raise `ValueError("non-ternary value: ...")` before packing. Use `quantize_ternary` first for float weights.
- `unpack_ternary(data: bytes | bytearray | memoryview, count: int) -> np.ndarray` returns `np.int8` of length `count`. `data` must be bytes-like (`bytes`, `bytearray`, `memoryview`), otherwise `ValueError`. `count` must be a non-negative integer (not bool, not a non-Integral type) and payload must contain at least `ceil(count/4)` bytes; otherwise `ValueError`. Code `0b11` decodes to `0`.
- `compression_ratio_fp32(original_count: int, packed: bytes | bytearray | memoryview) -> float` returns `(original_count * 4) / len(packed)`. `packed` must be bytes-like and non-empty; `original_count` must be a positive integer (not bool). Otherwise `ValueError`.

The external BitNet fork's `utils/atlas_ternary_packer.py` is a separate prototype (not part of this repository).

## CLI (runnable)

Real, runnable CLI in this repository:

```bash
python atlas_packer.py benchmark synthetic --count 10 --seed 0
```

Example output (captured on 2026-12-31):

```text
source=synthetic count=10 dtype=float32
payload_bytes=3 original_bytes=40
compression_vs_fp32=13.33x
roundtrip=ok
```

Notes:
- `benchmark` is the only CLI subcommand. There is **no** `pack` CLI subcommand (`python atlas_packer.py pack ...` exits with argparse error / non-zero exit code); use the Python `pack_ternary(...)` API for packing.
- `--count` must be `>= 1` and `--seed` must be a non-negative integer; invalid count/seed/source exits with code `2` and a clear error message (no traceback).

# ATLAS Packer — Draft Technical Specification

> **Status (2026-12-31):** This document is a **design specification**, not documentation of an installed package in this repository. The Python module name `atlas_packer` used below is the intended API name; **`atlas_packer.py` is not present in this repository**. An experimental implementation of these three functions lives in the [`BitNet` fork](https://github.com/xxxn3m3s1sxxx/BitNet) at [`utils/atlas_ternary_packer.py`](https://github.com/xxxn3m3s1sxxx/BitNet/blob/main/utils/atlas_ternary_packer.py).

## Overview

Bit-packing scheme for tensors whose values have already been mapped to ternary states `{-1, 0, +1}`.

## Encoding (4 states → 2 bits)

Mapping one ternary symbol to a 2-bit code:

```text
-1        → 0b00
 0        → 0b01
+1        → 0b10
(reserved)→ 0b11
```

## Packing

Pack **4 symbols into 1 byte** (8 bits total, 2 bits per symbol):

```text
byte = code(v0) | (code(v1) << 2) | (code(v2) << 4) | (code(v3) << 6)
```

Equivalently, four codes per byte = `0.25 bytes/symbol = 2 bits/symbol`. Lengths not divisible by 4 can be zero-padded (ternary `0` → `0b01`) up to a multiple of 4, with the original length stored alongside the buffer so unpacking can truncate back to the exact length.

### Critical implementation detail: store 1 byte, not a 32-bit word

An early inline draft (`workflows/heartbeat.yml`) wrote `struct.pack('<I', bits)` per 4 symbols. `<I` emits a **4-byte unsigned integer**, turning 4 symbols into 4 bytes (**8 bits/symbol**) instead of 1 byte (**2 bits/symbol**). Packing with `dtype=np.uint8` (as in the fork's `pack_ternary`) or `struct.pack('<B', bits)` is required to actually store 2 bits per symbol.

## Payload Arithmetic (raw weights only, excluding scales/headers)

For **1.58 billion** ternary values (`1.58 × 10^9` weights):

| Source / target representation | Size for 1.58B weights | Ratio |
|---|---:|---|
| Float32 source (`4` bytes/weight) | `6.32 GB` | — |
| Float16 / BF16 source (`2` bytes/weight) | `3.16 GB` | — |
| True 2-bit packed (`0.25` bytes/weight) | `0.395 GB` | **16×** smaller than FP32, **8×** smaller than FP16 |

Corresponding reduction in raw weight buffer size:
- vs FP32: `1 - 0.395 / 6.32 = 93.75%`
- vs FP16: `1 - 0.395 / 3.16 = 87.5%`

Earlier tables in this document claimed `4x compression` and `75%` savings (`Compression: 4x`, `VRAM savings: 75%`) next to 2-bit packing. Internally `4x` and `75%` match each other (`1/4` remaining = `75%` reduction), **but** a `4x` ratio against Float32 corresponds to **8 bits per weight** (1 byte/weight), not 2 bits. That matches the early draft test code: `workflows/heartbeat.yml` packed with 4-byte `struct.pack('<I', ...)` and computed `compression = 16 / len(packed)  # 4 values * 4 bytes / packed size` -> `16 / 4 = 4x`, and `workflows/bitnet-test.yml` asserted `ratio >= 3.9` against a `float32` array. End-to-end model file or VRAM savings also depend on scales, quantization metadata, tensor alignment and runtime kernels; this table covers **only the raw ternary weight payload**.

## Lossless Packing vs. Lossy Quantization

- `unpack_ternary(pack_ternary(t))` is **lossless** when `t` already contains only `{-1, 0, +1}`.
- `quantize_ternary(w)` maps arbitrary floats to `{-1, 0, +1}` (thresholded at `±0.1` in the reference script) and is **lossy**: original magnitudes (e.g. `0.42`) cannot be recovered from `1`. A round-trip check must therefore compare unpacked values against `quantize_ternary(w)` to validate the bit-packing, **not** claim lossless reconstruction of `w`.

## Intended Usage (API specification — module not shipped in this repo)

If a module implementing the API below is available on `PYTHONPATH` (such as `utils/atlas_ternary_packer.py` in the `BitNet` fork, imported under its filename), the intended workflow is:

```python
from atlas_ternary_packer import quantize_ternary, pack_ternary, unpack_ternary

# 1. Map floats to ternary {-1, 0, +1} (lossy quantization step)
ternary = quantize_ternary(weights)

# 2. Pack ternary values to uint8 codes (2 bits/value, lossless w.r.t. ternary)
packed = pack_ternary(ternary)

# 3. Unpack back to int8 ternary array of original length
restored_ternary = unpack_ternary(packed, len(weights))
```

CLI invocation (`python atlas_packer.py pack ...` / `benchmark ...`) and `atlas_packer.py` benchmark commands from earlier drafts were placeholders and are **not runnable** from this repository as-is.

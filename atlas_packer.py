"""Minimal ternary packer reference for atlas-nomad-research.

Payload-only 2-bit packing: 4 ternary values per byte.
Mapping (2-bit): -1 -> 0b00, 0 -> 0b01, +1 -> 0b10, unused -> 0b11.
Bit layout: value i (within 4-value chunk) occupies bits (i*2) and (i*2+1).
Padding: chunks are padded with 0 to a multiple of 4 values; unpack() takes an
explicit count so padding is not confused with data.
"""

from __future__ import annotations

import argparse
import math
import numbers
import sys
from typing import Iterable

import numpy as np

TERNARY_TO_BITS = {-1: 0b00, 0: 0b01, 1: 0b10}
BITS_TO_TERNARY = {0b00: -1, 0b01: 0, 0b10: 1, 0b11: 0}


def quantize_ternary(values: np.ndarray, threshold: float = 0.1) -> np.ndarray:
    """Quantize numeric values to ternary {-1, 0, +1}.

    `threshold` must be a finite, non-bool numeric value >= 0. Values > threshold
    become +1, values < -threshold become -1, and values in between (including
    exact +/-threshold) become 0.
    """
    if isinstance(threshold, bool) or not isinstance(threshold, numbers.Real):
        raise ValueError(f"threshold must be a finite non-bool numeric value >= 0 (got {threshold!r})")
    threshold = float(threshold)
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError(f"threshold must be >= 0 and finite (got {threshold!r})")
    arr = np.asarray(values)
    return np.where(arr > threshold, 1, np.where(arr < -threshold, -1, 0)).astype(np.int8)


def pack_ternary(values: Iterable[int]) -> bytes:
    """Pack ternary values into payload bytes (4 values per byte, 2 bits each).

    Accepts integer values in {-1, 0, +1} (numbers.Integral, excluding bool).
    Floats, strings, booleans, and out-of-range integers raise ValueError.
    Use `quantize_ternary` first for float weights.
    """
    raw = list(values)
    validated: list[int] = []
    for v in raw:
        if not (isinstance(v, numbers.Integral) and not isinstance(v, (bool, np.bool_)) and int(v) in (-1, 0, 1)):
            raise ValueError(f"non-ternary value: {v}")
        validated.append(int(v))
    arr = np.asarray(validated, dtype=np.int8)
    if arr.size == 0:
        return b""
    pad = (-arr.size) % 4
    if pad:
        arr = np.pad(arr, (0, pad), constant_values=0)
    out = bytearray()
    for i in range(0, len(arr), 4):
        byte = 0
        for j in range(4):
            v = int(arr[i + j])
            code = TERNARY_TO_BITS.get(v)
            if code is None:
                raise ValueError(f"non-ternary value: {v}")
            byte |= code << (j * 2)
        out.append(byte)
    return bytes(out)


def unpack_ternary(data: bytes, count: int) -> np.ndarray:
    """Unpack `count` ternary values from payload bytes.

    `count` must be a non-negative integer and payload must contain at least
    ceil(count/4) bytes. 2-bit code 0b11 decodes to 0 (reserved/unused; padding
    uses ternary 0 = 0b01).
    """
    if isinstance(count, bool) or not isinstance(count, numbers.Integral):
        raise ValueError(f"count must be a non-negative integer (got {count!r})")
    count = int(count)
    if count < 0:
        raise ValueError("count must be >= 0")
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError(f"data must be bytes-like (got {type(data).__name__})")
    needed = (count + 3) // 4
    if len(data) < needed:
        raise ValueError(f"payload too short: need {needed} bytes for {count} values, got {len(data)}")
    out: list[int] = []
    for i in range(needed):
        byte = data[i]
        for j in range(4):
            code = (byte >> (j * 2)) & 0b11
            out.append(BITS_TO_TERNARY[code])
    return np.asarray(out[:count], dtype=np.int8)


def compression_ratio_fp32(original_count: int, packed: bytes | bytearray | memoryview) -> float:
    """Payload-only compression ratio vs FP32 (4 bytes/value)."""
    if isinstance(original_count, bool) or not isinstance(original_count, numbers.Integral):
        raise ValueError(f"original_count must be a positive integer (got {original_count!r})")
    original_count = int(original_count)
    if original_count < 1:
        raise ValueError(f"original_count must be >= 1 (got {original_count})")
    if not isinstance(packed, (bytes, bytearray, memoryview)):
        raise ValueError(f"packed must be bytes-like (got {type(packed).__name__})")
    if len(packed) == 0:
        raise ValueError("packed payload is empty")
    return (original_count * 4) / len(packed)


def _run_benchmark(source: str, count: int, seed: int) -> int:
    if source != "synthetic":
        print(f"[atlas_packer] unsupported source: {source} (use 'synthetic')", file=sys.stderr)
        return 2
    if isinstance(count, bool) or not isinstance(count, numbers.Integral) or count < 1:
        print(f"count must be >= 1 (got {count})", file=sys.stderr)
        return 2
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or seed < 0:
        print(f"seed must be a non-negative integer (got {seed!r})", file=sys.stderr)
        return 2
    rng = np.random.default_rng(seed)
    original = rng.choice(np.array([-1.0, 0.0, 1.0], dtype=np.float32), size=count)
    ternary = quantize_ternary(original)
    packed = pack_ternary(ternary)
    restored = unpack_ternary(packed, count)
    roundtrip_ok = bool(np.array_equal(ternary, restored))
    ratio = compression_ratio_fp32(count, packed)
    expected_bytes = (count + 3) // 4
    print(f"source=synthetic count={count} dtype=float32")
    print(f"payload_bytes={len(packed)} original_bytes={count * 4}")
    print(f"compression_vs_fp32={ratio:.2f}x")
    print(f"roundtrip={'ok' if roundtrip_ok else 'FAIL'}")
    if not roundtrip_ok:
        print("roundtrip check failed: restored values do not match quantized input", file=sys.stderr)
        return 1
    if len(packed) != expected_bytes:
        print(
            f"payload size mismatch: expected {expected_bytes} bytes for {count} values (2 bits/value, 4 values/byte), got {len(packed)}",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="atlas_packer.py", description="Minimal ternary 2-bit packer reference")
    sub = parser.add_subparsers(dest="cmd", required=True)
    bench = sub.add_parser("benchmark", help="Run synthetic benchmark (no GGUF/model file required)")
    bench.add_argument("source", nargs="?", default="synthetic", help="Data source: synthetic")
    bench.add_argument("--count", type=int, default=10000)
    bench.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.cmd == "benchmark":
        return _run_benchmark(args.source, args.count, args.seed)
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

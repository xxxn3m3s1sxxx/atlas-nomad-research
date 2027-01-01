from __future__ import annotations

import io
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import atlas_packer  # noqa: E402
from atlas_packer import (  # noqa: E402
    compression_ratio_fp32,
    pack_ternary,
    quantize_ternary,
    unpack_ternary,
)


def run_benchmark_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "atlas_packer.py", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5, 7, 61, 100, 1000])
@pytest.mark.parametrize("seed", [0, 1])
def test_roundtrip_quantize_pack_unpack_various_lengths(count: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    original = rng.choice(np.array([-1.0, 0.0, 1.0], dtype=np.float32), size=count)
    ternary = quantize_ternary(original)
    packed = pack_ternary(ternary)
    restored = unpack_ternary(packed, count)

    assert np.array_equal(ternary, restored)
    assert restored.dtype == np.int8
    assert len(restored) == count
    assert len(packed) == (count + 3) // 4


@pytest.mark.parametrize(
    ("value", "expected_code"),
    [
        (-1, 0b00),
        (0, 0b01),
        (1, 0b10),
    ],
)
def test_pack_ternary_bit_layout_lowest_two_bits(value: int, expected_code: int) -> None:
    packed = pack_ternary([value])
    assert len(packed) == 1
    assert (packed[0] & 0b11) == expected_code
    restored = unpack_ternary(packed, 1)
    assert restored.tolist() == [value]
    assert restored.dtype == np.int8


@pytest.mark.parametrize("bad_value", [2, 5])
def test_pack_ternary_rejects_non_ternary_values(bad_value: int) -> None:
    with pytest.raises(ValueError, match="non-ternary value"):
        pack_ternary([bad_value])


def test_compression_ratio_fp32_expected_value() -> None:
    assert compression_ratio_fp32(4, b"\x00") == 16.0


def test_compression_ratio_fp32_empty_payload_raises() -> None:
    with pytest.raises(ValueError, match="packed payload is empty"):
        compression_ratio_fp32(1, b"")


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5, 61, 100, 10000])
def test_cli_benchmark_valid_counts_succeed(count: int) -> None:
    expected_bytes = (count + 3) // 4
    proc = run_benchmark_cli("benchmark", "synthetic", "--count", str(count), "--seed", "0")
    assert proc.returncode == 0, proc.stderr
    assert "roundtrip=ok" in proc.stdout
    assert f"payload_bytes={expected_bytes}" in proc.stdout
    assert proc.stderr == ""


@pytest.mark.parametrize("count", [0, -5])
def test_cli_benchmark_invalid_count_returns_rc2_no_traceback(count: int) -> None:
    proc = run_benchmark_cli("benchmark", "synthetic", "--count", str(count))
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr
    assert f"count must be >= 1 (got {count})" in proc.stderr


def test_cli_benchmark_invalid_source_returns_rc2_no_traceback() -> None:
    proc = run_benchmark_cli("benchmark", "bogus", "--count", "4")
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr
    assert "unsupported source" in proc.stderr


def test_run_benchmark_rejects_oversized_payload_even_if_roundtrip_ok() -> None:
    real_pack = atlas_packer.pack_ternary

    def bloated_pack(values):  # type: ignore[no-untyped-def]
        packed = real_pack(values)
        return packed + b"\x00"

    stdout = io.StringIO()
    stderr = io.StringIO()
    with mock.patch.object(atlas_packer, "pack_ternary", side_effect=bloated_pack):
        with redirect_stdout(stdout), redirect_stderr(stderr):
            rc = atlas_packer._run_benchmark("synthetic", 5, 0)

    out = stdout.getvalue()
    err = stderr.getvalue()
    assert rc == 1
    assert "roundtrip=ok" in out
    assert "payload size mismatch" in err
    assert "expected 2 bytes" in err
    assert "got 3" in err


def test_run_benchmark_rejects_roundtrip_mismatch() -> None:
    def corrupted_unpack(data: bytes, count: int):  # type: ignore[no-untyped-def]
        original = unpack_ternary(data, count)
        corrupted = original.copy()
        if len(corrupted) == 0:
            return corrupted
        corrupted[0] = 1 if corrupted[0] != 1 else -1
        return corrupted

    stdout = io.StringIO()
    stderr = io.StringIO()
    with mock.patch.object(atlas_packer, "unpack_ternary", side_effect=corrupted_unpack):
        with redirect_stdout(stdout), redirect_stderr(stderr):
            rc = atlas_packer._run_benchmark("synthetic", 8, 0)

    out = stdout.getvalue()
    err = stderr.getvalue()
    assert rc == 1
    assert "roundtrip=FAIL" in out
    assert "roundtrip check failed" in err


def test_yaml_import_path_functions_work() -> None:
    # Sanity check matching the workflow import path.
    from atlas_packer import (  # local import on purpose
        compression_ratio_fp32 as ratio_fn,
        pack_ternary as pack_fn,
        quantize_ternary as quant_fn,
        unpack_ternary as unpack_fn,
    )

    original = np.array([-0.2, -0.01, 0.0, 0.02, 0.2, 1.0, -1.0, 0.5], dtype=np.float32)
    ternary = quant_fn(original)
    packed = pack_fn(ternary)
    restored = unpack_fn(packed, len(ternary))
    ratio = ratio_fn(len(ternary), packed)

    assert ternary.tolist() == [-1, 0, 0, 0, 1, 1, -1, 1]
    assert np.array_equal(restored, ternary)
    assert len(packed) == 2
    assert ratio == 16.0


# --- D3: input validation / contract tests (added) ---


def _expected_pack_bytes(values):
    # Independent formula (bit layout spec): 4 values per byte, 2 bits each.
    ternary_to_bits = {-1: 0b00, 0: 0b01, 1: 0b10}
    vals = list(values)
    pad = (-len(vals)) % 4
    vals = vals + [0] * pad
    out = bytearray()
    for i in range(0, len(vals), 4):
        b = 0
        for j in range(4):
            b |= ternary_to_bits[int(vals[i + j])] << (j * 2)
        out.append(b)
    return bytes(out)


@pytest.mark.parametrize(
    "bad_input",
    [
        [0.5, -0.5],
        [1.9],
        [1.0],
        [0.0],
        np.array([0.5, 0.0], dtype=np.float32),
        np.array([1.0, -1.0], dtype=np.float64),
    ],
)
def test_pack_ternary_rejects_floats(bad_input) -> None:
    with pytest.raises(ValueError, match="non-ternary value"):
        pack_ternary(bad_input)


@pytest.mark.parametrize(
    "bad_input",
    [
        [True],
        [False],
        [True, False],
        np.array([True, False]),
    ],
)
def test_pack_ternary_rejects_booleans(bad_input) -> None:
    with pytest.raises(ValueError, match="non-ternary value"):
        pack_ternary(bad_input)


@pytest.mark.parametrize("bad_input", ["1010", ["1", "0"]])
def test_pack_ternary_rejects_strings(bad_input) -> None:
    with pytest.raises(ValueError, match="non-ternary value"):
        pack_ternary(bad_input)


@pytest.mark.parametrize(
    "bad_input",
    [
        [2],
        [-2],
        [128],
        [-129],
        np.array([128], dtype=np.int64),
        np.array([255], dtype=np.uint8),
    ],
)
def test_pack_ternary_rejects_out_of_range_ints(bad_input) -> None:
    with pytest.raises(ValueError, match="non-ternary value"):
        pack_ternary(bad_input)


def test_pack_ternary_accepts_valid_integral_inputs_and_empty() -> None:
    assert pack_ternary([]) == b""
    assert pack_ternary([-1, 0, 1]) == pack_ternary(np.array([-1, 0, 1], dtype=np.int8))
    assert pack_ternary([-1, 0, 1]) == pack_ternary(np.array([-1, 0, 1], dtype=np.int64))
    gen = (v for v in [-1, 0, 1, -1])
    assert pack_ternary(gen) == pack_ternary([-1, 0, 1, -1])


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([1, 0, -1, 1], b"\x86"),
        ([-1, 0, 1, 0], b"\x64"),
        ([1], b"\x56"),
        ([-1], b"\x54"),
        ([0], b"\x55"),
    ],
)
def test_pack_ternary_gold_bytes_match_formula(values, expected) -> None:
    # Explicit gold literals AND independent formula (no tautology).
    assert _expected_pack_bytes(values) == expected
    assert pack_ternary(values) == expected


def test_pack_ternary_roundtrip_non_multiple_of_4() -> None:
    t = np.array([-1, 1, 0, 1, -1], dtype=np.int8)
    packed = pack_ternary(t)
    restored = unpack_ternary(packed, 5)
    assert np.array_equal(restored, t)
    assert len(packed) == 2


@pytest.mark.parametrize("threshold", [-0.1, -1])
def test_quantize_ternary_rejects_negative_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="threshold must be >= 0"):
        quantize_ternary([0.0], threshold=threshold)


def test_quantize_ternary_threshold_zero_and_boundary() -> None:
    assert quantize_ternary([-0.5, 0.0, 0.5], threshold=0).tolist() == [-1, 0, 1]
    assert quantize_ternary([-0.2, -0.1, 0.0, 0.1, 0.2], threshold=0.1).tolist() == [-1, 0, 0, 0, 1]


@pytest.mark.parametrize("count", [0, -5])
def test_compression_ratio_fp32_rejects_non_positive_count(count: int) -> None:
    with pytest.raises(ValueError, match="original_count must be >= 1"):
        compression_ratio_fp32(count, b"\x00")


def test_compression_ratio_fp32_valid_values_and_empty_payload() -> None:
    assert compression_ratio_fp32(1, b"\x1b") == 4.0
    assert compression_ratio_fp32(61, bytes(16)) == 15.25
    with pytest.raises(ValueError, match="packed payload is empty"):
        compression_ratio_fp32(1, b"")


@pytest.mark.parametrize("count", [True, False, 1.0, 1.5, float("nan"), float("inf"), float("-inf"), "4", None])
def test_compression_ratio_fp32_rejects_bool_and_non_integer_count(count) -> None:
    with pytest.raises(ValueError, match="original_count must be a positive integer"):
        compression_ratio_fp32(count, b"\x05")


def test_compression_ratio_fp32_accepts_numpy_integer_count() -> None:
    assert compression_ratio_fp32(np.int64(4), b"\x05") == 16.0


def test_unpack_ternary_boundaries_and_reserved_decode() -> None:
    empty = unpack_ternary(b"", 0)
    assert empty.shape == (0,)
    assert empty.dtype == np.int8
    with pytest.raises(ValueError):
        unpack_ternary(b"", -1)
    with pytest.raises(ValueError):
        unpack_ternary(b"", -5)
    with pytest.raises(ValueError):
        unpack_ternary(b"\x00", 5)
    assert unpack_ternary(bytes([0xFF]), 4).tolist() == [0, 0, 0, 0]


@pytest.mark.parametrize("count", [True, False, 1.0, 2.5, -1.5, "1", None])
def test_unpack_ternary_rejects_bool_and_non_integer_count(count) -> None:
    with pytest.raises(ValueError, match="count must be a non-negative integer"):
        unpack_ternary(b"\x06", count)


def test_unpack_ternary_accepts_numpy_integer_count() -> None:
    out = unpack_ternary(b"\x06", np.int64(2))
    assert out.tolist() == [1, 0]


@pytest.mark.parametrize("data", ["hello", [0x06], 123, None])
def test_unpack_ternary_rejects_non_bytes_like_data(data) -> None:
    with pytest.raises(ValueError, match="data must be bytes-like"):
        unpack_ternary(data, 1)


def test_unpack_ternary_accepts_bytes_like_data() -> None:
    assert unpack_ternary(bytearray(b"\x06"), 2).tolist() == [1, 0]
    assert unpack_ternary(memoryview(b"\x06"), 2).tolist() == [1, 0]




def test_cli_benchmark_count_61_and_pack_subcommand_rejected() -> None:
    proc = run_benchmark_cli("benchmark", "synthetic", "--count", "61", "--seed", "0")
    assert proc.returncode == 0, proc.stderr
    assert "payload_bytes=16" in proc.stdout
    assert "compression_vs_fp32=15.25x" in proc.stdout
    assert "roundtrip=ok" in proc.stdout
    assert proc.stderr == ""

    proc_pack = run_benchmark_cli("pack")
    assert proc_pack.returncode != 0


# --- D5: quantize threshold validation (NaN/Inf/bool) ---


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), float("-inf"), True, False])
def test_quantize_ternary_rejects_nonfinite_or_bool_threshold(threshold) -> None:
    with pytest.raises(ValueError, match="threshold"):
        quantize_ternary(np.array([-1.0, -0.2, 0.0, 0.2, 1.0], dtype=np.float32), threshold=threshold)


@pytest.mark.parametrize(
    ("threshold", "expected"),
    [
        (0.0, [-1, -1, 0, 1, 1]),
        (-0.0, [-1, -1, 0, 1, 1]),
        (0.1, [-1, -1, 0, 1, 1]),
        (0.5, [-1, 0, 0, 0, 1]),
        (1.0, [0, 0, 0, 0, 0]),
    ],
)
def test_quantize_ternary_accepts_finite_numeric_thresholds(threshold: float, expected: list[int]) -> None:
    values = np.array([-1.0, -0.2, 0.0, 0.2, 1.0], dtype=np.float32)
    out = quantize_ternary(values, threshold=threshold)
    assert out.tolist() == expected

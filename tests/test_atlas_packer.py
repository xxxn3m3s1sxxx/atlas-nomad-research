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

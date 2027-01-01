import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def run_benchmark_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "atlas_packer.py", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("seed", [-1, -100])
def test_cli_benchmark_negative_seed_returns_rc2_no_traceback(seed: int) -> None:
    proc = run_benchmark_cli("benchmark", "synthetic", "--count", "4", "--seed", str(seed))
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr
    assert "seed must be" in proc.stderr

import io
import contextlib

import pytest

from atlas_packer import _run_benchmark


@pytest.mark.parametrize("count", [True, False])
def test_benchmark_rejects_bool_count_with_clean_error(count: bool) -> None:
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        rc = _run_benchmark("synthetic", count, 0)
    assert rc == 2
    msg = err.getvalue()
    assert "Traceback" not in msg
    assert "count must be" in msg.lower()


@pytest.mark.parametrize("count", [0, -1, 1.5, "10", None])
def test_benchmark_rejects_invalid_count_with_clean_error(count: object) -> None:
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        rc = _run_benchmark("synthetic", count, 0)
    assert rc == 2
    msg = err.getvalue()
    assert "Traceback" not in msg
    assert "count must be" in msg.lower()

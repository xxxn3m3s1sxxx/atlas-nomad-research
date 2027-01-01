import pytest

from atlas_packer import compression_ratio_fp32


@pytest.mark.parametrize("packed", ["ab", [1, 2], (1, 2)])
def test_compression_ratio_fp32_rejects_non_bytes_like_packed(packed) -> None:
    with pytest.raises(ValueError, match="packed must be bytes-like"):
        compression_ratio_fp32(2, packed)


def test_compression_ratio_fp32_accepts_bytes_like_packed() -> None:
    assert compression_ratio_fp32(2, b"ab") == 4.0
    assert compression_ratio_fp32(2, bytearray(b"ab")) == 4.0
    assert compression_ratio_fp32(2, memoryview(b"ab")) == 4.0

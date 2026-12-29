"""Unit tests for FFT-based grayscale image compression."""

import math
import pytest

from src.domain.image_compression import compress_image_fft, compute_mse_and_psnr


def test_full_keep_ratio_reconstructs_accurately() -> None:
    image = [[float((r * 20 + c * 15) % 256) for c in range(8)] for r in range(8)]
    result = compress_image_fft(image, keep_ratio=1.0)

    assert result.kept_coefficients == result.total_coefficients == 64
    assert result.compression_ratio == 1.0
    assert result.mse < 1e-12


def test_lower_keep_ratio_compresses_and_reports_metrics() -> None:
    image = [
        [128.0 + 60.0 * math.sin(2 * math.pi * r / 8) for c in range(8)]
        for r in range(8)
    ]
    res_high = compress_image_fft(image, keep_ratio=0.5)
    res_low = compress_image_fft(image, keep_ratio=0.1)

    assert res_low.kept_coefficients < res_high.kept_coefficients
    assert res_low.compression_ratio > res_high.compression_ratio
    assert res_low.mse >= res_high.mse


def test_compute_mse_and_psnr_identical() -> None:
    img = [[10.0, 20.0], [30.0, 40.0]]
    mse, psnr = compute_mse_and_psnr(img, img)
    assert mse == 0.0
    assert math.isinf(psnr)


def test_compress_image_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        compress_image_fft([[1, 2], [3, 4]], keep_ratio=0.0)
    with pytest.raises(ValueError):
        compress_image_fft([[1, 2], [3, 4]], keep_ratio=1.5)
    with pytest.raises(ValueError):
        compress_image_fft([], keep_ratio=0.5)


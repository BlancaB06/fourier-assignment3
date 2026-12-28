"""Unit tests for FFT-based 2D convolution."""

import pytest

from src.domain.convolution2d import (
    benchmark_conv2d,
    convolve2d_fft,
    convolve2d_naive,
    explain_conv2d_speedup,
)


def test_convolve2d_fft_matches_naive() -> None:
    signal = [
        [1, 2, 0, 1],
        [3, 0, 2, 1],
        [0, 1, 4, 2],
    ]
    kernel = [
        [1, 0, -1],
        [2, 1, 0],
    ]

    naive = convolve2d_naive(signal, kernel)
    fast = convolve2d_fft(signal, kernel)

    assert len(fast) == len(naive) == 4
    assert len(fast[0]) == len(naive[0]) == 6
    for r in range(len(naive)):
        for c in range(len(naive[0])):
            assert abs(naive[r][c] - fast[r][c]) < 1e-7


def test_convolve2d_rejects_jagged_or_empty() -> None:
    with pytest.raises(ValueError):
        convolve2d_fft([], [[1]])
    with pytest.raises(ValueError):
        convolve2d_naive([[1, 2], [3]], [[1]])


def test_speedup_explanation_and_benchmark() -> None:
    signal = [[float(r + c) for c in range(8)] for r in range(8)]
    kernel = [[1.0, 0.5], [-0.5, 1.0]]

    info = explain_conv2d_speedup((8, 8), (2, 2))
    assert info["fft_shape_h"] == 16
    assert info["fft_shape_w"] == 16
    assert isinstance(info["explanation"], str)

    bench = benchmark_conv2d(signal, kernel)
    assert bench["max_abs_diff"] < 1e-6
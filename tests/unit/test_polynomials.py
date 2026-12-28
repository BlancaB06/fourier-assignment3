"""Unit tests for FFT-based polynomial multiplication."""

import pytest

from src.domain.polynomials import (
    benchmark_polynomial_multiplication,
    multiply_polynomials_fft,
    multiply_polynomials_naive,
)


def test_multiply_polynomials_matches_naive() -> None:
    # (1 + 2x + 3x^2) * (4 + 5x) = 4 + 13x + 22x^2 + 15x^3
    a = [1, 2, 3]
    b = [4, 5]
    expected = [4.0, 13.0, 22.0, 15.0]

    assert multiply_polynomials_naive(a, b) == expected
    assert multiply_polynomials_fft(a, b) == expected


def test_multiply_polynomials_handles_negative_and_zero_coeffs() -> None:
    a = [-2, 0, 1, 0]
    b = [3, -1]
    naive = multiply_polynomials_naive(a, b)
    fft = multiply_polynomials_fft(a, b)
    assert len(fft) == len(a) + len(b) - 1
    for x, y in zip(naive, fft):
        assert abs(x - y) < 1e-7


def test_multiply_polynomials_rejects_empty() -> None:
    with pytest.raises(ValueError):
        multiply_polynomials_fft([], [1, 2])
    with pytest.raises(ValueError):
        multiply_polynomials_naive([1, 2], [])


def test_benchmark_reports_expected_keys() -> None:
    stats = benchmark_polynomial_multiplication([1, 2, 3, 4], [5, 6, 7, 8])
    assert stats["max_abs_diff"] < 1e-7
    assert stats["naive_ops_proxy"] == 16
    assert stats["fft_ops_proxy"] > 0

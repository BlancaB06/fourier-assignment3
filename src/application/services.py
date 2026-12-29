"""Application-layer orchestration services for FFT signal and image processing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from src.application.validators import (
    validate_complex_sequence,
    validate_contour_points,
    validate_existing_file,
    validate_finite_numbers,
    validate_matrix_2d,
    validate_polynomial_coeffs,
    validate_positive_int,
    validate_ratio,
)

from src.domain.convolution2d import (
    benchmark_conv2d,
    convolve2d_fft,
    explain_conv2d_speedup,
)

from src.domain.fft import (
    fft_cooley_tukey,
    fft_padded,
    ifft_cooley_tukey,
)

from src.domain.polynomials import (
    benchmark_polynomial_multiplication,
    multiply_polynomials_fft,
    multiply_polynomials_naive,
)


Matrix2D = list[list[float]]



def run_fft_roundtrip(values: Sequence[complex | float | int]) -> dict[str, object]:
    """Validate sequence, run padded/radix-2 FFT and IFFT, and return summary."""
    validated = validate_complex_sequence(values, min_length=1, name="signal")
    spectrum, original_len = fft_padded(validated)
    reconstructed = ifft_cooley_tukey(spectrum)[:original_len]
    return {
        "original_length": original_len,
        "fft_length": len(spectrum),
        "spectrum": spectrum,
        "reconstructed": reconstructed,
    }


def run_polynomial_multiplication(
    poly_a: Sequence[float | int],
    poly_b: Sequence[float | int],
) -> dict[str, object]:
    """Validate coefficients and compare naive vs FFT polynomial multiplication."""
    a = validate_polynomial_coeffs(poly_a, name="poly_a")
    b = validate_polynomial_coeffs(poly_b, name="poly_b")
    naive = multiply_polynomials_naive(a, b)
    fast = multiply_polynomials_fft(a, b)
    bench = benchmark_polynomial_multiplication(a, b)
    return {
        "naive": naive,
        "fft": fast,
        "benchmark": bench,
    }


def run_convolution2d(
    signal: Sequence[Sequence[float | int]],
    kernel: Sequence[Sequence[float | int]],
) -> dict[str, object]:
    """Validate 2D grids, compute FFT convolution, and attach speedup metrics."""
    sig = validate_matrix_2d(signal, name="signal")
    ker = validate_matrix_2d(kernel, name="kernel")
    result = convolve2d_fft(sig, ker)
    speedup = explain_conv2d_speedup((len(sig), len(sig[0])), (len(ker), len(ker[0])))
    bench = benchmark_conv2d(sig, ker)
    return {
        "result": result,
        "speedup": speedup,
        "benchmark": bench,
    }



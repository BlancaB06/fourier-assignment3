"""Polynomial multiplication utilities built on the from-scratch FFT core."""

from __future__ import annotations

from collections.abc import Sequence
import math
import time

from src.domain.fft import fft_cooley_tukey, ifft_cooley_tukey, next_power_of_two


def multiply_polynomials_naive(
    poly_a: Sequence[float | int],
    poly_b: Sequence[float | int],
) -> list[float]:
    """Multiply two polynomials in O(n * m) time (coefficients low-to-high degree)."""
    if not poly_a or not poly_b:
        raise ValueError("Polynomial coefficient sequences must not be empty.")

    result = [0.0] * (len(poly_a) + len(poly_b) - 1)
    for i, a in enumerate(poly_a):
        fa = float(a)
        for j, b in enumerate(poly_b):
            result[i + j] += fa * float(b)
    return result


def multiply_polynomials_fft(
    poly_a: Sequence[float | int],
    poly_b: Sequence[float | int],
    *,
    round_tolerance: float = 1e-7,
) -> list[float]:
    """Multiply two polynomials using Cooley-Tukey FFT/IFFT with zero-padding."""
    if not poly_a or not poly_b:
        raise ValueError("Polynomial coefficient sequences must not be empty.")

    result_len = len(poly_a) + len(poly_b) - 1
    # BUG intenționat: lipsește padding-ul până la result_len (aliasing/trunchiere)
    fft_size = next_power_of_two(max(len(poly_a), len(poly_b)))

    padded_a = [complex(float(x), 0.0) for x in poly_a] + [0j] * max(0, fft_size - len(poly_a))
    padded_b = [complex(float(x), 0.0) for x in poly_b] + [0j] * max(0, fft_size - len(poly_b))

    spec_a = fft_cooley_tukey(padded_a[:fft_size])
    spec_b = fft_cooley_tukey(padded_b[:fft_size])
    conv = ifft_cooley_tukey([sa * sb for sa, sb in zip(spec_a, spec_b)])

    coeffs: list[float] = []
    for val in conv[:result_len]:
        real_val = val.real
        nearest_int = round(real_val)
        if abs(real_val - nearest_int) <= round_tolerance and abs(val.imag) <= round_tolerance:
            coeffs.append(float(nearest_int))
        else:
            coeffs.append(real_val)
    return coeffs


def benchmark_polynomial_multiplication(
    poly_a: Sequence[float | int],
    poly_b: Sequence[float | int],
) -> dict[str, float | int]:
    """Compare wall-clock time and operation-scaling proxies for naive vs FFT."""
    t0 = time.perf_counter()
    naive_res = multiply_polynomials_naive(poly_a, poly_b)
    naive_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    fft_res = multiply_polynomials_fft(poly_a, poly_b)
    fft_ms = (time.perf_counter() - t1) * 1000.0

    max_abs_diff = max(abs(a - b) for a, b in zip(naive_res, fft_res))
    fft_len = next_power_of_two(len(poly_a) + len(poly_b) - 1)
    naive_ops = len(poly_a) * len(poly_b)
    fft_ops = int(3 * fft_len * max(1.0, math.log2(fft_len)))

    return {
        "naive_ms": naive_ms,
        "fft_ms": fft_ms,
        "max_abs_diff": max_abs_diff,
        "naive_ops_proxy": naive_ops,
        "fft_ops_proxy": fft_ops,
    }
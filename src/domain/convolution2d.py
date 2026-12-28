"""2D convolution utilities built on the from-scratch Cooley-Tukey FFT core."""

from __future__ import annotations

from collections.abc import Sequence
import math
import time

from src.domain.fft import fft_cooley_tukey, ifft_cooley_tukey, next_power_of_two

Matrix2D = list[list[float]]


def _validate_non_empty_grid(grid: Sequence[Sequence[float | int]], name: str) -> Matrix2D:
    if not grid or not grid[0]:
        raise ValueError(f"{name} must be a non-empty 2D matrix.")
    cols = len(grid[0])
    validated: Matrix2D = []
    for row in grid:
        if len(row) != cols:
            raise ValueError(f"{name} must be rectangular.")
        validated.append([float(val) for val in row])
    return validated


def convolve2d_naive(
    signal: Sequence[Sequence[float | int]],
    kernel: Sequence[Sequence[float | int]],
) -> Matrix2D:
    """Compute linear 2D convolution directly in O(H*W*Kh*Kw) time."""
    sig = _validate_non_empty_grid(signal, "signal")
    ker = _validate_non_empty_grid(kernel, "kernel")

    sig_h, sig_w = len(sig), len(sig[0])
    ker_h, ker_w = len(ker), len(ker[0])
    out_h = sig_h + ker_h - 1
    out_w = sig_w + ker_w - 1

    output: Matrix2D = [[0.0 for _ in range(out_w)] for _ in range(out_h)]
    for i in range(sig_h):
        for j in range(sig_w):
            s_val = sig[i][j]
            for ki in range(ker_h):
                for kj in range(ker_w):
                    output[i + ki][j + kj] += s_val * ker[ki][kj]
    return output


def _fft2d(matrix: Matrix2D) -> list[list[complex]]:
    """Compute 2D FFT via row-wise followed by column-wise Cooley-Tukey FFT."""
    rows = len(matrix)
    cols = len(matrix[0])

    row_spectra = [fft_cooley_tukey([complex(v, 0.0) for v in row]) for row in matrix]
    grid: list[list[complex]] = [[0j for _ in range(cols)] for _ in range(rows)]

    for c in range(cols):
        col = [row_spectra[r][c] for r in range(rows)]
        col_spectrum = fft_cooley_tukey(col)
        for r in range(rows):
            grid[r][c] = col_spectrum[r]
    return grid


def _ifft2d(spectrum: list[list[complex]]) -> list[list[complex]]:
    """Compute 2D IFFT via column-wise followed by row-wise Cooley-Tukey IFFT."""
    rows = len(spectrum)
    cols = len(spectrum[0])

    temp: list[list[complex]] = [[0j for _ in range(cols)] for _ in range(rows)]
    for c in range(cols):
        col = [spectrum[r][c] for r in range(rows)]
        col_inv = ifft_cooley_tukey(col)
        for r in range(rows):
            temp[r][c] = col_inv[r]

    return [ifft_cooley_tukey(row) for row in temp]


def convolve2d_fft(
    signal: Sequence[Sequence[float | int]],
    kernel: Sequence[Sequence[float | int]],
) -> Matrix2D:
    """Compute linear 2D convolution using padded 2D FFT/IFFT."""
    sig = _validate_non_empty_grid(signal, "signal")
    ker = _validate_non_empty_grid(kernel, "kernel")

    sig_h, sig_w = len(sig), len(sig[0])
    ker_h, ker_w = len(ker), len(ker[0])
    out_h = sig_h + ker_h - 1
    out_w = sig_w + ker_w - 1

    fft_h = next_power_of_two(out_h)
    fft_w = next_power_of_two(out_w)

    padded_sig: Matrix2D = [[0.0 for _ in range(fft_w)] for _ in range(fft_h)]
    for i in range(sig_h):
        for j in range(sig_w):
            padded_sig[i][j] = sig[i][j]

    padded_ker: Matrix2D = [[0.0 for _ in range(fft_w)] for _ in range(fft_h)]
    for i in range(ker_h):
        for j in range(ker_w):
            padded_ker[i][j] = ker[i][j]

    spec_sig = _fft2d(padded_sig)
    spec_ker = _fft2d(padded_ker)

    product = [
        [spec_sig[r][c] * spec_ker[r][c] for c in range(fft_w)]
        for r in range(fft_h)
    ]
    spatial = _ifft2d(product)

    return [[spatial[r][c].real for c in range(out_w)] for r in range(out_h)]



def benchmark_conv2d(
    signal: Sequence[Sequence[float | int]],
    kernel: Sequence[Sequence[float | int]],
) -> dict[str, float]:
    """Benchmark wall-clock runtime and max numerical discrepancy between naive and FFT."""
    t0 = time.perf_counter()
    naive = convolve2d_naive(signal, kernel)
    naive_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    fast = convolve2d_fft(signal, kernel)
    fft_ms = (time.perf_counter() - t1) * 1000.0

    max_diff = max(
        abs(naive[r][c] - fast[r][c])
        for r in range(len(naive))
        for c in range(len(naive[0]))
    )
    return {
        "naive_ms": naive_ms,
        "fft_ms": fft_ms,
        "max_abs_diff": max_diff,
    }

def explain_conv2d_speedup(
    signal_shape: tuple[int, int],
    kernel_shape: tuple[int, int],
) -> dict[str, float | int | str]:
    """Return theoretical complexity proxies and an explanation of FFT 2D speedup."""
    sig_h, sig_w = signal_shape
    ker_h, ker_w = kernel_shape
    fft_h = next_power_of_two(sig_h + ker_h - 1)
    fft_w = next_power_of_two(sig_w + ker_w - 1)

    naive_ops = sig_h * sig_w * ker_h * ker_w
    fft_ops = int(
        3 * fft_h * fft_w * max(1.0, math.log2(fft_h) + math.log2(fft_w))
    )

    return {
        "fft_shape_h": fft_h,
        "fft_shape_w": fft_w,
        "naive_ops_proxy": naive_ops,
        "fft_ops_proxy": fft_ops,
        "theoretical_speedup_ratio": naive_ops / max(1, fft_ops),
        "explanation": (
            "Direct 2D convolution scales as O(H*W*Kh*Kw), so large kernels become "
            "expensive. Zero-padding to (fft_h, fft_w) turns linear convolution into "
            "element-wise multiplication in frequency space, reducing transform cost to "
            "O(N*M*log(N*M)) where N=fft_h, M=fft_w."
        ),
    }
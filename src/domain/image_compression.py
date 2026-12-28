"""FFT-based 2D image compression utilities using the from-scratch FFT core."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

from src.domain.fft import fft_cooley_tukey, ifft_cooley_tukey, next_power_of_two

Matrix2D = list[list[float]]


@dataclass(frozen=True)
class CompressionResult:
    """Result of FFT-based grayscale image compression."""

    reconstructed: Matrix2D
    kept_coefficients: int
    total_coefficients: int
    compression_ratio: float
    mse: float
    psnr_db: float


def _validate_image(image: Sequence[Sequence[float | int]]) -> Matrix2D:
    if not image or not image[0]:
        raise ValueError("image must be a non-empty 2D matrix.")
    cols = len(image[0])
    matrix: Matrix2D = []
    for row in image:
        if len(row) != cols:
            raise ValueError("image must be rectangular.")
        matrix.append([float(val) for val in row])
    return matrix


def _fft2d(matrix: Matrix2D) -> list[list[complex]]:
    rows = len(matrix)
    cols = len(matrix[0])
    row_specs = [fft_cooley_tukey([complex(v, 0.0) for v in row]) for row in matrix]
    grid: list[list[complex]] = [[0j for _ in range(cols)] for _ in range(rows)]
    for c in range(cols):
        col_spec = fft_cooley_tukey([row_specs[r][c] for r in range(rows)])
        for r in range(rows):
            grid[r][c] = col_spec[r]
    return grid


def _ifft2d(spectrum: list[list[complex]]) -> list[list[complex]]:
    rows = len(spectrum)
    cols = len(spectrum[0])
    temp: list[list[complex]] = [[0j for _ in range(cols)] for _ in range(rows)]
    for c in range(cols):
        col_inv = ifft_cooley_tukey([spectrum[r][c] for r in range(rows)])
        for r in range(rows):
            temp[r][c] = col_inv[r]
    return [ifft_cooley_tukey(row) for row in temp]


def compute_mse_and_psnr(
    original: Matrix2D,
    reconstructed: Matrix2D,
    *,
    max_pixel_value: float = 255.0,
) -> tuple[float, float]:
    """Compute Mean Squared Error (MSE) and Peak Signal-to-Noise Ratio (PSNR in dB)."""
    rows, cols = len(original), len(original[0])
    total = rows * cols
    sq_err = 0.0
    for r in range(rows):
        for c in range(cols):
            diff = original[r][c] - reconstructed[r][c]
            sq_err += diff * diff
    mse = sq_err / total
    if mse == 0.0:
        return 0.0, float("inf")
    psnr = 20.0 * math.log10(max_pixel_value / math.sqrt(mse))
    return mse, psnr


def compress_image_fft(
    image: Sequence[Sequence[float | int]],
    *,
    keep_ratio: float = 0.2,
    clip_range: tuple[float, float] | None = (0.0, 255.0),
) -> CompressionResult:
    """Compress a 2D grayscale image by retaining the top FFT magnitudes."""
    if not (0.0 < keep_ratio <= 1.0):
        raise ValueError(f"keep_ratio must be in (0, 1], got {keep_ratio}.")

    orig = _validate_image(image)
    orig_h, orig_w = len(orig), len(orig[0])
    fft_h = next_power_of_two(orig_h)
    fft_w = next_power_of_two(orig_w)

    padded: Matrix2D = [[0.0 for _ in range(fft_w)] for _ in range(fft_h)]
    for r in range(orig_h):
        for c in range(orig_w):
            padded[r][c] = orig[r][c]

    spectrum = _fft2d(padded)
    magnitudes = sorted(
        (abs(spectrum[r][c]) for r in range(fft_h) for c in range(fft_w)),
        reverse=True,
    )
    total_coeffs = fft_h * fft_w
    keep_count = max(1, int(round(total_coeffs * keep_ratio)))
    threshold = magnitudes[keep_count - 1]

    filtered: list[list[complex]] = [[0j for _ in range(fft_w)] for _ in range(fft_h)]
    kept = 0
    for r in range(fft_h):
        for c in range(fft_w):
            val = spectrum[r][c]
            if abs(val) >= threshold and kept < keep_count:
                filtered[r][c] = val
                kept += 1

    spatial = _ifft2d(filtered)
    reconstructed: Matrix2D = []
    for r in range(orig_h):
        row_out: list[float] = []
        for c in range(orig_w):
            v = spatial[r][c].real
            if clip_range is not None:
                v = max(clip_range[0], min(clip_range[1], v))
            row_out.append(v)
        reconstructed.append(row_out)

    mse, psnr = compute_mse_and_psnr(orig, reconstructed)
    compression_ratio = total_coeffs / kept if kept > 0 else float("inf")

    return CompressionResult(
        reconstructed=reconstructed,
        kept_coefficients=kept,
        total_coefficients=total_coeffs,
        compression_ratio=compression_ratio,
        mse=mse,
        psnr_db=psnr,
    )
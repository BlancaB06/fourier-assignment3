"""Fourier epicycles (rotating vectors) utilities for continuous 2D contours."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class FourierCoefficient:
    """Single rotating vector component in the complex Fourier series."""

    freq: int
    coeff: complex
    amplitude: float
    phase: float


def _validate_points(points: Sequence[tuple[float, float] | Sequence[float]]) -> list[complex]:
    if len(points) < 3:
        raise ValueError("Contour must contain at least 3 points.")

    complex_points: list[complex] = []
    for idx, pt in enumerate(points):
        if len(pt) != 2:
            raise ValueError(f"Point at index {idx} must have exactly 2 coordinates.")
        x, y = float(pt[0]), float(pt[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"Point at index {idx} must have finite coordinates.")
        complex_points.append(complex(x, y))
    return complex_points


def compute_fourier_coefficients(
    points: Sequence[tuple[float, float] | Sequence[float]],
    *,
    max_harmonics: int | None = None,
) -> list[FourierCoefficient]:
    """Compute discrete Fourier series coefficients sorted by descending amplitude."""
    samples = _validate_points(points)
    n = len(samples)

    if max_harmonics is not None and max_harmonics < 1:
        raise ValueError("max_harmonics must be a positive integer.")

    coefficients: list[FourierCoefficient] = []
    for k in range(n):
        acc = 0j
        for t, z_t in enumerate(samples):
            angle = -2.0 * math.pi * k * t / n
            acc += z_t * complex(math.cos(angle), math.sin(angle))
        coeff = acc / n
        signed_freq = k if k <= n // 2 else k - n
        coefficients.append(
            FourierCoefficient(
                freq=signed_freq,
                coeff=coeff,
                amplitude=abs(coeff),
                phase=math.atan2(coeff.imag, coeff.real),
            )
        )

    coefficients.sort(key=lambda item: item.amplitude, reverse=True)
    if max_harmonics is not None:
        return coefficients[: min(max_harmonics, len(coefficients))]
    return coefficients


def evaluate_epicycles_at_time(
    coefficients: Sequence[FourierCoefficient],
    t_normalized: float,
) -> tuple[list[complex], complex]:
    """Return chain of vector endpoints (starting at origin) and final tip position."""
    if not coefficients:
        raise ValueError("coefficients must not be empty.")
    if not math.isfinite(t_normalized):
        raise ValueError("t_normalized must be finite.")

    chain: list[complex] = [0j]
    current = 0j
    for item in coefficients:
        angle = 2.0 * math.pi * item.freq * t_normalized
        vector = item.coeff * complex(math.cos(angle), math.sin(angle))
        current += vector
        chain.append(current)

    return chain, current


def reconstruct_contour(
    points: Sequence[tuple[float, float] | Sequence[float]],
    *,
    num_samples: int | None = None,
    max_harmonics: int | None = None,
) -> list[tuple[float, float]]:
    """Reconstruct a 2D contour from its Fourier epicycles."""
    samples = _validate_points(points)
    sample_count = len(samples) if num_samples is None else num_samples
    if sample_count < 3:
        raise ValueError("num_samples must be at least 3.")

    coeffs = compute_fourier_coefficients(samples, max_harmonics=max_harmonics)
    reconstructed: list[tuple[float, float]] = []
    for step in range(sample_count):
        t = step / sample_count
        _, tip = evaluate_epicycles_at_time(coeffs, t)
        reconstructed.append((tip.real, tip.imag))
    return reconstructed
"""Unit tests for Fourier epicycles contour approximation."""

import math
import pytest

from src.domain.epicycles import (
    compute_fourier_coefficients,
    evaluate_epicycles_at_time,
    reconstruct_contour,
)


def test_circle_reconstructed_accurately() -> None:
    n = 64
    circle = [(math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n)) for i in range(n)]
    reconstructed = reconstruct_contour(circle, max_harmonics=3)

    assert len(reconstructed) == n
    max_err = max(
        math.hypot(orig[0] - rec[0], orig[1] - rec[1])
        for orig, rec in zip(circle, reconstructed)
    )
    assert max_err < 1e-9


def test_evaluate_epicycles_returns_chain_and_tip() -> None:
    square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    coeffs = compute_fourier_coefficients(square, max_harmonics=4)
    chain, tip = evaluate_epicycles_at_time(coeffs, 0.25)

    assert len(chain) == len(coeffs) + 1
    assert chain[-1] == tip


def test_epicycles_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        compute_fourier_coefficients([(0.0, 0.0), (1.0, 1.0)])
    with pytest.raises(ValueError):
        evaluate_epicycles_at_time([], 0.5)
    with pytest.raises(ValueError):
        reconstruct_contour([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], num_samples=2)

def test_epicycles_additional_branches() -> None:
    triangle = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]

    with pytest.raises(ValueError):
        compute_fourier_coefficients(triangle, max_harmonics=0)

    coeffs = compute_fourier_coefficients(triangle, max_harmonics=3)
    with pytest.raises(ValueError):
        evaluate_epicycles_at_time(coeffs, float("nan"))

    reconstructed = reconstruct_contour(triangle, num_samples=6, max_harmonics=2)
    assert len(reconstructed) == 6

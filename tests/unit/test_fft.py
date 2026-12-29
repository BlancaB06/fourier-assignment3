"""Unit tests for the from-scratch Cooley-Tukey FFT and IFFT implementation."""

import math
import pytest

from src.domain.fft import (
    dft_naive,
    fft_cooley_tukey,
    fft_padded,
    ifft_cooley_tukey,
    is_power_of_two,
    next_power_of_two,
)


def test_power_of_two_helpers() -> None:
    assert is_power_of_two(1)
    assert is_power_of_two(8)
    assert not is_power_of_two(0)
    assert not is_power_of_two(6)
    assert not is_power_of_two(True)
    assert next_power_of_two(5) == 8
    assert next_power_of_two(8) == 8


@pytest.mark.parametrize("n", [1, 2, 4, 8, 16])
def test_fft_matches_naive_dft(n: int) -> None:
    signal = [math.sin(2 * math.pi * k / n) + 0.5 * math.cos(4 * math.pi * k / n) for k in range(n)]
    fast = fft_cooley_tukey(signal)
    slow = dft_naive(signal)
    assert len(fast) == n
    for a, b in zip(fast, slow):
        assert abs(a - b) < 1e-9


@pytest.mark.parametrize("n", [1, 2, 4, 8, 32])
def test_fft_ifft_round_trip(n: int) -> None:
    signal = [complex(k - 1, 2 * math.cos(k)) for k in range(n)]
    reconstructed = ifft_cooley_tukey(fft_cooley_tukey(signal))
    for orig, rec in zip(signal, reconstructed):
        assert abs(orig - rec) < 1e-9


def test_fft_rejects_non_power_of_two_and_empty() -> None:
    with pytest.raises(ValueError):
        fft_cooley_tukey([])
    with pytest.raises(ValueError):
        fft_cooley_tukey([1, 2, 3])
    with pytest.raises(ValueError):
        ifft_cooley_tukey([1, 2, 3, 4, 5, 6])


def test_fft_padded_preserves_length_info() -> None:
    spectrum, orig_len = fft_padded([1, 2, 3, 4, 5])
    assert orig_len == 5
    assert len(spectrum) == 8

def test_fft_edge_error_branches() -> None:
    with pytest.raises(ValueError):
        next_power_of_two(0)
    with pytest.raises(ValueError):
        next_power_of_two(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        dft_naive([])
    with pytest.raises(ValueError):
        ifft_cooley_tukey([])
    with pytest.raises(ValueError):
        fft_padded([])
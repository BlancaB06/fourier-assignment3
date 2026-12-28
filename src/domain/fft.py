"""From-scratch Cooley-Tukey Fast Fourier Transform (FFT)."""

from __future__ import annotations

from collections.abc import Sequence
import cmath
import math


def is_power_of_two(n: int) -> bool:
    """Return True if n is a positive integer power of two."""
    return isinstance(n, int) and not isinstance(n, bool) and n > 0 and (n & (n - 1)) == 0


def next_power_of_two(n: int) -> int:
    """Return the smallest power of two greater than or equal to n (for n >= 1)."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer.")
    return 1 << (n - 1).bit_length()


def dft_naive(signal: Sequence[complex | float | int]) -> list[complex]:
    """Reference O(n^2) Discrete Fourier Transform for testing and small inputs."""
    n = len(signal)
    if n == 0:
        raise ValueError("signal must not be empty.")
    values = [complex(x) for x in signal]
    result: list[complex] = []
    for k in range(n):
        acc = 0j
        angle_base = -2j * math.pi * k / n
        for t, x_t in enumerate(values):
            acc += x_t * cmath.exp(angle_base * t)
        result.append(acc)
    return result


def fft_cooley_tukey(signal: Sequence[complex | float | int]) -> list[complex]:
    """Compute the radix-2 Cooley-Tukey FFT for a sequence of length 2^k."""
    n = len(signal)
    if n == 0:
        raise ValueError("signal must not be empty.")
    if not is_power_of_two(n):
        raise ValueError(f"FFT length must be a power of two, got {n}.")

    # Bit-reversal permutation (iterative in-place style on a copied complex list)
    data = [complex(x) for x in signal]
    levels = n.bit_length() - 1
    for i in range(n):
        j = int(f"{i:0{levels}b}"[::-1], 2) if levels > 0 else 0
        if i < j:
            data[i], data[j] = data[j], data[i]

    # Cooley-Tukey butterfly stages
    size = 2
    while size <= n:
        half = size // 2
        angle_step = -2j * math.pi / size
        w_step = cmath.exp(angle_step)
        for start in range(0, n, size):
            w = 1 + 0j
            for k in range(half):
                even = data[start + k]
                odd = data[start + k + half] * w
                data[start + k] = even + odd
                data[start + k + half] = even - odd
                w *= w_step
        size *= 2

    return data

def ifft_cooley_tukey(spectrum: Sequence[complex | float | int]) -> list[complex]:
    """Compute the inverse radix-2 Cooley-Tukey FFT for a spectrum of length 2^k."""
    n = len(spectrum)
    if n == 0:
        raise ValueError("spectrum must not be empty.")
    if not is_power_of_two(n):
        raise ValueError(f"IFFT length must be a power of two, got {n}.")

    conjugated = [complex(x).conjugate() for x in spectrum]
    transformed = fft_cooley_tukey(conjugated)
    return [x.conjugate() / n for x in transformed]

def fft_padded(signal: Sequence[complex | float | int]) -> tuple[list[complex], int]:
    """Zero-pad signal to the next power of two and return (spectrum, original_length)."""
    original_len = len(signal)
    if original_len == 0:
        raise ValueError("signal must not be empty.")
    target_len = next_power_of_two(original_len)
    padded = [complex(x) for x in signal] + [0j] * (target_len - original_len)
    return fft_cooley_tukey(padded), original_len

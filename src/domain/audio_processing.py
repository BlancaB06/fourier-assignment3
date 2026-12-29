"""FFT-based audio denoising and exploratory Cocktail Party source separation."""

from __future__ import annotations

from collections.abc import Sequence
import math

from src.domain.fft import fft_cooley_tukey, ifft_cooley_tukey, is_power_of_two


def _hann_window(length: int) -> list[float]:
    if length <= 1:
        return [1.0] * length
    return [
        0.5 * (1.0 - math.cos(2.0 * math.pi * i / (length - 1)))
        for i in range(length)
    ]


def _validate_samples(samples: Sequence[float | int], name: str = "samples") -> list[float]:
    if not samples:
        raise ValueError(f"{name} must not be empty.")
    out: list[float] = []
    for idx, val in enumerate(samples):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"{name}[{idx}] must be numeric.")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"{name}[{idx}] must be finite.")
        out.append(fval)
    return out


def stft_fft(
    samples: Sequence[float | int],
    *,
    frame_size: int = 256,
    hop_size: int = 128,
) -> list[list[complex]]:
    """Compute Short-Time Fourier Transform using the from-scratch Cooley-Tukey FFT."""
    if not is_power_of_two(frame_size):
        raise ValueError(f"frame_size must be a power of two, got {frame_size}.")
    if hop_size < 1 or hop_size > frame_size:
        raise ValueError("hop_size must be in [1, frame_size].")

    signal = _validate_samples(samples)
    window = _hann_window(frame_size)

    frames: list[list[complex]] = []
    for start in range(0, len(signal), hop_size):
        chunk = signal[start : start + frame_size]
        if len(chunk) < frame_size:
            chunk = chunk + [0.0] * (frame_size - len(chunk))
        windowed = [complex(chunk[i] * window[i], 0.0) for i in range(frame_size)]
        frames.append(fft_cooley_tukey(windowed))
    return frames


def istft_fft(
    frames: Sequence[Sequence[complex]],
    *,
    frame_size: int = 256,
    hop_size: int = 128,
    target_length: int | None = None,
) -> list[float]:
    """Reconstruct a 1D signal from STFT frames using overlap-add."""
    if not frames:
        raise ValueError("frames must not be empty.")
    if not is_power_of_two(frame_size):
        raise ValueError(f"frame_size must be a power of two, got {frame_size}.")
    if hop_size < 1 or hop_size > frame_size:
        raise ValueError("hop_size must be in [1, frame_size].")

    window = _hann_window(frame_size)
    out_len = (len(frames) - 1) * hop_size + frame_size
    signal_acc = [0.0] * out_len
    norm_acc = [0.0] * out_len

    for idx, spec in enumerate(frames):
        if len(spec) != frame_size:
            raise ValueError(f"Frame {idx} length must equal frame_size ({frame_size}).")
        time_frame = [v.real for v in ifft_cooley_tukey(spec)]
        start = idx * hop_size
        for i in range(frame_size):
            w = window[i]
            signal_acc[start + i] += time_frame[i] * w
            norm_acc[start + i] += w * w

    reconstructed = [
        signal_acc[i] / norm_acc[i] if norm_acc[i] > 1e-8 else signal_acc[i]
        for i in range(out_len)
    ]
    if target_length is not None:
        if target_length < 1:
            raise ValueError("target_length must be positive.")
        if len(reconstructed) >= target_length:
            return reconstructed[:target_length]
        return reconstructed + [0.0] * (target_length - len(reconstructed))
    return reconstructed


def spectral_denoise(
    samples: Sequence[float | int],
    *,
    frame_size: int = 256,
    hop_size: int = 128,
    noise_frames: int = 4,
    reduction_factor: float = 1.5,
    floor_gain: float = 0.05,
) -> list[float]:
    """Remove stationary background noise using spectral gating over STFT frames."""
    if noise_frames < 1:
        raise ValueError("noise_frames must be >= 1.")
    if reduction_factor < 0.0:
        raise ValueError("reduction_factor must be >= 0.")
    if not (0.0 <= floor_gain <= 1.0):
        raise ValueError("floor_gain must be in [0, 1].")

    signal = _validate_samples(samples)
    frames = stft_fft(signal, frame_size=frame_size, hop_size=hop_size)

    profile_count = min(noise_frames, len(frames))
    noise_profile = [0.0] * frame_size
    for f_idx in range(profile_count):
        for k in range(frame_size):
            noise_profile[k] += abs(frames[f_idx][k])
    noise_profile = [val / profile_count for val in noise_profile]

    cleaned_frames: list[list[complex]] = []
    for spec in frames:
        cleaned: list[complex] = []
        for k, val in enumerate(spec):
            mag = abs(val)
            if mag <= 1e-12:
                cleaned.append(0j)
                continue
            target_mag = max(mag - reduction_factor * noise_profile[k], floor_gain * mag)
            gain = target_mag / mag
            cleaned.append(val * gain)
        cleaned_frames.append(cleaned)

    return istft_fft(
        cleaned_frames,
        frame_size=frame_size,
        hop_size=hop_size,
        target_length=len(signal),
    )
def separate_sources_cocktail_party(
    mixture: Sequence[float | int],
    *,
    num_sources: int = 2,
    frame_size: int = 256,
    hop_size: int = 128,
    iterations: int = 12,
) -> list[list[float]]:
    """Exploratory FFT-based source separation using frequency-bin k-means masking.

    Note: Single-channel FFT masking only separates sources that occupy distinct
    spectral regions; overlapping harmonics remain a fundamental limitation.
    """
    if num_sources < 2:
        raise ValueError("num_sources must be >= 2.")
    if iterations < 1:
        raise ValueError("iterations must be >= 1.")

    signal = _validate_samples(mixture)
    frames = stft_fft(signal, frame_size=frame_size, hop_size=hop_size)
    half_bins = frame_size // 2 + 1

    # Feature per frequency bin
    bin_energies = [
        math.log1p(sum(abs(frame[k]) for frame in frames) / len(frames))
        for k in range(half_bins)
    ]

    # Initialize centroids evenly across energy range
    min_e, max_e = min(bin_energies), max(bin_energies)
    if max_e - min_e < 1e-9:
        centroids = [min_e + i * 1e-3 for i in range(num_sources)]
    else:
        centroids = [
            min_e + (max_e - min_e) * i / (num_sources - 1)
            for i in range(num_sources)
        ]

    assignments = [0] * half_bins
    for _ in range(iterations):
        for k, energy in enumerate(bin_energies):
            best_s = min(range(num_sources), key=lambda s: abs(energy - centroids[s]))
            assignments[k] = best_s

        for s in range(num_sources):
            members = [bin_energies[k] for k in range(half_bins) if assignments[k] == s]
            if members:
                centroids[s] = sum(members) / len(members)

    # Build symmetric masks for real-valued IFFT reconstruction
    source_signals: list[list[float]] = []
    for s in range(num_sources):
        masked_frames: list[list[complex]] = []
        for frame in frames:
            masked = [0j] * frame_size
            for k in range(half_bins):
                if assignments[k] == s:
                    masked[k] = frame[k]
                    mirror = (frame_size - k) % frame_size
                    masked[mirror] = frame[mirror]
            masked_frames.append(masked)
        source_signals.append(
            istft_fft(
                masked_frames,
                frame_size=frame_size,
                hop_size=hop_size,
                target_length=len(signal),
            )
        )

    return source_signals


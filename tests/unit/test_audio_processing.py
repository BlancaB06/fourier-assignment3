"""Unit tests for FFT-based audio denoising and source separation."""

import math
import pytest

from src.domain.audio_processing import (
    istft_fft,
    separate_sources_cocktail_party,
    spectral_denoise,
    stft_fft,
)


def test_stft_istft_round_trip() -> None:
    n = 512
    signal = [math.sin(2 * math.pi * 440 * i / 4096) for i in range(n)]
    frames = stft_fft(signal, frame_size=128, hop_size=64)
    reconstructed = istft_fft(frames, frame_size=128, hop_size=64, target_length=n)

    assert len(reconstructed) == n
    max_err = max(abs(a - b) for a, b in zip(signal, reconstructed))
    assert max_err < 1e-6


def test_spectral_denoise_reduces_noise_tail() -> None:
    n = 512
    # First part stationary low-amplitude noise, then tone + same noise
    noise = [0.05 * math.sin(13.7 * i) for i in range(n)]
    tone = [math.sin(2 * math.pi * 8 * i / 128) if i >= 128 else 0.0 for i in range(n)]
    noisy = [t + z for t, z in zip(tone, noise)]

    cleaned = spectral_denoise(
        noisy,
        frame_size=128,
        hop_size=64,
        noise_frames=2,
        reduction_factor=2.0,
        floor_gain=0.0,
    )

    noisy_head_energy = sum(x * x for x in noisy[:128])
    clean_head_energy = sum(x * x for x in cleaned[:128])
    assert clean_head_energy < noisy_head_energy


def test_cocktail_party_returns_requested_sources() -> None:
    n = 512
    mix = [
        math.sin(2 * math.pi * 4 * i / 128) + 0.5 * math.sin(2 * math.pi * 32 * i / 128)
        for i in range(n)
    ]
    sources = separate_sources_cocktail_party(mix, num_sources=2, frame_size=128, hop_size=64)

    assert len(sources) == 2
    assert all(len(src) == n for src in sources)


def test_audio_processing_rejects_invalid_params() -> None:
    with pytest.raises(ValueError):
        stft_fft([1.0, 2.0], frame_size=3, hop_size=1)
    with pytest.raises(ValueError):
        separate_sources_cocktail_party([1.0, 2.0], num_sources=1)

def test_audio_processing_edge_cases_and_errors() -> None:
    # stft_fft validation errors
    with pytest.raises(ValueError):
        stft_fft([float("nan"), 0.0], frame_size=4, hop_size=2)
    with pytest.raises(ValueError):
        stft_fft([True, 0.0], frame_size=4, hop_size=2)  # type: ignore[list-item]
    with pytest.raises(ValueError):
        stft_fft([0.1, 0.2], frame_size=4, hop_size=0)
    with pytest.raises(ValueError):
        stft_fft([0.1, 0.2], frame_size=4, hop_size=8)

    # istft_fft validation & padding branches
    with pytest.raises(ValueError):
        istft_fft([], frame_size=4, hop_size=2)
    with pytest.raises(ValueError):
        istft_fft([[0j, 0j]], frame_size=4, hop_size=2)
    with pytest.raises(ValueError):
        istft_fft([[0j] * 4], frame_size=4, hop_size=2, target_length=0)

    frames = stft_fft([0.1, 0.2, 0.3], frame_size=4, hop_size=2)
    padded_out = istft_fft(frames, frame_size=4, hop_size=2, target_length=32)
    assert len(padded_out) == 32

    # spectral_denoise validation errors
    with pytest.raises(ValueError):
        spectral_denoise([0.1, 0.2, 0.3, 0.4], noise_frames=0)
    with pytest.raises(ValueError):
        spectral_denoise([0.1, 0.2, 0.3, 0.4], reduction_factor=-1.0)
    with pytest.raises(ValueError):
        spectral_denoise([0.1, 0.2, 0.3, 0.4], floor_gain=1.5)

    # separate_sources_cocktail_party flat signal & invalid iterations
    flat = [0.0] * 64
    sources = separate_sources_cocktail_party(
        flat, num_sources=2, frame_size=16, hop_size=8, iterations=2
    )
    assert len(sources) == 2
    assert all(len(src) == 64 for src in sources)

    with pytest.raises(ValueError):
        separate_sources_cocktail_party([0.1, 0.2], num_sources=2, iterations=0)
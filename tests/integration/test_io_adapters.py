"""Integration tests for WAV and image I/O adapters."""

import math
from pathlib import Path

from src.infrastructure.audio_io import load_wav_mono, save_wav_mono
from src.infrastructure.image_io import (
    extract_bw_contour,
    load_grayscale_image,
    save_grayscale_image,
)


def test_wav_round_trip(tmp_path: Path) -> None:
    sample_rate = 8000
    samples = [0.5 * math.sin(2 * math.pi * 440 * i / sample_rate) for i in range(800)]
    out_path = tmp_path / "tone.wav"

    save_wav_mono(out_path, samples, sample_rate)
    loaded = load_wav_mono(out_path)

    assert loaded.sample_rate == sample_rate
    assert len(loaded.samples) == len(samples)
    max_err = max(abs(a - b) for a, b in zip(samples, loaded.samples))
    assert max_err < 0.02


def test_grayscale_image_and_contour_round_trip(tmp_path: Path) -> None:
    size = 64
    matrix = [[255.0 for _ in range(size)] for _ in range(size)]
    for i in range(size):
        angle = 2 * math.pi * i / size
        r = int(round(32 + 18 * math.cos(angle)))
        c = int(round(32 + 18 * math.sin(angle)))
        matrix[r][c] = 0.0

    img_path = tmp_path / "circle.png"
    save_grayscale_image(img_path, matrix)

    loaded = load_grayscale_image(img_path, max_size=64)
    assert len(loaded) == size
    assert len(loaded[0]) == size

    contour = extract_bw_contour(img_path, max_points=64)
    assert len(contour) >= 3
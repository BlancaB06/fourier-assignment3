"""Integration tests for WAV and image I/O adapters."""

import math
from pathlib import Path
import struct
import wave
import pytest
from src.application.validators import ValidationError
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

def _write_raw_wav(
    path: Path,
    *,
    channels: int,
    sampwidth: int,
    framerate: int,
    frames_bytes: bytes,
) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(sampwidth)
        wav_file.setframerate(framerate)
        wav_file.writeframes(frames_bytes)


def test_wav_formats_and_error_branches(tmp_path: Path) -> None:
    # 8-bit unsigned stereo -> mono conversion
    raw_8bit = bytes([128, 140, 116, 128] * 32)
    wav_8 = tmp_path / "stereo8.wav"
    _write_raw_wav(wav_8, channels=2, sampwidth=1, framerate=8000, frames_bytes=raw_8bit)
    loaded_8 = load_wav_mono(wav_8)
    assert loaded_8.sample_rate == 8000
    assert len(loaded_8.samples) == 64

    # 32-bit int mono
    raw_32 = b"".join(struct.pack("<i", 0) for _ in range(16))
    wav_32 = tmp_path / "mono32.wav"
    _write_raw_wav(wav_32, channels=1, sampwidth=4, framerate=16000, frames_bytes=raw_32)
    loaded_32 = load_wav_mono(wav_32)
    assert len(loaded_32.samples) == 16

    # Unsupported sample width (3 bytes)
    wav_24 = tmp_path / "unsupported24.wav"
    _write_raw_wav(wav_24, channels=1, sampwidth=3, framerate=8000, frames_bytes=b"\x00" * 12)
    with pytest.raises(ValidationError):
        load_wav_mono(wav_24)

    # Corrupt WAV header/content
    corrupt_wav = tmp_path / "corrupt.wav"
    corrupt_wav.write_bytes(b"NOT_A_VALID_WAV")
    with pytest.raises(ValidationError):
        load_wav_mono(corrupt_wav)

    # save_wav_mono error branches
    with pytest.raises(ValidationError):
        save_wav_mono(tmp_path / "empty.wav", [], 8000)
    with pytest.raises(ValidationError):
        save_wav_mono(tmp_path / "bad_sr.wav", [0.1, -0.1], 0)

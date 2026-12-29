"""Integration tests for application-layer orchestration services."""

from __future__ import annotations

import math
from pathlib import Path

from src.application.services import (
    run_audio_denoise,
    run_cocktail_party_separation,
    run_convolution2d,
    run_epicycles_from_image,
    run_fft_roundtrip,
    run_image_compression,
    run_polynomial_multiplication,
    sample_epicycle_chain,
)
from src.infrastructure.audio_io import save_wav_mono
from src.infrastructure.image_io import save_grayscale_image


def test_fft_polynomial_and_conv2d_services() -> None:
    fft_res = run_fft_roundtrip([1, 2, 3, 4, 5])
    assert fft_res["original_length"] == 5

    poly_res = run_polynomial_multiplication([1, 2, 3], [4, 5])
    assert poly_res["fft"] == [4.0, 13.0, 22.0, 15.0]

    conv_res = run_convolution2d([[1, 2], [3, 4]], [[1, 0], [0, 1]])
    assert len(conv_res["result"]) == 3  # type: ignore[arg-type]


def test_image_epicycles_and_compression_services(tmp_path: Path) -> None:
    size = 64
    matrix = [[255.0 for _ in range(size)] for _ in range(size)]
    for i in range(size):
        ang = 2 * math.pi * i / size
        r = int(round(32 + 16 * math.cos(ang)))
        c = int(round(32 + 16 * math.sin(ang)))
        matrix[r][c] = 0.0

    img_path = tmp_path / "contour.png"
    save_grayscale_image(img_path, matrix)

    epi_report = run_epicycles_from_image(img_path, max_harmonics=16, num_samples=32)
    assert len(epi_report.reconstructed) == 32
    chain, tip = sample_epicycle_chain(epi_report.coefficients, 0.5)
    assert chain[-1] == tip

    comp_out = tmp_path / "compressed.png"
    comp_report = run_image_compression(img_path, keep_ratio=0.5, output_path=comp_out)
    assert comp_report.output_path == comp_out
    assert comp_out.exists()


def test_audio_denoise_and_cocktail_party_services(tmp_path: Path) -> None:
    sr = 8000
    samples = [
        0.1 * math.sin(2 * math.pi * 200 * i / sr) + 0.2 * math.sin(2 * math.pi * 1200 * i / sr)
        for i in range(1024)
    ]
    wav_path = tmp_path / "mix.wav"
    save_wav_mono(wav_path, samples, sr)

    denoised_out = tmp_path / "clean.wav"
    denoise_report = run_audio_denoise(wav_path, frame_size=128, hop_size=64, output_path=denoised_out)
    assert denoise_report.output_path == denoised_out
    assert denoised_out.exists()

    sep_dir = tmp_path / "sources"
    paths = run_cocktail_party_separation(wav_path, num_sources=2, frame_size=128, hop_size=64, output_dir=sep_dir)
    assert len(paths) == 2
    assert all(isinstance(p, Path) and p.exists() for p in paths)

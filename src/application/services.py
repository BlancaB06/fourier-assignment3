"""Application-layer orchestration services for FFT signal and image processing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from src.application.validators import ValidationError
from src.application.validators import (
    validate_complex_sequence,
    validate_contour_points,
    validate_existing_file,
    validate_finite_numbers,
    validate_matrix_2d,
    validate_polynomial_coeffs,
    validate_positive_int,
    validate_ratio,
)

from src.domain.convolution2d import (
    benchmark_conv2d,
    convolve2d_fft,
    explain_conv2d_speedup,
)

from src.domain.fft import (
    fft_cooley_tukey,
    fft_padded,
    ifft_cooley_tukey,
)

from src.domain.polynomials import (
    benchmark_polynomial_multiplication,
    multiply_polynomials_fft,
    multiply_polynomials_naive,
)
from src.domain.audio_processing import (
    separate_sources_cocktail_party,
    spectral_denoise,
)
from src.infrastructure.audio_io import AudioData, load_wav_mono, save_wav_mono

from src.domain.image_compression import CompressionResult, compress_image_fft
from src.infrastructure.image_io import (
    extract_bw_contour,
    load_grayscale_image,
    save_grayscale_image,
)

from src.domain.epicycles import (
    FourierCoefficient,
    compute_fourier_coefficients,
    evaluate_epicycles_at_time,
    reconstruct_contour,
)

Matrix2D = list[list[float]]

@dataclass(frozen=True)
class AudioDenoiseReport:
    """Output bundle for WAV spectral denoising."""

    sample_rate: int
    original_samples: list[float]
    cleaned_samples: list[float]
    output_path: Path | None = None
@dataclass(frozen=True)
class ImageCompressionReport:
    """Output bundle for FFT image compression."""

    original: Matrix2D
    result: CompressionResult
    output_path: Path | None = None

@dataclass(frozen=True)
class EpicycleReport:
    """Output bundle for Fourier epicycle contour reconstruction."""

    contour: list[tuple[float, float]]
    coefficients: list[FourierCoefficient]
    reconstructed: list[tuple[float, float]]

def run_fft_roundtrip(values: Sequence[complex | float | int]) -> dict[str, object]:
    """Validate sequence, run padded/radix-2 FFT and IFFT, and return summary."""
    validated = validate_complex_sequence(values, min_length=1, name="signal")
    spectrum, original_len = fft_padded(validated)
    reconstructed = ifft_cooley_tukey(spectrum)[:original_len]
    return {
        "original_length": original_len,
        "fft_length": len(spectrum),
        "spectrum": spectrum,
        "reconstructed": reconstructed,
    }


def run_polynomial_multiplication(
    poly_a: Sequence[float | int],
    poly_b: Sequence[float | int],
) -> dict[str, object]:
    """Validate coefficients and compare naive vs FFT polynomial multiplication."""
    a = validate_polynomial_coeffs(poly_a, name="poly_a")
    b = validate_polynomial_coeffs(poly_b, name="poly_b")
    naive = multiply_polynomials_naive(a, b)
    fast = multiply_polynomials_fft(a, b)
    bench = benchmark_polynomial_multiplication(a, b)
    return {
        "naive": naive,
        "fft": fast,
        "benchmark": bench,
    }


def run_convolution2d(
    signal: Sequence[Sequence[float | int]],
    kernel: Sequence[Sequence[float | int]],
) -> dict[str, object]:
    """Validate 2D grids, compute FFT convolution, and attach speedup metrics."""
    sig = validate_matrix_2d(signal, name="signal")
    ker = validate_matrix_2d(kernel, name="kernel")
    result = convolve2d_fft(sig, ker)
    speedup = explain_conv2d_speedup((len(sig), len(sig[0])), (len(ker), len(ker[0])))
    bench = benchmark_conv2d(sig, ker)
    return {
        "result": result,
        "speedup": speedup,
        "benchmark": bench,
    }


def run_audio_denoise(
    wav_path: str | Path,
    *,
    frame_size: int = 256,
    hop_size: int = 128,
    noise_frames: int = 4,
    reduction_factor: float = 1.5,
    output_path: str | Path | None = None,
) -> AudioDenoiseReport:
    """Load mono WAV, apply STFT spectral denoising, and optionally export WAV."""
    audio: AudioData = load_wav_mono(wav_path)
    validated_samples = validate_finite_numbers(audio.samples, min_length=1, name="audio_samples")
    cleaned = spectral_denoise(
        validated_samples,
        frame_size=frame_size,
        hop_size=hop_size,
        noise_frames=noise_frames,
        reduction_factor=reduction_factor,
    )

    saved_path: Path | None = None
    if output_path is not None:
        saved_path = save_wav_mono(output_path, cleaned, audio.sample_rate)

    return AudioDenoiseReport(
        sample_rate=audio.sample_rate,
        original_samples=validated_samples,
        cleaned_samples=cleaned,
        output_path=saved_path,
    )
def run_cocktail_party_separation(
    wav_path: str | Path,
    *,
    num_sources: int = 2,
    frame_size: int = 256,
    hop_size: int = 128,
    output_dir: str | Path | None = None,
) -> list[Path] | list[list[float]]:
    """Separate a WAV mixture into exploratory FFT-masked sources."""
    sources_count = validate_positive_int(
        num_sources, min_value=2, max_value=8, name="num_sources"
    )
    audio = load_wav_mono(wav_path)
    validated_samples = validate_finite_numbers(audio.samples, min_length=1, name="audio_samples")
    separated = separate_sources_cocktail_party(
        validated_samples,
        num_sources=sources_count,
        frame_size=frame_size,
        hop_size=hop_size,
    )

    if output_dir is None:
        return separated

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for idx, src_samples in enumerate(separated, start=1):
        paths.append(save_wav_mono(out_dir / f"source_{idx}.wav", src_samples, audio.sample_rate))
    return paths

def run_image_compression(
    image_path: str | Path,
    *,
    keep_ratio: float = 0.2,
    max_size: int = 256,
    output_path: str | Path | None = None,
) -> ImageCompressionReport:
    """Load grayscale image, compress via 2D FFT, and optionally save output."""
    ratio = validate_ratio(keep_ratio, name="keep_ratio")
    if not (0.0 < ratio <= 1.0):
        raise ValidationError(f"keep_ratio must be in (0, 1], got {ratio}.")
    size_limit = validate_positive_int(max_size, min_value=8, max_value=1024, name="max_size")
    matrix = load_grayscale_image(image_path, max_size=size_limit)
    result = compress_image_fft(matrix, keep_ratio=ratio)

    saved_path: Path | None = None
    if output_path is not None:
        saved_path = save_grayscale_image(output_path, result.reconstructed)

    return ImageCompressionReport(
        original=matrix,
        result=result,
        output_path=saved_path,
    )
def run_epicycles_from_image(
    image_path: str | Path,
    *,
    threshold: int = 128,
    max_points: int = 256,
    max_harmonics: int = 32,
    num_samples: int = 256,
) -> EpicycleReport:
    """Extract BW contour from image and compute Fourier epicycle reconstruction."""
    validated_path = validate_existing_file(
        image_path,
        allowed_extensions={".png", ".jpg", ".jpeg", ".bmp"},
        name="image_path",
    )
    thresh = validate_positive_int(threshold, min_value=1, max_value=254, name="threshold")
    pts_limit = validate_positive_int(max_points, min_value=3, max_value=4096, name="max_points")
    harmonics = validate_positive_int(
        max_harmonics, min_value=1, max_value=4096, name="max_harmonics"
    )
    samples_count = validate_positive_int(
        num_samples, min_value=3, max_value=4096, name="num_samples"
    )

    contour = extract_bw_contour(validated_path, threshold=thresh, max_points=pts_limit)
    validated_contour = validate_contour_points(contour)

    if len(validated_contour) < 3:
        raise ValidationError("Contour must contain at least 3 points.")

    coeffs = compute_fourier_coefficients(validated_contour, max_harmonics=harmonics)
    reconstructed = reconstruct_contour(
        validated_contour,
        num_samples=samples_count,
        max_harmonics=harmonics,
    )
    return EpicycleReport(
        contour=validated_contour,
        coefficients=coeffs,
        reconstructed=reconstructed,
    )
def sample_epicycle_chain(
    coefficients: Sequence[FourierCoefficient],
    t_normalized: float,
) -> tuple[list[complex], complex]:
    """Expose single-frame epicycle chain evaluation for UI animations."""
    return evaluate_epicycles_at_time(coefficients, t_normalized)
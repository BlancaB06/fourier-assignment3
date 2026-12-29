"""WAV audio I/O adapters for the infrastructure layer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import wave
import numpy as np

from src.application.validators import ValidationError, validate_existing_file


@dataclass(frozen=True)
class AudioData:
    """Normalized mono floating-point audio buffer."""

    samples: list[float]
    sample_rate: int


def load_wav_mono(path: str | Path) -> AudioData:
    """Load a PCM WAV file and convert it to mono float samples in [-1.0, 1.0]."""
    resolved = validate_existing_file(path, allowed_extensions={".wav"}, name="audio_path")

    try:
        with wave.open(str(resolved), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            frame_count = wav_file.getnframes()
            raw_bytes = wav_file.readframes(frame_count)
    except (wave.Error, OSError) as exc:
        raise ValidationError(f"Failed to read WAV file '{resolved}': {exc}") from exc

    if channels < 1 or sample_rate <= 0 or frame_count <= 0:
        raise ValidationError("WAV file has invalid header parameters.")

    dtype_map = {1: np.uint8, 2: np.int16, 4: np.int32}
    if sample_width not in dtype_map:
        raise ValidationError(f"Unsupported WAV sample width: {sample_width} bytes.")

    data = np.frombuffer(raw_bytes, dtype=dtype_map[sample_width])
    if sample_width == 1:
        floats = (data.astype(np.float64) - 128.0) / 128.0
    else:
        max_val = float(2 ** (8 * sample_width - 1))
        floats = data.astype(np.float64) / max_val

    if channels > 1:
        usable = (len(floats) // channels) * channels
        floats = floats[:usable].reshape(-1, channels).mean(axis=1)

    return AudioData(samples=[float(x) for x in floats], sample_rate=int(sample_rate))


def save_wav_mono(
    path: str | Path,
    samples: list[float],
    sample_rate: int,
) -> Path:
    """Save mono float samples in [-1.0, 1.0] as a 16-bit PCM WAV file."""
    if not samples:
        raise ValidationError("Cannot save empty audio samples.")
    if sample_rate <= 0:
        raise ValidationError("sample_rate must be positive.")

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)

    arr = np.asarray(samples, dtype=np.float64)
    arr = np.clip(arr, -1.0, 1.0)
    pcm = (arr * 32767.0).astype(np.int16)

    with wave.open(str(resolved), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(int(sample_rate))
        wav_file.writeframes(pcm.tobytes())

    return resolved
"""Strict input validation helpers for the application layer."""

from __future__ import annotations

from collections.abc import Sequence
import math
from pathlib import Path


class ValidationError(ValueError):
    """Raised when user or pipeline input violates domain constraints."""


def validate_finite_numbers(
    values: Sequence[float | int],
    *,
    name: str = "values",
    min_length: int = 1,
    max_length: int | None = None,
) -> list[float]:
    """Validate a 1D sequence of real finite numbers."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValidationError(f"{name} must be a non-string sequence.")
    if len(values) < min_length:
        raise ValidationError(f"{name} must contain at least {min_length} element(s).")
    if max_length is not None and len(values) > max_length:
        raise ValidationError(f"{name} exceeds maximum length of {max_length}.")

    result: list[float] = []
    for idx, item in enumerate(values):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValidationError(f"{name}[{idx}] must be a real number.")
        val = float(item)
        if not math.isfinite(val):
            raise ValidationError(f"{name}[{idx}] must be finite (no NaN or Inf).")
        result.append(val)
    return result


def validate_complex_sequence(
    values: Sequence[complex | float | int],
    *,
    name: str = "signal",
    min_length: int = 1,
    max_length: int | None = None,
) -> list[complex]:
    """Validate a 1D sequence of finite complex or real numbers."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValidationError(f"{name} must be a non-string sequence.")
    if len(values) < min_length:
        raise ValidationError(f"{name} must contain at least {min_length} element(s).")
    if max_length is not None and len(values) > max_length:
        raise ValidationError(f"{name} exceeds maximum length of {max_length}.")

    result: list[complex] = []
    for idx, item in enumerate(values):
        if isinstance(item, bool) or not isinstance(item, (int, float, complex)):
            raise ValidationError(f"{name}[{idx}] must be a numeric value.")
        val = complex(item)
        if not (math.isfinite(val.real) and math.isfinite(val.imag)):
            raise ValidationError(f"{name}[{idx}] must have finite real and imaginary parts.")
        result.append(val)
    return result


def validate_polynomial_coeffs(
    coeffs: Sequence[float | int],
    *,
    name: str = "polynomial",
    max_degree: int = 16384,
) -> list[float]:
    """Validate polynomial coefficients ordered from lowest to highest degree."""
    validated = validate_finite_numbers(
        coeffs,
        name=name,
        min_length=1,
        max_length=max_degree + 1,
    )
    return validated


def validate_matrix_2d(
    matrix: Sequence[Sequence[float | int]],
    *,
    name: str = "matrix",
    max_rows: int = 4096,
    max_cols: int = 4096,
) -> list[list[float]]:
    """Validate a non-empty rectangular 2D matrix of finite real numbers."""
    if isinstance(matrix, (str, bytes)) or not isinstance(matrix, Sequence) or len(matrix) == 0:
        raise ValidationError(f"{name} must be a non-empty 2D sequence.")
    if len(matrix) > max_rows:
        raise ValidationError(f"{name} exceeds maximum row count ({max_rows}).")

    expected_cols: int | None = None
    validated_rows: list[list[float]] = []

    for r_idx, row in enumerate(matrix):
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence) or len(row) == 0:
            raise ValidationError(f"{name}[{r_idx}] must be a non-empty row.")
        if expected_cols is None:
            expected_cols = len(row)
            if expected_cols > max_cols:
                raise ValidationError(f"{name} exceeds maximum column count ({max_cols}).")
        elif len(row) != expected_cols:
            raise ValidationError(f"{name} must be rectangular; row {r_idx} length mismatches.")

        validated_rows.append(validate_finite_numbers(row, name=f"{name}[{r_idx}]"))

    return validated_rows


def validate_ratio(
    value: float | int,
    *,
    name: str = "ratio",
    min_inclusive: float = 0.0,
    max_inclusive: float = 1.0,
) -> float:
    """Validate a normalized ratio/threshold in [min_inclusive, max_inclusive]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be a number.")
    val = float(value)
    if not math.isfinite(val):
        raise ValidationError(f"{name} must be finite.")
    if not (min_inclusive <= val <= max_inclusive):
        raise ValidationError(
            f"{name} must be between {min_inclusive} and {max_inclusive}, got {val}."
        )
    return val


def validate_positive_int(
    value: int,
    *,
    name: str = "count",
    min_value: int = 1,
    max_value: int | None = None,
) -> int:
    """Validate a positive integer parameter."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{name} must be an integer.")
    if value < min_value:
        raise ValidationError(f"{name} must be >= {min_value}, got {value}.")
    if max_value is not None and value > max_value:
        raise ValidationError(f"{name} must be <= {max_value}, got {value}.")
    return value


def validate_existing_file(
    path: str | Path,
    *,
    allowed_extensions: set[str],
    name: str = "file_path",
) -> Path:
    """Validate that a file exists, is a regular file, and has an allowed extension."""
    if not isinstance(path, (str, Path)) or str(path).strip() == "":
        raise ValidationError(f"{name} must be a non-empty path.")
    resolved = Path(path)
    if not resolved.exists() or not resolved.is_file():
        raise ValidationError(f"{name} does not exist or is not a file: {resolved}")

    normalized_exts = {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in allowed_extensions}
    if resolved.suffix.lower() not in normalized_exts:
        raise ValidationError(
            f"{name} has unsupported extension '{resolved.suffix}'. Allowed: {sorted(normalized_exts)}"
        )
    return resolved


def validate_contour_points(
    points: Sequence[tuple[float, float] | list[float]],
    *,
    min_points: int = 3,
    max_points: int = 200_000,
) -> list[tuple[float, float]]:
    """Validate a 2D contour as a sequence of finite (x, y) pairs."""
    if isinstance(points, (str, bytes)) or not isinstance(points, Sequence):
        raise ValidationError("points must be a sequence of (x, y) pairs.")
    if not (min_points <= len(points) <= max_points):
        raise ValidationError(f"points length must be in [{min_points}, {max_points}].")

    validated: list[tuple[float, float]] = []
    for idx, pt in enumerate(points):
        pair = validate_finite_numbers(pt, name=f"points[{idx}]", min_length=2, max_length=2)
        validated.append((pair[0], pair[1]))
    return validated
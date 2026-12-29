"""Unit tests for application-layer input validators."""

from pathlib import Path
import pytest

from src.application.validators import (
    ValidationError,
    validate_complex_sequence,
    validate_contour_points,
    validate_existing_file,
    validate_finite_numbers,
    validate_matrix_2d,
    validate_polynomial_coeffs,
    validate_positive_int,
    validate_ratio,
)


def test_validate_finite_numbers_ok() -> None:
    assert validate_finite_numbers([1, 2.5, -3]) == [1.0, 2.5, -3.0]


@pytest.mark.parametrize("bad_input", [[], "abc", [1, float("nan")], [1, float("inf")], [True]])
def test_validate_finite_numbers_rejects_invalid(bad_input: object) -> None:
    with pytest.raises(ValidationError):
        validate_finite_numbers(bad_input)  # type: ignore[arg-type]


def test_validate_complex_sequence_ok() -> None:
    result = validate_complex_sequence([1, 2 + 3j])
    assert result == [1 + 0j, 2 + 3j]


def test_validate_complex_sequence_rejects_non_finite() -> None:
    with pytest.raises(ValidationError):
        validate_complex_sequence([complex(1, float("nan"))])


def test_validate_polynomial_coeffs_limits() -> None:
    assert validate_polynomial_coeffs([1, 0, -4]) == [1.0, 0.0, -4.0]
    with pytest.raises(ValidationError):
        validate_polynomial_coeffs([1, 2, 3], max_degree=1)


def test_validate_matrix_2d_rectangular_and_rejects_jagged() -> None:
    matrix = validate_matrix_2d([[1, 2], [3, 4]])
    assert matrix == [[1.0, 2.0], [3.0, 4.0]]

    with pytest.raises(ValidationError):
        validate_matrix_2d([[1, 2], [3]])


def test_validate_ratio_bounds() -> None:
    assert validate_ratio(0.5) == 0.5
    with pytest.raises(ValidationError):
        validate_ratio(1.2)
    with pytest.raises(ValidationError):
        validate_ratio(True)  # type: ignore[arg-type]


def test_validate_positive_int_bounds() -> None:
    assert validate_positive_int(8, min_value=2, max_value=16) == 8
    with pytest.raises(ValidationError):
        validate_positive_int(1, min_value=2)
    with pytest.raises(ValidationError):
        validate_positive_int(False)  # type: ignore[arg-type]


def test_validate_existing_file(tmp_path: Path) -> None:
    wav_file = tmp_path / "sample.wav"
    wav_file.write_bytes(b"RIFF")

    assert validate_existing_file(wav_file, allowed_extensions={".wav"}) == wav_file

    with pytest.raises(ValidationError):
        validate_existing_file(wav_file, allowed_extensions={".png"})

    with pytest.raises(ValidationError):
        validate_existing_file(tmp_path / "missing.wav", allowed_extensions={".wav"})


def test_validate_contour_points_ok_and_invalid() -> None:
    pts = validate_contour_points([(0, 0), (1, 0), (0, 1)])
    assert pts == [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]

    with pytest.raises(ValidationError):
        validate_contour_points([(0, 0), (1, 1)])


def test_validators_additional_branches() -> None:
    # validate_finite_numbers
    with pytest.raises(ValidationError):
        validate_finite_numbers([1, 2, 3], min_length=5)
    with pytest.raises(ValidationError):
        validate_finite_numbers([1, 2, 3], max_length=2)
    with pytest.raises(ValidationError):
        validate_finite_numbers([True])  # type: ignore[list-item]

    # validate_complex_sequence
    with pytest.raises(ValidationError):
        validate_complex_sequence("invalid")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        validate_complex_sequence([], min_length=1)
    with pytest.raises(ValidationError):
        validate_complex_sequence([1, 2], max_length=1)
    with pytest.raises(ValidationError):
        validate_complex_sequence([False])  # type: ignore[list-item]
    with pytest.raises(ValidationError):
        validate_complex_sequence([complex(float("inf"), 0.0)])

    # validate_matrix_2d
    with pytest.raises(ValidationError):
        validate_matrix_2d("invalid")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        validate_matrix_2d([[1, 2]], max_rows=0)
    with pytest.raises(ValidationError):
        validate_matrix_2d([[]])
    with pytest.raises(ValidationError):
        validate_matrix_2d([[1, 2, 3]], max_cols=2)

    # validate_ratio & validate_positive_int
    with pytest.raises(ValidationError):
        validate_ratio("0.5")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        validate_ratio(float("nan"))
    with pytest.raises(ValidationError):
        validate_positive_int(True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        validate_positive_int(20, max_value=10)

    # validate_existing_file & validate_contour_points
    with pytest.raises(ValidationError):
        validate_existing_file("", allowed_extensions={".wav"})
    with pytest.raises(ValidationError):
        validate_contour_points("invalid")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        validate_contour_points([(0, 0), (1, 1), (2, 2)], max_points=2)
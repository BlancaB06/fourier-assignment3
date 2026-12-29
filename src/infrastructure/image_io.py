"""Image I/O adapters for grayscale matrices and black-and-white contours."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

from src.application.validators import ValidationError, validate_existing_file

Matrix2D = list[list[float]]
ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def load_grayscale_image(path: str | Path, *, max_size: int = 256) -> Matrix2D:
    """Load an image as a 2D grayscale float matrix, resizing if larger than max_size."""
    resolved = validate_existing_file(
        path,
        allowed_extensions=ALLOWED_IMAGE_EXTS,
        name="image_path",
    )

    try:
        with Image.open(resolved) as img:
            gray = ImageOps.exif_transpose(img).convert("L")
            if max(gray.size) > max_size:
                gray.thumbnail((max_size, max_size))
            arr = np.asarray(gray, dtype=np.float64)
    except (OSError, ValueError) as exc:
        raise ValidationError(f"Failed to load image '{resolved}': {exc}") from exc

    return [[float(val) for val in row] for row in arr]


def save_grayscale_image(path: str | Path, matrix: Matrix2D) -> Path:
    """Save a 2D float matrix clipped to [0, 255] as a grayscale image."""
    if not matrix or not matrix[0]:
        raise ValidationError("Cannot save empty image matrix.")

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)

    arr = np.clip(np.asarray(matrix, dtype=np.float64), 0.0, 255.0).astype(np.uint8)
    Image.fromarray(arr, mode="L").save(resolved)
    return resolved


def extract_bw_contour(
    path: str | Path,
    *,
    threshold: int = 128,
    max_points: int = 512,
) -> list[tuple[float, float]]:
    """Extract a centered (x, y) contour from a black-on-white image."""
    resolved = validate_existing_file(
        path,
        allowed_extensions=ALLOWED_IMAGE_EXTS,
        name="contour_image_path",
    )

    with Image.open(resolved) as img:
        gray = ImageOps.exif_transpose(img).convert("L")
        arr = np.asarray(gray, dtype=np.uint8)

    # Black pixels belong to the contour
    mask = arr < threshold
    coords = np.argwhere(mask)
    if len(coords) < 3:
        raise ValidationError("No continuous black contour found in image.")

    # Order points roughly by angle around centroid for a closed-curve approximation
    ys = coords[:, 0].astype(np.float64)
    xs = coords[:, 1].astype(np.float64)
    cx, cy = float(xs.mean()), float(ys.mean())
    angles = np.arctan2(ys - cy, xs - cx)
    order = np.argsort(angles)

    xs_sorted = xs[order] - cx
    ys_sorted = -(ys[order] - cy)  # invert Y so up is positive

    if len(xs_sorted) > max_points:
        indices = np.linspace(0, len(xs_sorted) - 1, max_points, dtype=int)
        xs_sorted = xs_sorted[indices]
        ys_sorted = ys_sorted[indices]

    return [(float(x), float(y)) for x, y in zip(xs_sorted, ys_sorted)]

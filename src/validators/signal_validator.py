"""Input validation layer for signals, contours, images, and FFT parameters."""

import math
from typing import Any, List, Tuple


class SignalValidationError(ValueError):
    """Raised when input signal, contour, image, or parameter validation fails."""


class SignalValidator:
    """Validates raw inputs before they reach the FFT framework or services layer."""

    @staticmethod
    def _parse_finite_float(value: Any, name: str) -> float:
        """Convert a value to a finite float, rejecting booleans, NaN, and infinity."""
        if isinstance(value, bool):
            raise SignalValidationError(f"{name} must be a real number, not a boolean.")
        try:
            parsed = float(value)
        except (TypeError, ValueError) as exc:
            raise SignalValidationError(f"{name} must be a valid number.") from exc
        if not math.isfinite(parsed):
            raise SignalValidationError(f"{name} must be finite.")
        return parsed

    @classmethod
    def validate_signal_1d(cls, signal: Any, min_length: int = 2) -> List[float]:
        """Validate a 1D numeric signal sequence (e.g., audio samples)."""
        if not isinstance(signal, (list, tuple)):
            raise SignalValidationError("1D signal must be a list or tuple of numbers.")
        if len(signal) < min_length:
            raise SignalValidationError(f"1D signal must contain at least {min_length} samples.")
        return [cls._parse_finite_float(s, f"signal[{i}]") for i, s in enumerate(signal)]

    @classmethod
    def validate_contour(cls, points: Any, min_points: int = 3) -> List[Tuple[float, float]]:
        """Validate a 2D closed contour represented as (x, y) coordinate pairs."""
        if not isinstance(points, (list, tuple)):
            raise SignalValidationError("Contour must be a list or tuple of (x, y) pairs.")
        if len(points) < min_points:
            raise SignalValidationError(f"Contour must contain at least {min_points} points.")
        validated: List[Tuple[float, float]] = []
        for idx, pt in enumerate(points):
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                raise SignalValidationError(f"Contour point at index {idx} must be an (x, y) pair.")
            x = cls._parse_finite_float(pt[0], f"contour[{idx}].x")
            y = cls._parse_finite_float(pt[1], f"contour[{idx}].y")
            validated.append((x, y))
        return validated

    @classmethod
    def validate_matrix_2d(cls, matrix: Any) -> List[List[float]]:
        """Validate a non-empty rectangular 2D numeric matrix (e.g., grayscale image)."""
        if not isinstance(matrix, (list, tuple)) or len(matrix) == 0:
            raise SignalValidationError("2D matrix must be a non-empty list of rows.")
        validated: List[List[float]] = []
        expected_cols = -1
        for r_idx, row in enumerate(matrix):
            if not isinstance(row, (list, tuple)) or len(row) == 0:
                raise SignalValidationError(f"Row {r_idx} must be a non-empty list of numbers.")
            if expected_cols == -1:
                expected_cols = len(row)
            elif len(row) != expected_cols:
                raise SignalValidationError("All rows in the 2D matrix must have the same length.")
            validated.append(
                [cls._parse_finite_float(v, f"matrix[{r_idx}][{c}]") for c, v in enumerate(row)]
            )
        return validated

    @classmethod
    def validate_keep_ratio(cls, ratio: Any) -> float:
        """Validate image compression keep ratio strictly in (0, 1]."""
        val = cls._parse_finite_float(ratio, "Keep ratio")
        if not (0.0 < val <= 1.0):
            raise SignalValidationError("Keep ratio must be in (0, 1].")
        return val

    @classmethod
    def validate_threshold(cls, threshold: Any) -> float:
        """Validate non-negative spectral magnitude threshold for audio denoising."""
        val = cls._parse_finite_float(threshold, "Threshold")
        if val < 0.0:
            raise SignalValidationError("Threshold must be non-negative.")
        return val

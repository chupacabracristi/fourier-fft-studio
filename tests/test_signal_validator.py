"""Unit tests for the SignalValidator input validation layer."""

import pytest
from src.validators.signal_validator import SignalValidationError, SignalValidator


def test_validate_signal_1d() -> None:
    assert SignalValidator.validate_signal_1d([1, 2.5, "3"]) == [1.0, 2.5, 3.0]

    for bad in ("not_a_list", [1.0], [1.0, True], [1.0, "abc"], [1.0, float("nan")], [1.0, float("inf")]):
        with pytest.raises(SignalValidationError):
            SignalValidator.validate_signal_1d(bad)


def test_validate_contour() -> None:
    contour = SignalValidator.validate_contour([(0, 0), (1, 0), (0, 1)])
    assert contour == [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]

    for bad in ("bad", [(0, 0), (1, 1)], [(0, 0), (1, 2, 3), (0, 1)], [(0, 0), "pt", (0, 1)]):
        with pytest.raises(SignalValidationError):
            SignalValidator.validate_contour(bad)


def test_validate_matrix_2d() -> None:
    mat = SignalValidator.validate_matrix_2d([[1, 2], [3, 4]])
    assert mat == [[1.0, 2.0], [3.0, 4.0]]

    for bad in ("bad", [], [[]], ["row"], [[1, 2], [3]]):
        with pytest.raises(SignalValidationError):
            SignalValidator.validate_matrix_2d(bad)


def test_validate_keep_ratio_and_threshold() -> None:
    assert SignalValidator.validate_keep_ratio(0.25) == 0.25
    assert SignalValidator.validate_keep_ratio(1.0) == 1.0
    assert SignalValidator.validate_threshold(0.0) == 0.0
    assert SignalValidator.validate_threshold("5.5") == 5.5

    for bad_ratio in (0.0, -0.5, 1.5, True, "bad"):
        with pytest.raises(SignalValidationError):
            SignalValidator.validate_keep_ratio(bad_ratio)

    for bad_thresh in (-0.1, float("inf"), None):
        with pytest.raises(SignalValidationError):
            SignalValidator.validate_threshold(bad_thresh)

"""Unit tests for custom Cooley-Tukey FFT/IFFT and polynomial multiplication."""

import math
import pytest
from src.fft_framework.cooley_tukey import (
    Complex,
    fft,
    ifft,
    is_power_of_two,
    multiply_polynomials,
    next_power_of_two,
)


def test_complex_operations() -> None:
    z = Complex.from_polar(5.0, math.atan2(4.0, 3.0))
    assert z == Complex(3.0, 4.0)
    assert math.isclose(z.magnitude(), 5.0)
    assert math.isclose(z.phase(), math.atan2(4.0, 3.0))
    assert z.conjugate() == Complex(3.0, -4.0)
    assert (z == "not_complex") is False


def test_power_of_two_helpers() -> None:
    assert is_power_of_two(1) is True
    assert is_power_of_two(8) is True
    assert is_power_of_two(0) is False
    assert is_power_of_two(6) is False
    assert next_power_of_two(1) == 1
    assert next_power_of_two(5) == 8
    assert next_power_of_two(8) == 8
    with pytest.raises(ValueError):
        next_power_of_two(0)


def test_fft_and_ifft_accuracy() -> None:
    assert fft([Complex(4.0, -1.0)]) == [Complex(4.0, -1.0)]
    assert fft([1, 0, 0, 0]) == [Complex(1, 0)] * 4

    spectrum = fft([1, 2, 3, 4])
    assert spectrum == [
        Complex(10, 0),
        Complex(-2, 2),
        Complex(-2, 0),
        Complex(-2, -2),
    ]
    assert ifft(spectrum) == [Complex(1, 0), Complex(2, 0), Complex(3, 0), Complex(4, 0)]

    with pytest.raises(ValueError):
        fft([])
    with pytest.raises(ValueError):
        fft([1, 2, 3])
    with pytest.raises(ValueError):
        ifft([Complex(1, 0), Complex(2, 0), Complex(3, 0)])
    with pytest.raises(TypeError):
        fft([1, "bad"])


def test_fast_polynomial_multiplication() -> None:
    res1 = multiply_polynomials([1, 2], [3, 4])
    assert all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(res1, [3, 10, 8]))

    p = [2.0, -1.0, 3.0, 0.5, 4.0]
    q = [1.0, 2.0, -3.0, 1.5]
    naive = [0.0] * (len(p) + len(q) - 1)
    for i, ci in enumerate(p):
        for j, cj in enumerate(q):
            naive[i + j] += ci * cj

    fast = multiply_polynomials(p, q)
    assert len(fast) == len(naive)
    assert all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(fast, naive))

    with pytest.raises(ValueError):
        multiply_polynomials([], [1, 2])
    with pytest.raises(ValueError):
        multiply_polynomials([1, 2], [])

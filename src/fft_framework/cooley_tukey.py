"""Cooley-Tukey Fast Fourier Transform (FFT/IFFT) and fast polynomial multiplication."""

import math
from typing import List, Sequence, Union


class Complex:
    """Lightweight complex number built from scratch for FFT computations."""

    def __init__(self, real: float = 0.0, imag: float = 0.0) -> None:
        """Initialize a complex number with real and imaginary components."""
        self.real = float(real)
        self.imag = float(imag)

    @classmethod
    def from_polar(cls, magnitude: float, angle: float) -> "Complex":
        """Create a complex number from polar coordinates r * e^(i * angle)."""
        return cls(magnitude * math.cos(angle), magnitude * math.sin(angle))

    def magnitude(self) -> float:
        """Return the modulus sqrt(real^2 + imag^2)."""
        return math.hypot(self.real, self.imag)

    def phase(self) -> float:
        """Return the phase angle in radians."""
        return math.atan2(self.imag, self.real)

    def conjugate(self) -> "Complex":
        """Return the complex conjugate (real - imag * i)."""
        return Complex(self.real, -self.imag)

    def __add__(self, other: "Complex") -> "Complex":
        """Add two complex numbers."""
        return Complex(self.real + other.real, self.imag + other.imag)

    def __sub__(self, other: "Complex") -> "Complex":
        """Subtract two complex numbers."""
        return Complex(self.real - other.real, self.imag - other.imag)

    def __mul__(self, other: "Complex") -> "Complex":
        """Multiply two complex numbers."""
        return Complex(
            self.real * other.real - self.imag * other.imag,
            self.real * other.imag + self.imag * other.real,
        )

    def __eq__(self, other: object) -> bool:
        """Compare two complex numbers within floating-point tolerance."""
        if not isinstance(other, Complex):
            return False
        return math.isclose(self.real, other.real, rel_tol=1e-9, abs_tol=1e-9) and (
            math.isclose(self.imag, other.imag, rel_tol=1e-9, abs_tol=1e-9)
        )


def _to_complex(value: Union[int, float, Complex]) -> Complex:
    """Convert a real scalar or Complex instance into a Complex object."""
    if isinstance(value, Complex):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return Complex(float(value), 0.0)
    raise TypeError(f"Unsupported sample type: {type(value).__name__}")


def is_power_of_two(n: int) -> bool:
    """Return True iff n is a strictly positive power of two."""
    return n > 0 and (n & (n - 1)) == 0


def next_power_of_two(n: int) -> int:
    """Return the smallest power of two greater than or equal to n.

    Raises:
        ValueError: If n < 1.
    """
    if n < 1:
        raise ValueError("Size must be at least 1.")
    power = 1
    while power < n:
        power <<= 1
    return power


def _cooley_tukey_recursive(values: List[Complex], invert: bool) -> List[Complex]:
    """Core O(n log n) radix-2 Cooley-Tukey butterfly recursion."""
    n = len(values)
    if n == 1:
        return [values[0]]

    even = _cooley_tukey_recursive(values[0::2], invert)
    odd = _cooley_tukey_recursive(values[1::2], invert)

    sign = 1.0 if invert else -1.0
    angle_step = (2.0 * math.pi / n) * sign

    output = [Complex(0.0, 0.0)] * n
    half = n // 2
    for k in range(half):
        twiddle = Complex.from_polar(1.0, angle_step * k)
        term = twiddle * odd[k]
        output[k] = even[k] + term
        output[k + half] = even[k] - term
    return output


def fft(signal: Sequence[Union[int, float, Complex]]) -> List[Complex]:
    """Compute the Discrete Fourier Transform in O(n log n) using Cooley-Tukey FFT.

    Raises:
        ValueError: If signal is empty or its length is not a power of two.
    """
    n = len(signal)
    if not is_power_of_two(n):
        raise ValueError("FFT input length must be a positive power of two.")
    complex_signal = [_to_complex(sample) for sample in signal]
    return _cooley_tukey_recursive(complex_signal, invert=False)


def ifft(spectrum: Sequence[Union[int, float, Complex]]) -> List[Complex]:
    """Compute the Inverse Discrete Fourier Transform in O(n log n).

    Raises:
        ValueError: If spectrum is empty or its length is not a power of two.
    """
    n = len(spectrum)
    if not is_power_of_two(n):
        raise ValueError("IFFT input length must be a positive power of two.")
    complex_spectrum = [_to_complex(bin_val) for bin_val in spectrum]
    raw = _cooley_tukey_recursive(complex_spectrum, invert=True)
    return [Complex(val.real / n, val.imag / n) for val in raw]


def multiply_polynomials(
    poly_a: Sequence[float], poly_b: Sequence[float]
) -> List[float]:
    """Multiply two polynomials in O(n log n) time using FFT and IFFT.

    Polynomials are given in ascending degree order: [c0, c1, c2, ...] -> c0 + c1*x + c2*x^2 + ...

    Raises:
        ValueError: If either polynomial coefficient list is empty.
    """
    if not poly_a or not poly_b:
        raise ValueError("Polynomials cannot be empty.")

    result_len = len(poly_a) + len(poly_b) - 1
    size = next_power_of_two(result_len)

    padded_a = [_to_complex(c) for c in poly_a] + [Complex(0.0, 0.0)] * (size - len(poly_a))
    padded_b = [_to_complex(c) for c in poly_b] + [Complex(0.0, 0.0)] * (size - len(poly_b))

    fft_a = fft(padded_a)
    fft_b = fft(padded_b)
    pointwise = [fft_a[i] * fft_b[i] for i in range(size)]

    product = ifft(pointwise)
    return [product[i].real for i in range(result_len)]

# tests for epicycles, denoising, cocktail party separation, image compression and 2d conv

import math
import pytest

from src.services.fourier_services import (
    compress_image,
    compute_epicycles,
    convolve_2d,
    denoise_signal,
    evaluate_epicycles,
    separate_band,
)
from src.validators.signal_validator import SignalValidationError


# square contour should reconstruct back to its original corners
def test_epicycles_contour_and_errors() -> None:
    square = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)]
    epicycles = compute_epicycles(square)
    assert len(epicycles) == 4

    for idx, expected in enumerate(square):
        chain = evaluate_epicycles(epicycles, idx / 4.0)
        tip = chain[-1]
        assert math.isclose(tip[0], expected[0], abs_tol=1e-6)
        assert math.isclose(tip[1], expected[1], abs_tol=1e-6)

    # partial reconstruction with fewer terms plus non power of 2 contour
    short_chain = evaluate_epicycles(epicycles, 0.25, max_terms=2)
    assert len(short_chain) == 3

    triangle = [(0.0, 1.0), (-1.0, -1.0), (1.0, -1.0)]
    assert len(compute_epicycles(triangle)) == 4

    with pytest.raises(SignalValidationError):
        evaluate_epicycles([], 0.0)
    for bad_terms in (0, -2, True, "2"):
        with pytest.raises(SignalValidationError):
            evaluate_epicycles(epicycles, 0.0, max_terms=bad_terms)


# denoising should wipe small high frequency noise and keep the clean sine wave
def test_denoise_and_cocktail_party_separation() -> None:
    n = 16
    voice_a = [2.0 * math.sin(2.0 * math.pi * 1 * i / n) for i in range(n)]
    voice_b = [1.5 * math.cos(2.0 * math.pi * 4 * i / n) for i in range(n)]
    weak_noise = [0.05 * math.sin(2.0 * math.pi * 6 * i / n) for i in range(n)]

    noisy = [a + w for a, w in zip(voice_a, weak_noise)]
    cleaned = denoise_signal(noisy, threshold=2.0)
    assert all(math.isclose(c, a, abs_tol=1e-6) for c, a in zip(cleaned, voice_a))

    # cocktail party mix of 2 speakers at freq 1 and freq 4
    mixed = [a + b for a, b in zip(voice_a, voice_b)]
    iso_a = separate_band(mixed, 1, 2)
    iso_b = separate_band(mixed, 3, 5)
    assert all(math.isclose(x, a, abs_tol=1e-6) for x, a in zip(iso_a, voice_a))
    assert all(math.isclose(x, b, abs_tol=1e-6) for x, b in zip(iso_b, voice_b))

    for bad_lo, bad_hi in ((True, 2), (1, False), ("1", 2), (-1, 2), (3, 1), (0, 20)):
        with pytest.raises(SignalValidationError):
            separate_band(mixed, bad_lo, bad_hi)


# test 2d image compression and fast 2d convolution
def test_image_compression_and_convolution() -> None:
    img = [
        [10.0, 20.0, 30.0],
        [40.0, 50.0, 60.0],
        [70.0, 80.0, 90.0],
    ]
    rec_full, kept_full, total = compress_image(img, keep_ratio=1.0)
    assert kept_full == total == 16
    for r in range(3):
        for c in range(3):
            assert math.isclose(rec_full[r][c], img[r][c], abs_tol=1e-6)

    rec_small, kept_small, _ = compress_image(img, keep_ratio=0.25)
    assert kept_small == 4
    assert len(rec_small) == 3 and len(rec_small[0]) == 3

    # exact 2d linear convolution check: [[1, 2], [3, 4]] * [[1, 0], [0, 2]]
    a = [[1.0, 2.0], [3.0, 4.0]]
    k = [[1.0, 0.0], [0.0, 2.0]]
    expected = [
        [1.0, 2.0, 0.0],
        [3.0, 6.0, 4.0],
        [0.0, 6.0, 8.0],
    ]
    conv = convolve_2d(a, k)
    assert len(conv) == 3 and len(conv[0]) == 3
    for r in range(3):
        for c in range(3):
            assert math.isclose(conv[r][c], expected[r][c], abs_tol=1e-6)

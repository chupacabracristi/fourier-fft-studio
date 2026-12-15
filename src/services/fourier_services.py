# services layer for epicycles, audio denoising, cocktail party and 2d image fft

from dataclasses import dataclass
import math
from typing import List, Optional, Sequence, Tuple

from src.fft_framework.cooley_tukey import Complex, fft, ifft, next_power_of_two
from src.validators.signal_validator import SignalValidationError, SignalValidator


@dataclass(frozen=True)
class Epicycle:
    freq: int
    amp: float
    phase: float


# turn a closed 2d contour into sorted rotating epicycles using our custom fft
def compute_epicycles(points: Sequence[Tuple[float, float]]) -> List[Epicycle]:
    pts = SignalValidator.validate_contour(points)
    m = len(pts)
    n = next_power_of_two(m)

    # resample evenly around the closed loop so length is a power of 2
    samples: List[Complex] = []
    for i in range(n):
        pos = (i * m) / n
        idx = int(pos) % m
        nxt = (idx + 1) % m
        frac = pos - int(pos)
        x = pts[idx][0] * (1.0 - frac) + pts[nxt][0] * frac
        y = pts[idx][1] * (1.0 - frac) + pts[nxt][1] * frac
        samples.append(Complex(x, y))

    spectrum = fft(samples)
    circles: List[Epicycle] = []
    for k in range(n):
        freq = k if k <= n // 2 else k - n
        amp = spectrum[k].magnitude() / n
        phase = spectrum[k].phase()
        circles.append(Epicycle(freq=freq, amp=amp, phase=phase))

    # biggest circles first so the animation looks nice
    circles.sort(key=lambda c: c.amp, reverse=True)
    return circles


# compute all joint positions of the epicycle chain at time t in [0, 1)
def evaluate_epicycles(
    epicycles: Sequence[Epicycle], t: float, max_terms: Optional[int] = None
) -> List[Tuple[float, float]]:
    if not epicycles:
        raise SignalValidationError("epicycles list cant be empty")

    if max_terms is not None:
        if isinstance(max_terms, bool) or not isinstance(max_terms, int) or max_terms < 1:
            raise SignalValidationError("max_terms must be a positive int")
        used = epicycles[:max_terms]
    else:
        used = epicycles

    x, y = 0.0, 0.0
    chain: List[Tuple[float, float]] = [(x, y)]
    for ep in used:
        angle = 2.0 * math.pi * ep.freq * t + ep.phase
        x += ep.amp * math.cos(angle)
        y += ep.amp * math.sin(angle)
        chain.append((x, y))
    return chain


# remove weak noise frequncies below a magnitude threshold
def denoise_signal(signal: Sequence[float], threshold: float) -> List[float]:
    clean = SignalValidator.validate_signal_1d(signal)
    thresh = SignalValidator.validate_threshold(threshold)
    n = next_power_of_two(len(clean))

    padded = list(clean) + [0.0] * (n - len(clean))
    spec = fft(padded)
    filtered = [c if c.magnitude() >= thresh else Complex(0.0, 0.0) for c in spec]
    rec = ifft(filtered)
    return [rec[i].real for i in range(len(clean))]


# isolate a single source by keeping only bins in [low_bin, high_bin] (cocktail party)
def separate_band(signal: Sequence[float], low_bin: int, high_bin: int) -> List[float]:
    clean = SignalValidator.validate_signal_1d(signal)
    if (
        isinstance(low_bin, bool)
        or isinstance(high_bin, bool)
        or not isinstance(low_bin, int)
        or not isinstance(high_bin, int)
    ):
        raise SignalValidationError("frequency bins must be ints")
    if low_bin < 0 or high_bin < low_bin:
        raise SignalValidationError("invalid frequency band range")

    n = next_power_of_two(len(clean))
    if high_bin > n // 2:
        raise SignalValidationError(f"high_bin cant exceed {n // 2}")

    padded = list(clean) + [0.0] * (n - len(clean))
    spec = fft(padded)
    kept: List[Complex] = []
    for k in range(n):
        dist = min(k, n - k)
        if low_bin <= dist <= high_bin:
            kept.append(spec[k])
        else:
            kept.append(Complex(0.0, 0.0))

    rec = ifft(kept)
    return [rec[i].real for i in range(len(clean))]


# 2d fft by running 1d fft on rows and then on cols
def fft_2d(matrix: List[List[Complex]]) -> List[List[Complex]]:
    row_done = [fft(row) for row in matrix]
    rows, cols = len(row_done), len(row_done[0])
    transposed = [[row_done[r][c] for r in range(rows)] for c in range(cols)]
    col_done = [fft(col) for col in transposed]
    return [[col_done[c][r] for c in range(cols)] for r in range(rows)]


# 2d inverse fft
def ifft_2d(matrix: List[List[Complex]]) -> List[List[Complex]]:
    row_done = [ifft(row) for row in matrix]
    rows, cols = len(row_done), len(row_done[0])
    transposed = [[row_done[r][c] for r in range(rows)] for c in range(cols)]
    col_done = [ifft(col) for col in transposed]
    return [[col_done[c][r] for c in range(cols)] for r in range(rows)]


# pad a real matrix with zeros up to target rows and cols
def _pad_matrix(mat: List[List[float]], target_r: int, target_c: int) -> List[List[Complex]]:
    out = [[Complex(0.0, 0.0) for _ in range(target_c)] for _ in range(target_r)]
    for r, row in enumerate(mat):
        for c, val in enumerate(row):
            out[r][c] = Complex(val, 0.0)
    return out


# compress a grayscale image by keeping only the strongest fraction of 2d fft bins
def compress_image(
    matrix: Sequence[Sequence[float]], keep_ratio: float
) -> Tuple[List[List[float]], int, int]:
    mat = SignalValidator.validate_matrix_2d(matrix)
    ratio = SignalValidator.validate_keep_ratio(keep_ratio)

    orig_r, orig_c = len(mat), len(mat[0])
    r_pad = next_power_of_two(orig_r)
    c_pad = next_power_of_two(orig_c)

    spec = fft_2d(_pad_matrix(mat, r_pad, c_pad))
    total = r_pad * c_pad
    keep_count = max(1, int(round(ratio * total)))

    # pick the top keep_count bins by magnitude
    ranked = [
        (spec[r][c].magnitude(), r, c)
        for r in range(r_pad)
        for c in range(c_pad)
    ]
    ranked.sort(key=lambda item: item[0], reverse=True)
    keep_coords = {(r, c) for _, r, c in ranked[:keep_count]}

    filtered = [
        [spec[r][c] if (r, c) in keep_coords else Complex(0.0, 0.0) for c in range(c_pad)]
        for r in range(r_pad)
    ]
    rec = ifft_2d(filtered)
    cropped = [[rec[r][c].real for c in range(orig_c)] for r in range(orig_r)]
    return cropped, keep_count, total


# fast 2d linear convolution via 2d fft pointwise multiplication
def convolve_2d(
    matrix: Sequence[Sequence[float]], kernel: Sequence[Sequence[float]]
) -> List[List[float]]:
    img = SignalValidator.validate_matrix_2d(matrix)
    ker = SignalValidator.validate_matrix_2d(kernel)

    out_r = len(img) + len(ker) - 1
    out_c = len(img[0]) + len(ker[0]) - 1
    r_pad = next_power_of_two(out_r)
    c_pad = next_power_of_two(out_c)

    f_img = fft_2d(_pad_matrix(img, r_pad, c_pad))
    f_ker = fft_2d(_pad_matrix(ker, r_pad, c_pad))
    prod = [
        [f_img[r][c] * f_ker[r][c] for c in range(c_pad)]
        for r in range(r_pad)
    ]
    rec = ifft_2d(prod)
    return [[rec[r][c].real for c in range(out_c)] for r in range(out_r)]

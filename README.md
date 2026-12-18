# Fourier & FFT Studio (Assignment 3)

Interactive desktop application demonstrating the Fast Fourier Transform (Cooley-Tukey radix-2 FFT/IFFT implemented from scratch in pure Python 3.13) across three real-world domains: epicycle contour drawing, 1D audio denoising & Cocktail Party frequency separation, and 2D image compression & fast convolution.

## Architecture

- `src/fft_framework/` - custom `Complex` arithmetic and radix-2 Cooley-Tukey `fft`, `ifft`, and `next_power_of_two` with zero external FFT libraries.
- `src/validators/` - input validation for 1D signals, 2D contours, 2D image matrices, denoising thresholds, and compression ratios.
- `src/services/` - application algorithms built on top of `cooley_tukey`: `compute_epicycles`, `evaluate_epicycles`, `denoise_signal`, `separate_band`, `fft_2d`, `ifft_2d`, `compress_image`, and `convolve_2d`.
- `src/gui/` - three-tab Tkinter desktop studio (`Epicycles Drawing`, `Audio Denoise & Cocktail Party`, `2D Image FFT`).
- `tests/` - unit and integration test suite with **100% statement coverage** across `fft_framework`, `validators`, and `services`.
- `docs/api/` - auto-generated HTML API documentation (`pdoc`).
- `docs/USER_MANUAL.md` - tab-by-tab usage guide.

## Installation & Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Application

```bash
python -m src.gui.main
```

## Running Tests & Coverage

```bash
pytest --cov=src/fft_framework --cov=src/validators --cov=src/services --cov-report=term-missing
```

## Regenerating API Documentation

```bash
PYTHONPATH=. pdoc src -o docs/api
```

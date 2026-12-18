# User Manual - Fourier & FFT Studio

## 1. Launching the Studio

Activate the virtual environment and launch the GUI from the project root:

```bash
source .venv/bin/activate
python -m src.gui.main
```

## 2. Tabs & Features

1. **Tab 1 - Epicycles Drawing:**
   - Choose a closed contour preset (*Heart*, *Five Point Star*, *Infinity Loop*, *Square*).
   - Set **Harmonics (max terms)** to control how many sorted rotating circles approximate the shape, then click **Apply / Validate** and **Play Animation**.

2. **Tab 2 - Audio Denoise & Cocktail Party:**
   - **Denoise Signal:** Zeroes out weak high-frequency noise bins whose magnitude is below **Denoise Threshold** before running IFFT.
   - **Cocktail Party Modes:** Isolates either the low-frequency voice, high-frequency voice, or any custom frequency bin range `[low, high]` (`0..32`).

3. **Tab 3 - 2D Image FFT (Compress & Convolve):**
   - Pick a 2D grayscale pattern (*Smiley Face*, *Circle & Cross*, *Checkerboard*, *Letter F*).
   - **Compress (FFT):** Keeps only the top fraction (`Keep Ratio`, `0 < r <= 1`) of 2D FFT coefficients by magnitude and reconstructs the image via 2D IFFT.
   - **2D Convolution:** Applies *Box Blur*, *Sharpen*, or *Edge Detect* via pointwise multiplication in the 2D FFT domain.

## 3. Testing Input Validation

- On Tab 1, enter `0` or `-2` in **Harmonics** and click **Apply / Validate**.
- On Tab 2, enter a negative threshold or `Low Bin > High Bin` and click **Run / Validate**.
- On Tab 3, enter `1.5` in **Keep Ratio** and click **Apply / Validate**.
In every case, `SignalValidator` catches the bad parameter and shows a warning dialog without crashing.

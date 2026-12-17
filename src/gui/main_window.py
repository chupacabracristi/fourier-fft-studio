# main desktop app for fourier fft studio with epicycles, audio and 2d image tabs

import math
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any, List, Optional, Tuple

from src.gui.canvases import EpicycleCanvas, ImageCanvas, SignalCanvas
from src.services.fourier_services import (
    Epicycle,
    compress_image,
    compute_epicycles,
    convolve_2d,
    denoise_signal,
    separate_band,
)
from src.validators.signal_validator import SignalValidationError


# try to convert entry text to float or leave raw string so validator throws cleanly
def _parse_float_or_raw(text: str) -> Any:
    try:
        return float(text.strip())
    except ValueError:
        return text


def _parse_int_or_raw(text: str) -> Any:
    try:
        return int(text.strip())
    except ValueError:
        return text


# built in 2d contour presets for the epicycle tab
def _make_contour(name: str, count: int = 64) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    if name == "Heart":
        for i in range(count):
            ang = 2.0 * math.pi * i / count
            x = 16.0 * (math.sin(ang) ** 3)
            y = 13.0 * math.cos(ang) - 5.0 * math.cos(2 * ang) - 2.0 * math.cos(3 * ang) - math.cos(4 * ang)
            pts.append((x / 16.0, y / 16.0))
    elif name == "Five Point Star":
        verts = []
        for i in range(10):
            ang = math.pi / 2.0 + i * math.pi / 5.0
            r = 1.0 if i % 2 == 0 else 0.42
            verts.append((r * math.cos(ang), r * math.sin(ang)))
        per_edge = max(count // 10, 4)
        for i in range(10):
            x0, y0 = verts[i]
            x1, y1 = verts[(i + 1) % 10]
            for s in range(per_edge):
                f = s / per_edge
                pts.append((x0 + (x1 - x0) * f, y0 + (y1 - y0) * f))
    elif name == "Infinity Loop":
        for i in range(count):
            ang = 2.0 * math.pi * i / count
            pts.append((math.sin(ang), 0.55 * math.sin(2.0 * ang)))
    else:
        corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
        per_side = count // 4
        for i in range(4):
            x0, y0 = corners[i]
            x1, y1 = corners[(i + 1) % 4]
            for s in range(per_side):
                f = s / per_side
                pts.append((x0 + (x1 - x0) * f, y0 + (y1 - y0) * f))
    return pts


# built in 16x16 grayscale patterns for 2d fft compression and convolution
def _make_pattern(name: str, size: int = 16) -> List[List[float]]:
    mat = [[20.0 for _ in range(size)] for _ in range(size)]
    if name == "Checkerboard":
        for r in range(size):
            for c in range(size):
                mat[r][c] = 235.0 if ((r // 2 + c // 2) % 2 == 0) else 25.0
    elif name == "Circle & Cross":
        mid = (size - 1) / 2.0
        for r in range(size):
            for c in range(size):
                dist = math.hypot(r - mid, c - mid)
                if abs(dist - 5.5) < 1.2 or r == size // 2 or c == size // 2:
                    mat[r][c] = 240.0
    elif name == "Letter F":
        for r in range(2, 14):
            mat[r][4] = 240.0
            mat[r][5] = 240.0
        for c in range(4, 12):
            mat[2][c] = 240.0
            mat[3][c] = 240.0
        for c in range(4, 10):
            mat[7][c] = 240.0
            mat[8][c] = 240.0
    else:
        # smiley face
        mid = (size - 1) / 2.0
        for r in range(size):
            for c in range(size):
                d = math.hypot(r - mid, c - mid)
                if abs(d - 6.0) < 1.1:
                    mat[r][c] = 235.0
                if (r in (5, 6) and c in (5, 10)) or (r == 10 and 5 <= c <= 10) or (r == 9 and c in (4, 11)):
                    mat[r][c] = 245.0
    return mat


class MainWindow(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Fourier & FFT Studio — Epicycles, Audio & 2D Images")
        self.geometry("1160x680")
        self.minsize(980, 580)

        self._epicycles: List[Epicycle] = []
        self._epi_t: float = 0.0
        self._epi_job: Optional[str] = None

        self._build_ui()
        self._load_epicycles()
        self._run_audio()
        self._run_image()

        # bring window to front on macos
        self.lift()
        self.attributes("-topmost", True)
        self.after(200, lambda: self.attributes("-topmost", False))

    def _build_ui(self) -> None:
        nb = ttk.Notebook(self)
        nb.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        tab_epi = ttk.Frame(nb, padding=8)
        tab_aud = ttk.Frame(nb, padding=8)
        tab_img = ttk.Frame(nb, padding=8)
        nb.add(tab_epi, text="1. Epicycles Drawing")
        nb.add(tab_aud, text="2. Audio Denoise & Cocktail Party")
        nb.add(tab_img, text="3. 2D Image FFT (Compress & Convolve)")

        self._build_epicycle_tab(tab_epi)
        self._build_audio_tab(tab_aud)
        self._build_image_tab(tab_img)

    # tab 1: epicycles
    def _build_epicycle_tab(self, parent: ttk.Frame) -> None:
        ctrl = ttk.Frame(parent, width=250)
        ctrl.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        ctrl.pack_propagate(False)

        ttk.Label(ctrl, text="Contour Preset:", font=("Helvetica", 11, "bold")).pack(anchor="w")
        self._shape_var = tk.StringVar(value="Heart")
        cb = ttk.Combobox(
            ctrl, textvariable=self._shape_var, state="readonly",
            values=("Heart", "Five Point Star", "Infinity Loop", "Square"),
        )
        cb.pack(fill=tk.X, pady=(2, 10))
        cb.bind("<<ComboboxSelected>>", lambda _e: self._load_epicycles())

        ttk.Label(ctrl, text="Harmonics (max terms):", font=("Helvetica", 11, "bold")).pack(anchor="w")
        self._terms_var = tk.StringVar(value="24")
        ttk.Entry(ctrl, textvariable=self._terms_var).pack(fill=tk.X, pady=(2, 8))
        ttk.Button(ctrl, text="Apply / Validate", command=self._load_epicycles).pack(fill=tk.X, pady=(0, 12))

        self._play_btn = ttk.Button(ctrl, text="Play Animation", command=self._toggle_epi_play)
        self._play_btn.pack(fill=tk.X, pady=3)
        ttk.Button(ctrl, text="Reset Trail", command=self._reset_epi).pack(fill=tk.X, pady=3)

        self._epi_info = tk.StringVar(value="")
        ttk.Label(ctrl, textvariable=self._epi_info, wraplength=230, justify=tk.LEFT).pack(anchor="w", pady=(14, 0))

        self._epi_canvas = EpicycleCanvas(parent)
        self._epi_canvas.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    def _load_epicycles(self) -> None:
        self._stop_epi_play()
        pts = _make_contour(self._shape_var.get())
        eps = compute_epicycles(pts)
        raw_terms = _parse_int_or_raw(self._terms_var.get())
        # validate terms count through our service before drawing
        try:
            from src.services.fourier_services import evaluate_epicycles
            evaluate_epicycles(eps, 0.0, max_terms=raw_terms)
        except SignalValidationError as exc:
            messagebox.showwarning("Invalid Parameter", str(exc))
            return

        self._epicycles = eps
        self._epi_t = 0.0
        used = min(raw_terms, len(eps))
        self._epi_canvas.set_data(pts, eps, used)
        self._epi_info.set(f"Total FFT circles: {len(eps)}\nActive harmonics: {used}\nClick Play to trace contour.")

    def _stop_epi_play(self) -> None:
        if self._epi_job is not None:
            self.after_cancel(self._epi_job)
            self._epi_job = None
        self._play_btn.config(text="Play Animation")

    def _toggle_epi_play(self) -> None:
        if self._epi_job is not None:
            self._stop_epi_play()
            return
        self._play_btn.config(text="Pause")
        self._tick_epi()

    def _tick_epi(self) -> None:
        self._epi_t += 1.0 / 110.0
        reset = False
        if self._epi_t >= 1.0:
            self._epi_t -= 1.0
            reset = True
        self._epi_canvas.set_time(self._epi_t, reset_trail=reset)
        self._epi_job = self.after(30, self._tick_epi)

    def _reset_epi(self) -> None:
        self._stop_epi_play()
        self._epi_t = 0.0
        self._epi_canvas.set_time(0.0, reset_trail=True)

    # tab 2: audio denoise and cocktail party
    def _build_audio_tab(self, parent: ttk.Frame) -> None:
        ctrl = ttk.Frame(parent, width=250)
        ctrl.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        ctrl.pack_propagate(False)

        ttk.Label(ctrl, text="Processing Mode:", font=("Helvetica", 11, "bold")).pack(anchor="w")
        self._aud_mode = tk.StringVar(value="Denoise Signal")
        cb = ttk.Combobox(
            ctrl, textvariable=self._aud_mode, state="readonly",
            values=(
                "Denoise Signal",
                "Cocktail Party: Isolate Low Voice",
                "Cocktail Party: Isolate High Voice",
                "Cocktail Party: Custom Band",
            ),
        )
        cb.pack(fill=tk.X, pady=(2, 10))
        cb.bind("<<ComboboxSelected>>", lambda _e: self._on_audio_mode_change())

        ttk.Label(ctrl, text="Denoise Threshold:").pack(anchor="w")
        self._thresh_var = tk.StringVar(value="10.0")
        ttk.Entry(ctrl, textvariable=self._thresh_var).pack(fill=tk.X, pady=(2, 8))

        ttk.Label(ctrl, text="Band Low Bin (0..32):").pack(anchor="w")
        self._low_var = tk.StringVar(value="1")
        ttk.Entry(ctrl, textvariable=self._low_var).pack(fill=tk.X, pady=(2, 8))

        ttk.Label(ctrl, text="Band High Bin (0..32):").pack(anchor="w")
        self._high_var = tk.StringVar(value="4")
        ttk.Entry(ctrl, textvariable=self._high_var).pack(fill=tk.X, pady=(2, 10))

        ttk.Button(ctrl, text="Run / Validate", command=self._run_audio).pack(fill=tk.X)

        self._aud_info = tk.StringVar(value="")
        ttk.Label(ctrl, textvariable=self._aud_info, wraplength=230, justify=tk.LEFT).pack(anchor="w", pady=(14, 0))

        self._sig_canvas = SignalCanvas(parent)
        self._sig_canvas.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    def _on_audio_mode_change(self) -> None:
        mode = self._aud_mode.get()
        if mode == "Cocktail Party: Isolate Low Voice":
            self._low_var.set("1")
            self._high_var.set("4")
        elif mode == "Cocktail Party: Isolate High Voice":
            self._low_var.set("7")
            self._high_var.set("12")
        self._run_audio()

    def _run_audio(self) -> None:
        n = 64
        mode = self._aud_mode.get()
        try:
            if mode == "Denoise Signal":
                clean = [math.sin(2 * math.pi * 2 * i / n) + 0.6 * math.cos(2 * math.pi * 5 * i / n) for i in range(n)]
                noise = [0.22 * math.sin(2 * math.pi * 17 * i / n) + 0.18 * math.cos(2 * math.pi * 25 * i / n) for i in range(n)]
                raw = [c + w for c, w in zip(clean, noise)]
                out = denoise_signal(raw, _parse_float_or_raw(self._thresh_var.get()))
                self._sig_canvas.set_signals(raw, out, "Noisy Input Signal (f=2,5 + high freq noise)", "Denoised Output via FFT Threshold")
                self._aud_info.set("Weak high freqency noise bins below threshold are zeroed out before IFFT.")
            else:
                voice_a = [1.2 * math.sin(2 * math.pi * 2 * i / n) for i in range(n)]
                voice_b = [0.9 * math.cos(2 * math.pi * 9 * i / n) for i in range(n)]
                mixed = [a + b for a, b in zip(voice_a, voice_b)]
                lo = _parse_int_or_raw(self._low_var.get())
                hi = _parse_int_or_raw(self._high_var.get())
                out = separate_band(mixed, lo, hi)
                self._sig_canvas.set_signals(mixed, out, "Mixed Cocktail Party Signal (Voice A bin 2 + Voice B bin 9)", f"Isolated Band [{lo}, {hi}]")
                self._aud_info.set(f"Kept only FFT frequency bins in [{lo}, {hi}] to isolate one source.")
        except SignalValidationError as exc:
            messagebox.showwarning("Invalid Parameter", str(exc))

    # tab 3: 2d image fft compression and convolution
    def _build_image_tab(self, parent: ttk.Frame) -> None:
        ctrl = ttk.Frame(parent, width=250)
        ctrl.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        ctrl.pack_propagate(False)

        ttk.Label(ctrl, text="2D Image Pattern:", font=("Helvetica", 11, "bold")).pack(anchor="w")
        self._pat_var = tk.StringVar(value="Smiley Face")
        cb1 = ttk.Combobox(
            ctrl, textvariable=self._pat_var, state="readonly",
            values=("Smiley Face", "Circle & Cross", "Checkerboard", "Letter F"),
        )
        cb1.pack(fill=tk.X, pady=(2, 10))
        cb1.bind("<<ComboboxSelected>>", lambda _e: self._run_image())

        ttk.Label(ctrl, text="2D FFT Operation:", font=("Helvetica", 11, "bold")).pack(anchor="w")
        self._img_op = tk.StringVar(value="Compress (FFT)")
        cb2 = ttk.Combobox(
            ctrl, textvariable=self._img_op, state="readonly",
            values=("Compress (FFT)", "2D Conv: Box Blur", "2D Conv: Sharpen", "2D Conv: Edge Detect"),
        )
        cb2.pack(fill=tk.X, pady=(2, 10))
        cb2.bind("<<ComboboxSelected>>", lambda _e: self._run_image())

        ttk.Label(ctrl, text="Keep Ratio (0 < r <= 1):").pack(anchor="w")
        self._ratio_var = tk.StringVar(value="0.15")
        ttk.Entry(ctrl, textvariable=self._ratio_var).pack(fill=tk.X, pady=(2, 10))

        ttk.Button(ctrl, text="Apply / Validate", command=self._run_image).pack(fill=tk.X)

        self._img_info = tk.StringVar(value="")
        ttk.Label(ctrl, textvariable=self._img_info, wraplength=230, justify=tk.LEFT).pack(anchor="w", pady=(14, 0))

        self._img_canvas = ImageCanvas(parent)
        self._img_canvas.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    def _run_image(self) -> None:
        mat = _make_pattern(self._pat_var.get())
        op = self._img_op.get()
        try:
            if op == "Compress (FFT)":
                ratio = _parse_float_or_raw(self._ratio_var.get())
                rec, kept, total = compress_image(mat, ratio)
                self._img_canvas.set_images(mat, rec, f"Compressed ({kept}/{total} bins kept)")
                self._img_info.set(f"Kept top {kept} of {total} 2D FFT coefficients ({100.0 * kept / total:.1f}%).")
            else:
                if op == "2D Conv: Box Blur":
                    ker = [[1.0 / 9.0] * 3 for _ in range(3)]
                elif op == "2D Conv: Sharpen":
                    ker = [[0.0, -1.0, 0.0], [-1.0, 5.0, -1.0], [0.0, -1.0, 0.0]]
                else:
                    ker = [[-1.0, -1.0, -1.0], [-1.0, 8.0, -1.0], [-1.0, -1.0, -1.0]]
                conv = convolve_2d(mat, ker)
                self._img_canvas.set_images(mat, conv, f"{op} ({len(conv)}x{len(conv[0])})")
                self._img_info.set("Computed linear 2D convolution via pointwise multiplication in 2D FFT domain.")
        except SignalValidationError as exc:
            messagebox.showwarning("Invalid Parameter", str(exc))

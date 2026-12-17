# custom tkinter canvases for epicycles, 1d signals and 2d grayscale images

import tkinter as tk
from typing import List, Optional, Sequence, Tuple

from src.services.fourier_services import Epicycle, evaluate_epicycles


class EpicycleCanvas(tk.Canvas):
    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master, bg="#111622", highlightthickness=0, width=820, height=520)
        self._epicycles: List[Epicycle] = []
        self._orig: List[Tuple[float, float]] = []
        self._max_terms: int = 16
        self._t: float = 0.0
        self._trail: List[Tuple[float, float]] = []
        self._bounds: Tuple[float, float, float, float] = (-2.0, 2.0, -2.0, 2.0)
        self.bind("<Configure>", lambda _e: self.redraw())

    # load a new shape and its computed epicycles
    def set_data(
        self,
        orig_points: Sequence[Tuple[float, float]],
        epicycles: Sequence[Epicycle],
        max_terms: int,
    ) -> None:
        self._orig = list(orig_points)
        self._epicycles = list(epicycles)
        self._max_terms = max_terms
        self._t = 0.0
        self._trail = []

        xs = [p[0] for p in self._orig] or [-1.0, 1.0]
        ys = [p[1] for p in self._orig] or [-1.0, 1.0]
        pad = max(max(xs) - min(xs), max(ys) - min(ys), 1.0) * 0.35
        self._bounds = (min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad)
        self.redraw()

    def set_time(self, t: float, reset_trail: bool = False) -> None:
        if reset_trail:
            self._trail = []
        self._t = t
        if self._epicycles:
            chain = evaluate_epicycles(self._epicycles, self._t, max_terms=self._max_terms)
            self._trail.append(chain[-1])
            if len(self._trail) > 300:
                self._trail = self._trail[-300:]
        self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        if not self._epicycles:
            return

        w = max(self.winfo_width(), 700)
        h = max(self.winfo_height(), 460)
        min_x, max_x, min_y, max_y = self._bounds
        span_x = max(max_x - min_x, 1e-6)
        span_y = max(max_y - min_y, 1e-6)
        scale = min((w - 60) / span_x, (h - 60) / span_y)
        mid_wx, mid_wy = (min_x + max_x) / 2.0, (min_y + max_y) / 2.0
        mid_px, mid_py = w / 2.0, h / 2.0

        def to_px(wx: float, wy: float) -> Tuple[float, float]:
            return (mid_px + (wx - mid_wx) * scale, mid_py - (wy - mid_wy) * scale)

        # faint target contour in the background so you can compare accuracy
        if len(self._orig) >= 2:
            flat: List[float] = []
            for px, py in self._orig:
                sx, sy = to_px(px, py)
                flat.extend([sx, sy])
            sx0, sy0 = to_px(self._orig[0][0], self._orig[0][1])
            flat.extend([sx0, sy0])
            self.create_line(*flat, fill="#243047", width=1.4, dash=(4, 4))

        # compute rotating chain joints
        used = self._epicycles[: self._max_terms]
        chain = evaluate_epicycles(self._epicycles, self._t, max_terms=self._max_terms)

        for idx, ep in enumerate(used):
            x0, y0 = to_px(chain[idx][0], chain[idx][1])
            x1, y1 = to_px(chain[idx + 1][0], chain[idx + 1][1])
            r_px = ep.amp * scale
            # skip drawing circle outline for the static center offset
            if ep.freq != 0 and r_px >= 1.5:
                self.create_oval(
                    x0 - r_px, y0 - r_px, x0 + r_px, y0 + r_px,
                    outline="#335c81", width=1.1,
                )
            self.create_line(x0, y0, x1, y1, fill="#90e0ef", width=1.4)

        # draw traced path from the pen tip
        if len(self._trail) >= 2:
            pts: List[float] = []
            for tx, ty in self._trail:
                sx, sy = to_px(tx, ty)
                pts.extend([sx, sy])
            self.create_line(*pts, fill="#f4d35e", width=2.4)

        tip_x, tip_y = to_px(chain[-1][0], chain[-1][1])
        self.create_oval(tip_x - 4, tip_y - 4, tip_x + 4, tip_y + 4, fill="#ff6b6b", outline="#ffffff")


class SignalCanvas(tk.Canvas):
    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master, bg="#111622", highlightthickness=0, width=820, height=520)
        self._raw: List[float] = []
        self._out: List[float] = []
        self._top_title: str = "Input Signal"
        self._bot_title: str = "Processed Signal"
        self.bind("<Configure>", lambda _e: self.redraw())

    def set_signals(
        self, raw: Sequence[float], processed: Sequence[float], top_title: str, bot_title: str
    ) -> None:
        self._raw = list(raw)
        self._out = list(processed)
        self._top_title = top_title
        self._bot_title = bot_title
        self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        if not self._raw or not self._out:
            return

        w = max(self.winfo_width(), 700)
        h = max(self.winfo_height(), 460)
        half = h // 2
        amp = max(max(abs(v) for v in self._raw), max(abs(v) for v in self._out), 1e-6) * 1.15

        self._draw_panel(20, 16, w - 20, half - 10, self._raw, amp, self._top_title, "#ff8fa3")
        self._draw_panel(20, half + 10, w - 20, h - 16, self._out, amp, self._bot_title, "#72efdd")

    # helper to draw one waveform box with zero line
    def _draw_panel(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        data: List[float],
        amp: float,
        title: str,
        color: str,
    ) -> None:
        self.create_rectangle(x0, y0, x1, y1, fill="#171e2e", outline="#2d3a54", width=1.4)
        self.create_text(x0 + 12, y0 + 16, anchor="w", fill="#dce6f5", font=("Helvetica", 11, "bold"), text=title)

        mid_y = (y0 + y1 + 18) / 2.0
        usable_h = max((y1 - y0 - 44) / 2.0, 10.0)
        self.create_line(x0 + 10, mid_y, x1 - 10, mid_y, fill="#2e3b54", dash=(4, 4))

        n = len(data)
        dx = (x1 - x0 - 24) / max(n - 1, 1)
        coords: List[float] = []
        for idx, val in enumerate(data):
            px = x0 + 12 + idx * dx
            py = mid_y - (val / amp) * usable_h
            coords.extend([px, py])
        if len(coords) >= 4:
            self.create_line(*coords, fill=color, width=2.2)


class ImageCanvas(tk.Canvas):
    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master, bg="#111622", highlightthickness=0, width=820, height=520)
        self._orig: List[List[float]] = []
        self._out: List[List[float]] = []
        self._right_title: str = "Output"
        self.bind("<Configure>", lambda _e: self.redraw())

    def set_images(
        self, orig: Sequence[Sequence[float]], out: Sequence[Sequence[float]], right_title: str
    ) -> None:
        self._orig = [list(r) for r in orig]
        self._out = [list(r) for r in out]
        self._right_title = right_title
        self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        if not self._orig or not self._out:
            return

        w = max(self.winfo_width(), 700)
        h = max(self.winfo_height(), 460)
        mid = w // 2
        self._draw_matrix(20, 20, mid - 12, h - 20, self._orig, "Original 2D Image")
        self._draw_matrix(mid + 12, 20, w - 20, h - 20, self._out, self._right_title)

    # draw a 2d float matrix as crisp grayscale tiles
    def _draw_matrix(
        self, x0: int, y0: int, x1: int, y1: int, mat: List[List[float]], title: str
    ) -> None:
        self.create_rectangle(x0, y0, x1, y1, fill="#171e2e", outline="#2d3a54", width=1.4)
        self.create_text(x0 + 12, y0 + 18, anchor="w", fill="#dce6f5", font=("Helvetica", 11, "bold"), text=title)

        rows, cols = len(mat), len(mat[0])
        box_w = max(x1 - x0 - 30, 40)
        box_h = max(y1 - y0 - 54, 40)
        cell = min(box_w / cols, box_h / rows)
        start_x = x0 + (x1 - x0 - cell * cols) / 2.0
        start_y = y0 + 36 + (y1 - y0 - 44 - cell * rows) / 2.0

        for r in range(rows):
            for c in range(cols):
                val = max(0, min(255, int(round(mat[r][c]))))
                hex_col = f"#{val:02x}{val:02x}{val:02x}"
                px0 = start_x + c * cell
                py0 = start_y + r * cell
                self.create_rectangle(px0, py0, px0 + cell, py0 + cell, fill=hex_col, outline="")

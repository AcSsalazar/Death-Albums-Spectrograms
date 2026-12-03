"""Turning an album timeline into images.

- poster():    the spectrogram alone, edge to edge, no axes or text.
- annotated(): the same picture with time, frequency, song boundaries,
               song titles and a dB colour bar.

Only the display changes here: the values come untouched from the timeline.
For STFT timelines the frequency axis is shown on a log scale (as in the
original notebook), because on a linear axis everything below ~2 kHz, where
most of the music lives, would be squeezed into the bottom few rows.
"""

from __future__ import annotations

from pathlib import Path

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from PIL import Image  # noqa: E402

from spectrogramator.timeline import AlbumTimeline  # noqa: E402

DEFAULT_CMAP = "twilight"
LOG_FMIN = 30.0          # Hz, bottom of the log-frequency display for STFT


# ─── Frequency axis ──────────────────────────────────────────────────────────

def bin_frequencies(tl: AlbumTimeline) -> np.ndarray:
    """Centre frequency (Hz) of each row of the timeline."""
    if tl.kind == "mel":
        # Centres of the Mel filters: librosa spaces n_mels + 2 edges and drops the outer two
        return librosa.mel_frequencies(n_mels=tl.n_mels + 2, fmin=0.0, fmax=tl.sample_rate / 2)[1:-1]
    return librosa.fft_frequencies(sr=tl.sample_rate, n_fft=tl.n_fft)


def display_rows(tl: AlbumTimeline, n_rows: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Rows to draw (low frequencies first) and the frequency of each row.

    Mel rows are drawn as they are. STFT rows are re-sampled onto a log
    frequency grid for display.
    """
    freqs = bin_frequencies(tl)
    if tl.kind == "mel":
        return tl.db, freqs
    grid = np.geomspace(LOG_FMIN, tl.sample_rate / 2, n_rows)
    idx = np.interp(grid, freqs, np.arange(len(freqs)))
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, len(freqs) - 1)
    w = (idx - lo)[:, None]
    return ((1 - w) * tl.db[lo] + w * tl.db[hi]).astype(np.float32), grid


def column_seconds(tl: AlbumTimeline, cols: np.ndarray) -> np.ndarray:
    """Album time (s) at the start of each column."""
    out = np.zeros(len(cols), dtype=float)
    for s in tl.spans:
        mask = (cols >= s.start_col) & (cols < s.end_col)
        out[mask] = s.start_s + (cols[mask] - s.start_col) * tl.seconds_per_column
    out[cols >= tl.spans[-1].end_col] = tl.duration_s
    return out


def _mmss(seconds: float, _pos=None) -> str:
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}:{s:02d}"


# ─── Poster ──────────────────────────────────────────────────────────────────

def poster(tl: AlbumTimeline, path: str | Path, cmap: str = DEFAULT_CMAP, height: int = 1200) -> Path:
    """The spectrogram alone: one column per timeline column, `height` pixels tall."""
    rows, _ = display_rows(tl)
    norm = (rows + tl.top_db) / tl.top_db                     # -top_db..0 dB -> 0..1
    rgb = (plt.get_cmap(cmap)(norm)[..., :3] * 255).astype(np.uint8)
    img = Image.fromarray(np.flipud(rgb))                     # low frequencies at the bottom
    img = img.resize((img.width, height), Image.Resampling.BILINEAR)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    return path


# ─── Annotated ───────────────────────────────────────────────────────────────

def annotated(tl: AlbumTimeline, path: str | Path, title: str = "", cmap: str = DEFAULT_CMAP,
              width_in: float = 24.0, height_in: float = 8.0, dpi: int = 150) -> Path:
    """Spectrogram with time axis, frequency axis, song boundaries and titles."""
    rows, freqs = display_rows(tl)
    n_cols = tl.db.shape[1]

    fg, bg = "#e8e8e8", "#0c0c0e"
    fig, ax = plt.subplots(figsize=(width_in, height_in), dpi=dpi, facecolor=bg)
    ax.set_facecolor(bg)
    im = ax.imshow(rows, origin="lower", aspect="auto", cmap=cmap, vmin=-tl.top_db, vmax=0,
                   extent=(0, n_cols, 0, rows.shape[0]), interpolation="nearest")

    # Song boundaries and titles
    for i, s in enumerate(tl.spans):
        if i:
            ax.axvline(s.start_col, color=fg, lw=0.8, alpha=0.55)
        ax.text((s.start_col + s.end_col) / 2, rows.shape[0] * 1.01, f"{s.number}. {s.title}",
                color=fg, ha="center", va="bottom", fontsize=8.5,
                rotation=0 if (s.end_col - s.start_col) > n_cols / 14 else 35)

    # Time axis (mm:ss), one tick per minute or every few minutes
    step_min = max(1, round(tl.duration_s / 60 / 12))
    tick_s = np.arange(0, tl.duration_s, 60 * step_min)
    cols = np.arange(n_cols + 1)
    secs = column_seconds(tl, cols)
    ax.set_xticks(np.interp(tick_s, secs, cols))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda c, _p: _mmss(np.interp(c, cols, secs))))

    # Frequency axis
    hz_ticks, positions = [], []
    for f in (50, 100, 250, 500, 1000, 2000, 4000, 8000, 16000):
        if not freqs[0] <= f <= freqs[-1]:
            continue
        pos = float(np.interp(f, freqs, np.arange(len(freqs))))
        if positions and pos - positions[-1] < 0.04 * len(freqs):    # too close: labels would overlap
            continue
        hz_ticks.append(f)
        positions.append(pos)
    ax.set_yticks(positions)
    ax.set_yticklabels([f"{f // 1000} kHz" if f >= 1000 else f"{f} Hz" for f in hz_ticks])

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=fg, labelsize=9)
    ax.set_xlabel("Time", color=fg)
    ax.set_ylabel("Frequency (Mel)" if tl.kind == "mel" else "Frequency (log)", color=fg)
    if title:
        fig.suptitle(title, color=fg, fontsize=18, x=0.01, ha="left", y=0.98)

    cbar = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.025)
    cbar.set_label("dB (0 = full-scale sine)", color=fg)
    cbar.ax.tick_params(colors=fg, labelsize=8)
    cbar.outline.set_visible(False)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=bg)
    plt.close(fig)
    return path

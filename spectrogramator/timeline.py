"""The album timeline: every song's spectrogram, side by side, in tracklist order.

What happens to the audio, and nothing else:

1. Each track is loaded at its own sample rate (44.1 kHz for a CD) and mixed
   down to mono.
2. Its spectrogram is computed (Mel or linear STFT) as power.
3. A 45-minute album is ~230,000 STFT frames wide, far more than any image.
   To fit a target width, neighbouring frames are averaged in groups of
   `frames_per_column` (in power, before converting to dB). Every group sits
   inside a single song: columns never mix two tracks, and each song keeps
   its true share of the width.
4. Power is converted to decibels against one fixed reference, so all
   albums share the same colour scale and can be compared side by side.

No song is stretched, padded or averaged with another.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal, Sequence

import librosa
import numpy as np

from spectrogramator.tracks import Track

Kind = Literal["mel", "stft"]


@dataclass
class TrackSpan:
    """Where a track sits in the timeline, in columns and in seconds."""
    number: int
    title: str
    start_col: int
    end_col: int          # exclusive
    start_s: float
    duration_s: float


@dataclass
class AlbumTimeline:
    db: np.ndarray                     # [frequency bins, columns], float32, low frequencies first
    kind: Kind
    sample_rate: int
    n_fft: int
    hop_length: int
    n_mels: int
    frames_per_column: int
    top_db: float
    spans: list[TrackSpan] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return sum(s.duration_s for s in self.spans)

    @property
    def seconds_per_column(self) -> float:
        return self.frames_per_column * self.hop_length / self.sample_rate

    @property
    def shape(self) -> tuple[int, int]:
        return self.db.shape


# ─── Spectrograms ────────────────────────────────────────────────────────────

def _power_spectrogram(y: np.ndarray, sr: int, kind: Kind, n_fft: int, hop_length: int,
                       n_mels: int) -> np.ndarray:
    if kind == "mel":
        return librosa.feature.melspectrogram(
            y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, power=2.0
        ).astype(np.float32)
    if kind == "stft":
        return (np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length)) ** 2).astype(np.float32)
    raise ValueError(f"kind must be 'mel' or 'stft', not {kind!r}")


@lru_cache(maxsize=16)
def reference_power(sr: int, kind: Kind, n_fft: int, hop_length: int, n_mels: int) -> float:
    """Power of a full-scale 1 kHz sine with these settings: that level is 0 dB.

    A fixed reference (instead of each album's own maximum) keeps the colour
    scale identical across albums, so a louder master really looks louder.
    """
    t = np.arange(sr) / sr
    sine = np.sin(2 * np.pi * 1000.0 * t).astype(np.float32)
    return float(_power_spectrogram(sine, sr, kind, n_fft, hop_length, n_mels).max())


def average_columns(power: np.ndarray, frames_per_column: int) -> np.ndarray:
    """Average neighbouring frames in groups; the last group may be shorter."""
    if frames_per_column <= 1:
        return power
    n_bins, n_frames = power.shape
    n_cols = math.ceil(n_frames / frames_per_column)
    pad = n_cols * frames_per_column - n_frames
    if pad:
        # Pad with NaN so the last, shorter group averages only real frames.
        power = np.concatenate([power, np.full((n_bins, pad), np.nan, dtype=power.dtype)], axis=1)
    return np.nanmean(power.reshape(n_bins, n_cols, frames_per_column), axis=2)


def _frames(n_samples: int, hop_length: int) -> int:
    return 1 + n_samples // hop_length          # librosa, center=True


# ─── Timeline ────────────────────────────────────────────────────────────────

def build_timeline(tracks: Sequence[Track], kind: Kind = "mel", width: int | None = 6000,
                   n_fft: int = 2048, hop_length: int = 512, n_mels: int = 128,
                   top_db: float = 80.0, verbose: bool = True) -> AlbumTimeline:
    """Builds the album timeline.

    width: target number of columns. Neighbouring frames are averaged so the
        whole album fits in about that many columns. `None` keeps every frame
        (one column per hop, ~86 per second at 44.1 kHz).
    top_db: values are clipped to [-top_db, 0] dB.
    """
    if not tracks:
        raise ValueError("No tracks")
    sr = tracks[0].sample_rate            # every track is loaded at this rate

    total_frames = sum(_frames(round(t.duration_s * sr), hop_length) for t in tracks)
    frames_per_column = 1 if width is None else max(1, math.ceil(total_frames / width))
    ref = reference_power(sr, kind, n_fft, hop_length, n_mels)

    columns, spans, col, start_s = [], [], 0, 0.0
    for i, t in enumerate(tracks, 1):
        if verbose:
            print(f"  computing {i}/{len(tracks)}: {t.title}", flush=True)
        y, _ = librosa.load(str(t.path), sr=sr, mono=True, dtype=np.float32)
        power = average_columns(_power_spectrogram(y, sr, kind, n_fft, hop_length, n_mels),
                                frames_per_column)
        columns.append(power)
        duration = len(y) / sr
        spans.append(TrackSpan(t.number, t.title, col, col + power.shape[1], start_s, duration))
        col += power.shape[1]
        start_s += duration
        del y

    power = np.concatenate(columns, axis=1)
    db = 10.0 * np.log10(np.maximum(power, 1e-20) / ref)
    db = np.clip(db, -top_db, 0.0).astype(np.float32)

    timeline = AlbumTimeline(db, kind, sr, n_fft, hop_length, n_mels, frames_per_column, top_db, spans)
    if verbose:
        print(f"Timeline: {db.shape[1]} columns × {db.shape[0]} bins, "
              f"{timeline.seconds_per_column * 1000:.0f} ms per column")
    return timeline

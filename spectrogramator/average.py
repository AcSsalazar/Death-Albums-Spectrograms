"""The average song of an album: every track's spectrogram averaged into one.

This is the original idea of the notebook. Songs have different lengths, and
there are two honest ways to line them up before averaging:

- align="stretch" (option A): every song is resampled to the same number of
  columns, so column j is "j % of the way through the song" for all of them.
  The x axis is relative position (0–100 %), not time. Each song weighs the
  same in every column.

- align="start" (option B): the songs start together and keep their real
  timing. Each column averages only the songs still playing at that moment:
  no silence is added and nothing is stretched. Towards the end fewer songs
  take part; `songs_per_column` records how many.

In both, averaging happens in power (not dB), and dB use the same fixed
reference as the timeline, so averages and timelines share one colour scale.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import librosa
import numpy as np

from spectrogramator.timeline import Kind, _power_spectrogram, reference_power
from spectrogramator.tracks import Track

Align = Literal["stretch", "start"]


@dataclass
class AlbumAverage:
    db: np.ndarray                    # [frequency bins, columns], low frequencies first
    kind: Kind
    align: Align
    sample_rate: int
    n_fft: int
    hop_length: int
    n_mels: int
    top_db: float
    n_songs: int
    songs_per_column: np.ndarray      # how many songs each column averages
    seconds_per_column: float | None  # "start": real time per column; "stretch": None
    titles: list[str]

    @property
    def shape(self) -> tuple[int, int]:
        return self.db.shape


def resample_columns(power: np.ndarray, n_cols: int) -> np.ndarray:
    """Average the frames that fall into each of `n_cols` equal slices of the song.

    Every frame lands in exactly one slice, so the whole song is used once.
    If the song has fewer frames than `n_cols`, frames are repeated instead.
    """
    n_frames = power.shape[1]
    if n_frames >= n_cols:
        edges = np.linspace(0, n_frames, n_cols + 1).round().astype(int)
        sums = np.add.reduceat(power, edges[:-1], axis=1)
        return sums / np.diff(edges)[None, :]
    idx = np.minimum((np.arange(n_cols) * n_frames / n_cols).astype(int), n_frames - 1)
    return power[:, idx]


def bin_time(power: np.ndarray, frames_per_column: int) -> np.ndarray:
    """Average neighbouring frames in groups (the last group may be shorter)."""
    from spectrogramator.timeline import average_columns
    return average_columns(power, frames_per_column)


def build_average(tracks: Sequence[Track], kind: Kind = "mel", align: Align = "stretch",
                  width: int = 2000, n_fft: int = 2048, hop_length: int = 512, n_mels: int = 128,
                  top_db: float = 80.0, verbose: bool = True) -> AlbumAverage:
    """Builds the average song of the album.

    width: columns of the result. With align="start" it spans the longest song,
        so every column covers the same real duration.
    """
    if not tracks:
        raise ValueError("No tracks")
    if align not in ("stretch", "start"):
        raise ValueError(f"align must be 'stretch' or 'start', not {align!r}")
    sr = tracks[0].sample_rate
    ref = reference_power(sr, kind, n_fft, hop_length, n_mels)

    if align == "start":
        longest_frames = max(1 + round(t.duration_s * sr) // hop_length for t in tracks)
        frames_per_column = max(1, longest_frames // width)

    total = None
    count = None
    for i, t in enumerate(tracks, 1):
        if verbose:
            print(f"  computing {i}/{len(tracks)}: {t.title}", flush=True)
        y, _ = librosa.load(str(t.path), sr=sr, mono=True, dtype=np.float32)
        power = _power_spectrogram(y, sr, kind, n_fft, hop_length, n_mels).astype(np.float64)
        del y
        if align == "stretch":
            cols = resample_columns(power, width)
            total = cols if total is None else total + cols
            count = np.full(width, i)
        else:
            cols = bin_time(power, frames_per_column)
            if total is None:
                n = 1 + (longest_frames - 1) // frames_per_column
                total = np.zeros((power.shape[0], n))
                count = np.zeros(n, dtype=int)
            m = min(cols.shape[1], total.shape[1])
            total[:, :m] += cols[:, :m]
            count[:m] += 1

    keep = count > 0
    mean = total[:, keep] / count[keep][None, :]
    db = np.clip(10.0 * np.log10(np.maximum(mean, 1e-20) / ref), -top_db, 0.0).astype(np.float32)

    result = AlbumAverage(
        db=db, kind=kind, align=align, sample_rate=sr, n_fft=n_fft, hop_length=hop_length,
        n_mels=n_mels, top_db=top_db, n_songs=len(tracks), songs_per_column=count[keep],
        seconds_per_column=None if align == "stretch" else frames_per_column * hop_length / sr,
        titles=[t.title for t in tracks],
    )
    if verbose:
        print(f"Average of {len(tracks)} songs ({align}): {db.shape[1]} columns × {db.shape[0]} bins")
    return result

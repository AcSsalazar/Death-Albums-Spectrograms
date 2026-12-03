"""Finding an album's tracks and putting them in tracklist order.

Files are expected to start with their track number, as ripped from the CD:
"01-Symbolic.wav", "05-1,000 Eyes.wav", "08-Killing Spree.flac".
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

AUDIO_EXTENSIONS = (".wav", ".flac")
_NUMBER = re.compile(r"^\s*(\d+)\s*[-_. ]\s*(.*)$")


@dataclass(frozen=True)
class Track:
    number: int
    title: str
    path: Path
    duration_s: float
    sample_rate: int


def parse_filename(name: str) -> tuple[int | None, str]:
    """'05-1,000 Eyes.wav' -> (5, '1,000 Eyes'). Files without a number -> (None, stem)."""
    stem = Path(name).stem
    match = _NUMBER.match(stem)
    if not match:
        return None, stem.strip()
    return int(match.group(1)), match.group(2).strip() or stem


def list_tracks(folder: str | Path, verbose: bool = True) -> list[Track]:
    """All WAV/FLAC files in `folder` (and its subfolders), in tracklist order."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Album folder not found: {folder}")

    numbered, unnumbered = [], []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in AUDIO_EXTENSIONS or not path.is_file():
            continue
        number, title = parse_filename(path.name)
        info = sf.info(str(path))
        track = Track(number or 0, title, path, info.frames / info.samplerate, info.samplerate)
        (numbered if number is not None else unnumbered).append(track)

    if unnumbered:
        warnings.warn(
            "These files don't start with a track number and were placed at the end: "
            + ", ".join(t.path.name for t in unnumbered),
            stacklevel=2,
        )
    tracks = sorted(numbered, key=lambda t: t.number) + unnumbered
    if not tracks:
        raise FileNotFoundError(f"No {'/'.join(AUDIO_EXTENSIONS)} files in {folder}")

    if verbose:
        total = sum(t.duration_s for t in tracks)
        print(f"{len(tracks)} tracks in {folder.name} ({_mmss(total)}):")
        for t in tracks:
            print(f"  {t.number:>2}. {t.title:<40} {_mmss(t.duration_s)}")
    return tracks


def _mmss(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}:{s:02d}"

"""A tiny synthetic "album": a few short tones written as WAV and FLAC.

No real music is needed (or allowed) in the repository; pure tones make the
expected results easy to check: each song's energy sits at a known pitch.
"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

SR = 44100
# (filename, seconds, frequency in Hz, amplitude)
SONGS = [
    ("01-Low Song.wav", 2.0, 220.0, 0.5),
    ("02-Middle Song.flac", 3.5, 880.0, 0.5),
    ("03-1,000 Eyes.wav", 1.5, 3520.0, 0.5),
]


def tone(seconds: float, freq: float, amp: float) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


@pytest.fixture
def album(tmp_path):
    folder = tmp_path / "audio" / "6-synthetic"
    folder.mkdir(parents=True)
    for name, seconds, freq, amp in SONGS:
        sf.write(folder / name, tone(seconds, freq, amp), SR)
    (folder / "cover.jpg").write_bytes(b"not audio")
    (folder / "rip.log").write_text("not audio")
    return folder

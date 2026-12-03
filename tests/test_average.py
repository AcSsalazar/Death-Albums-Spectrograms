import numpy as np
import pytest

from spectrogramator.average import build_average, resample_columns
from spectrogramator.render import bin_frequencies
from spectrogramator.tracks import list_tracks

from .conftest import SONGS


@pytest.fixture
def tracks(album):
    return list_tracks(album, verbose=False)


def test_resample_columns_uses_every_frame_once():
    power = np.arange(12, dtype=float).reshape(1, 12)
    out = resample_columns(power, 4)                   # slices of 3 frames
    assert out.tolist() == [[1.0, 4.0, 7.0, 10.0]]
    assert resample_columns(np.ones((2, 3)), 6).shape == (2, 6)   # fewer frames than columns


def test_stretch_every_song_weighs_the_same(tracks):
    # STFT: a sine's peak level doesn't depend on its pitch (Mel filters widen with
    # frequency, so there a high sine reads lower even before any averaging).
    avg = build_average(tracks, kind="stft", align="stretch", width=200, verbose=False)
    assert avg.shape[1] == 200
    assert (avg.songs_per_column == len(SONGS)).all()
    # Each song's pitch is present across the whole width, at about the same level
    freqs = bin_frequencies(avg)
    levels = []
    for _, _, freq, _ in SONGS:
        row = int(np.abs(freqs - freq).argmin())
        levels.append(avg.db[max(row - 1, 0):row + 2].max(axis=0).mean())
    assert max(levels) - min(levels) < 1.5        # dB
    # Average of three songs, each playing a half-scale sine: ~ -6 dB - 10·log10(3)
    assert max(levels) == pytest.approx(-6 - 10 * np.log10(3), abs=2.5)


def test_start_averages_only_the_songs_still_playing(tracks):
    avg = build_average(tracks, align="start", width=300, verbose=False)
    longest = max(s for _, s, _, _ in SONGS)
    assert avg.shape[1] * avg.seconds_per_column == pytest.approx(longest, rel=0.02)
    counts = avg.songs_per_column
    assert counts[0] == len(SONGS) and counts[-1] == 1
    assert (np.diff(counts) <= 0).all()           # songs only drop out, never come back
    # Where only the longest song plays, the picture is that song alone: no silence mixed in
    freqs = bin_frequencies(avg)
    longest_freq = max(SONGS, key=lambda s: s[1])[2]
    tail = avg.db[:, counts == 1].mean(axis=1)
    assert freqs[tail.argmax()] == pytest.approx(longest_freq, rel=0.12)
    assert tail.max() == pytest.approx(-6.0, abs=1.5)


def test_invalid_align(tracks):
    with pytest.raises(ValueError, match="align"):
        build_average(tracks, align="sideways", verbose=False)

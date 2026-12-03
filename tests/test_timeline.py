import numpy as np
import pytest

from spectrogramator.render import bin_frequencies
from spectrogramator.timeline import average_columns, build_timeline
from spectrogramator.tracks import list_tracks

from .conftest import SONGS


@pytest.fixture
def tracks(album):
    return list_tracks(album, verbose=False)


def test_average_columns_keeps_the_last_short_group_honest():
    power = np.arange(10, dtype=np.float32).reshape(1, 10)
    # groups: 0-3, 4-7, 8-9  -> means 1.5, 5.5, 8.5 (the last one is not diluted)
    assert average_columns(power, 4).tolist() == [[1.5, 5.5, 8.5]]
    assert average_columns(power, 1) is power


@pytest.mark.parametrize("kind", ["mel", "stft"])
def test_songs_keep_their_order_and_share_of_the_width(tracks, kind):
    tl = build_timeline(tracks, kind=kind, width=400, verbose=False)
    total = sum(s for _, s, _, _ in SONGS)
    assert [s.number for s in tl.spans] == [1, 2, 3]
    # Contiguous, no gaps, no overlap
    assert tl.spans[0].start_col == 0
    for a, b in zip(tl.spans, tl.spans[1:]):
        assert a.end_col == b.start_col
    assert tl.spans[-1].end_col == tl.db.shape[1]
    # Each song's width matches its share of the running time
    for span, (_, seconds, _, _) in zip(tl.spans, SONGS):
        share = (span.end_col - span.start_col) / tl.db.shape[1]
        assert share == pytest.approx(seconds / total, abs=0.01)
    assert tl.duration_s == pytest.approx(total, abs=0.01)


@pytest.mark.parametrize("kind", ["mel", "stft"])
def test_each_song_is_where_its_pitch_is(tracks, kind):
    tl = build_timeline(tracks, kind=kind, width=400, verbose=False)
    freqs = bin_frequencies(tl)
    for span, (_, _, freq, _) in zip(tl.spans, SONGS):
        loudest_row = tl.db[:, span.start_col:span.end_col].mean(axis=1).argmax()
        assert freqs[loudest_row] == pytest.approx(freq, rel=0.12)


@pytest.mark.parametrize("kind", ["mel", "stft"])
def test_fixed_decibel_scale(tracks, kind):
    """A sine at half of full scale reads about -6 dB, whatever the album."""
    tl = build_timeline(tracks, kind=kind, width=400, verbose=False)
    assert tl.db.min() >= -tl.top_db and tl.db.max() <= 0
    assert tl.db.max() == pytest.approx(-6.0, abs=1.5)


def test_width_none_keeps_every_frame(tracks):
    tl = build_timeline(tracks, width=None, verbose=False)
    assert tl.frames_per_column == 1
    assert tl.seconds_per_column == pytest.approx(512 / 44100)

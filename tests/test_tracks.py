import pytest

from spectrogramator.tracks import list_tracks, parse_filename


@pytest.mark.parametrize("name, expected", [
    ("01-Symbolic.wav", (1, "Symbolic")),
    ("05-1,000 Eyes.wav", (5, "1,000 Eyes")),
    ("08-Killing Spree.flac", (8, "Killing Spree")),
    ("10 - Voice of the Soul.flac", (10, "Voice of the Soul")),
    ("03_Within The Mind.flac", (3, "Within The Mind")),
    ("Bonus Track.wav", (None, "Bonus Track")),
])
def test_parse_filename(name, expected):
    assert parse_filename(name) == expected


def test_tracks_in_tracklist_order(album):
    tracks = list_tracks(album, verbose=False)
    assert [t.number for t in tracks] == [1, 2, 3]
    assert [t.title for t in tracks] == ["Low Song", "Middle Song", "1,000 Eyes"]
    assert [round(t.duration_s, 2) for t in tracks] == [2.0, 3.5, 1.5]


def test_ten_comes_after_nine(album):
    """Numeric order, not alphabetical: '10-' must not land between '1-' and '2-'."""
    import shutil
    src = album / "01-Low Song.wav"
    for n in (9, 10):
        shutil.copy(src, album / f"{n:d}-Track {n}.wav")
    numbers = [t.number for t in list_tracks(album, verbose=False)]
    assert numbers == sorted(numbers)


def test_unnumbered_files_go_last_with_a_warning(album):
    import shutil
    shutil.copy(album / "01-Low Song.wav", album / "Hidden Track.wav")
    with pytest.warns(UserWarning, match="Hidden Track.wav"):
        tracks = list_tracks(album, verbose=False)
    assert tracks[-1].title == "Hidden Track"


def test_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        list_tracks(tmp_path / "nope", verbose=False)


def test_folder_without_audio(tmp_path):
    (tmp_path / "cover.jpg").write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="No"):
        list_tracks(tmp_path, verbose=False)

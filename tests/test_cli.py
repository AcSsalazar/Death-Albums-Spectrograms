from PIL import Image

from spectrogramator.__main__ import main


def run(album, out, *args):
    main(["--root", str(album.parent), "--out", str(out), *args])


def test_tracks_command(album, tmp_path, capsys):
    run(album, tmp_path / "out", "tracks", "6")
    printed = capsys.readouterr().out
    assert "3 tracks" in printed and "1,000 Eyes" in printed


def test_render_writes_poster_annotated_and_cache(album, tmp_path):
    out = tmp_path / "out"
    run(album, out, "render", "6", "--width", "300", "--height", "200")
    folder = out / "6-symbolic"
    poster = folder / "6-symbolic_mel_twilight_poster.png"
    assert poster.exists()
    assert (folder / "6-symbolic_mel_twilight_annotated.png").exists()
    assert (folder / "6-symbolic_mel_w300.npz").exists()
    width, height = Image.open(poster).size
    assert height == 200 and 300 <= width <= 330      # about the requested width, never fewer


def test_recolour_uses_the_cache_without_audio(album, tmp_path, capsys):
    out = tmp_path / "out"
    run(album, out, "render", "6", "--width", "300")
    for f in album.iterdir():                  # the audio is gone…
        f.unlink()
    run(album, out, "render", "6", "--width", "300", "--cmap", "magma")
    assert "Using cached timeline" in capsys.readouterr().out
    assert (out / "6-symbolic" / "6-symbolic_mel_magma_poster.png").exists()


def test_render_a_folder_path(album, tmp_path):
    out = tmp_path / "out"
    run(album, out, "render", str(album), "--width", "200", "--kind", "stft")
    assert (out / "6-synthetic" / "6-synthetic_stft_twilight_poster.png").exists()


def test_render_average_both_alignments(album, tmp_path):
    out = tmp_path / "out"
    for align in ("stretch", "start"):
        run(album, out, "render", "6", "--mode", "average", "--align", align, "--width", "150")
        folder = out / "6-symbolic"
        assert (folder / f"6-symbolic_average-{align}_mel_twilight_poster.png").exists()
        assert (folder / f"6-symbolic_average-{align}_mel_twilight_annotated.png").exists()
        assert (folder / f"6-symbolic_average-{align}_mel_w150.npz").exists()

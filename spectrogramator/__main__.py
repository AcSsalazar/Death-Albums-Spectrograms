"""Command line.

    python -m spectrogramator tracks 6                 # list Symbolic's tracks
    python -m spectrogramator render 6                 # poster + annotated image for Symbolic
    python -m spectrogramator render 3 6 --kind stft   # several albums, linear STFT
    python -m spectrogramator render --all             # the whole discography
    python -m spectrogramator render 6 --cmap magma    # re-colour from the cache (no audio needed)
    python -m spectrogramator render 6 --mode average                 # the average song, stretched (A)
    python -m spectrogramator render 6 --mode average --align start   # averaged while they play (B)

An album can be given by its number in albums.yaml or as a folder path.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from spectrogramator.average import AlbumAverage, build_average
from spectrogramator.render import annotated, annotated_average, poster
from spectrogramator.timeline import AlbumTimeline, TrackSpan, build_timeline
from spectrogramator.tracks import list_tracks

REPO = Path(__file__).resolve().parents[1]


# ─── Config ──────────────────────────────────────────────────────────────────

def load_config(path: Path, root: str | None, out: str | None) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {"albums": []}
    cfg["root"] = Path(root or os.environ.get("DEATH_AUDIO_ROOT") or cfg.get("root", "."))
    cfg["output"] = Path(out or os.environ.get("DEATH_OUTPUT") or cfg.get("output", "output"))
    cfg.setdefault("cmap", "twilight")
    return cfg


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def resolve_album(arg: str, cfg: dict) -> dict:
    """'6' -> the album numbered 6 in the config; anything else -> a folder path."""
    if arg.isdigit():
        number = int(arg)
        album = next((a for a in cfg["albums"] if a["number"] == number), None)
        if album is None:
            raise SystemExit(f"Album {number} is not in the config.")
        if album.get("folder"):
            folder = cfg["root"] / album["folder"]
        else:
            matches = sorted(cfg["root"].glob(f"{number}-*")) if cfg["root"].is_dir() else []
            if not matches:
                raise SystemExit(f"No folder starting with '{number}-' in {cfg['root']}. "
                                 "Check `root` in albums.yaml or pass --root.")
            folder = matches[0]
        return {**album, "path": folder}
    folder = Path(arg)
    return {"number": 0, "title": folder.name, "year": None, "path": folder}


def album_name(album: dict) -> str:
    return f"{album['number']}-{slugify(album['title'])}" if album["number"] else slugify(album["title"])


def album_label(album: dict) -> str:
    return f"{album['title']} ({album['year']})" if album.get("year") else album["title"]


# ─── Cache: the timeline as .npz, so re-colouring needs no audio ─────────────

def save_cache(tl: AlbumTimeline, path: Path) -> None:
    meta = {k: v for k, v in asdict(tl).items() if k not in ("db", "spans")}
    np.savez_compressed(path, db=tl.db, meta=json.dumps(meta),
                        spans=json.dumps([asdict(s) for s in tl.spans]))


def save_average_cache(avg: AlbumAverage, path: Path) -> None:
    meta = {k: v for k, v in asdict(avg).items() if k not in ("db", "songs_per_column", "titles")}
    np.savez_compressed(path, db=avg.db, songs_per_column=avg.songs_per_column,
                        meta=json.dumps(meta), titles=json.dumps(avg.titles))


def load_average_cache(path: Path) -> AlbumAverage:
    data = np.load(path)
    return AlbumAverage(db=data["db"], songs_per_column=data["songs_per_column"],
                        titles=json.loads(str(data["titles"])), **json.loads(str(data["meta"])))


def load_cache(path: Path) -> AlbumTimeline:
    data = np.load(path)
    meta = json.loads(str(data["meta"]))
    spans = [TrackSpan(**s) for s in json.loads(str(data["spans"]))]
    return AlbumTimeline(db=data["db"], spans=spans, **meta)


# ─── Commands ────────────────────────────────────────────────────────────────

def cmd_tracks(args, cfg) -> None:
    for arg in args.albums:
        album = resolve_album(arg, cfg)
        list_tracks(album["path"])
        print()


def cmd_render(args, cfg) -> None:
    targets = [str(a["number"]) for a in cfg["albums"]] if args.all else args.albums
    if not targets:
        raise SystemExit("Give one or more albums, or --all.")
    cmap = args.cmap or cfg["cmap"]

    for arg in targets:
        album = resolve_album(arg, cfg)
        name = album_name(album)
        out_dir = cfg["output"] / name
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n== {album_label(album)}")
        if args.mode == "average":
            render_average(args, album, name, out_dir, cmap)
            continue

        cache = out_dir / f"{name}_{args.kind}_w{args.width or 'full'}.npz"
        if cache.exists() and not args.recompute:
            print(f"Using cached timeline {cache.name} (--recompute to rebuild from the audio)")
            tl = load_cache(cache)
        else:
            tl = build_timeline(list_tracks(album["path"]), kind=args.kind, width=args.width)
            save_cache(tl, cache)

        stem = f"{name}_{args.kind}_{cmap}"
        p1 = poster(tl, out_dir / f"{stem}_poster.png", cmap=cmap, height=args.height)
        p2 = annotated(tl, out_dir / f"{stem}_annotated.png", title=album_label(album), cmap=cmap)
        print(f"Saved {p1}\n      {p2}")


def render_average(args, album: dict, name: str, out_dir: Path, cmap: str) -> None:
    width = args.width or 2000
    cache = out_dir / f"{name}_average-{args.align}_{args.kind}_w{width}.npz"
    if cache.exists() and not args.recompute:
        print(f"Using cached average {cache.name} (--recompute to rebuild from the audio)")
        avg = load_average_cache(cache)
    else:
        avg = build_average(list_tracks(album["path"]), kind=args.kind, align=args.align, width=width)
        save_average_cache(avg, cache)
    stem = f"{name}_average-{args.align}_{args.kind}_{cmap}"
    p1 = poster(avg, out_dir / f"{stem}_poster.png", cmap=cmap, height=args.height)
    p2 = annotated_average(avg, out_dir / f"{stem}_annotated.png", title=album_label(album), cmap=cmap)
    print(f"Saved {p1}\n      {p2}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="spectrogramator", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=REPO / "albums.yaml")
    p.add_argument("--root", help="Folder with one subfolder per album")
    p.add_argument("--out", help="Where the images are written")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("tracks", help="List an album's tracks in tracklist order")
    t.add_argument("albums", nargs="+")

    r = sub.add_parser("render", help="Build the timeline and save the images")
    r.add_argument("albums", nargs="*")
    r.add_argument("--all", action="store_true", help="Every album in the config")
    r.add_argument("--mode", choices=("timeline", "average"), default="timeline",
                   help="timeline: the album song by song; average: the album's average song")
    r.add_argument("--align", choices=("stretch", "start"), default="stretch",
                   help="average only: stretch every song to the same length (A) or align them at the "
                        "start and average while they play (B)")
    r.add_argument("--kind", choices=("mel", "stft"), default="mel")
    r.add_argument("--width", type=int, help="Image width in columns (timeline: 6000, 0 = every frame; "
                                              "average: 2000)")
    r.add_argument("--height", type=int, default=1200, help="Poster height in pixels")
    r.add_argument("--cmap", help="Matplotlib colormap (default: the one in albums.yaml)")
    r.add_argument("--recompute", action="store_true", help="Ignore the cached timeline")

    args = p.parse_args(argv)
    if args.command == "render" and args.mode == "timeline":
        args.width = 6000 if args.width is None else (args.width or None)
    cfg = load_config(args.config, args.root, args.out)
    {"tracks": cmd_tracks, "render": cmd_render}[args.command](args, cfg)


if __name__ == "__main__":
    sys.exit(main())

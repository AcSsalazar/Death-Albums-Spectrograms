# Death Discography Spectrograms

A visual portrait of each studio album by **Death**, drawn from its sound.

Every album becomes one long spectrogram: the songs are laid side by side in
their original tracklist order, from the first second of track 1 to the last
second of the closing song. Nothing is stretched, averaged across songs or
padded with silence. What you see is the album as it plays, with time running
left to right, pitch running bottom to top, and loudness as colour.

## The albums

| # | Album | Year |
|:-:|---|:-:|
| 1 | *Scream Bloody Gore* | 1987 |
| 2 | *Leprosy* | 1988 |
| 3 | *Spiritual Healing* | 1990 |
| 4 | *Human* | 1991 |
| 5 | *Individual Thought Patterns* | 1993 |
| 6 | *Symbolic* | 1995 |
| 7 | *The Sound of Perseverance* | 1998 |

## The audio

The tracks were ripped from my own CD collection in lossless formats (FLAC or
WAV), one folder per album, with each file named after its position in the
tracklist:

```
Death Discography/
├── 3-spiritual-healing/
│   ├── 01-Living Monstrosity.flac
│   ├── 02-Altering The Future.flac
│   └── ...
└── 6-symbolic/
    ├── 01-Symbolic.wav
    ├── 02-Zero Tolerance.wav
    └── ...
```

> **The audio is not part of this repository** and never will be: these are
> commercially released recordings. `.gitignore` blocks every common audio
> format so it can't be committed by accident. Only the generated images are
> published here.

## How it works

1. **Tracks in order.** Every WAV/FLAC file in the album folder is read in
   tracklist order, using the number at the start of its name.
2. **One spectrogram per song,** at the CD's own sample rate (44.1 kHz), mixed
   down to mono: Mel (128 bands, closer to how we hear) or linear STFT.
3. **Side by side.** The songs are joined in order. A full album is
   ~230,000 frames wide, so neighbouring frames are averaged to fit the image
   width (6,000 columns by default, about 0.4 s each). Columns never mix two
   songs, and each song keeps its real share of the running time.
4. **One colour scale for all seven albums.** Loudness is measured against
   a fixed reference (a full-scale 1 kHz sine is 0 dB), not each album's own
   peak, so the pictures can be compared side by side.

Each album gives two images:

- **Poster:** the spectrogram alone, edge to edge.
- **Annotated:** the same picture with time, frequency, song boundaries,
  song titles and a dB colour bar.

## The average song

The original idea of the project, now in
[`album_average.ipynb`](album_average.ipynb): average every song of an album
into one picture, the album's *average song*. Two ways to line the songs up,
neither of which adds silence:

- **Stretch (A):** every song is resampled to the same width, so the x axis
  is the position inside the song (0–100 %). Every song weighs the same in
  every column, at the cost of changing each song's timing.
- **Start (B):** the songs start together and keep their real timing; each
  moment averages only the songs still playing. Nothing is stretched, but
  fewer songs take part towards the end (the annotated image shows how many).

```bash
python -m spectrogramator render 6 --mode average                 # A
python -m spectrogramator render 6 --mode average --align start   # B
```

## Usage

```bash
pip install -e .

# Where the audio lives is set in albums.yaml (or --root / DEATH_AUDIO_ROOT)
python -m spectrogramator tracks 6                 # list Symbolic's tracks
python -m spectrogramator render 6                 # poster + annotated image
python -m spectrogramator render 3 6 --kind stft   # several albums, linear STFT
python -m spectrogramator render --all             # the whole discography
python -m spectrogramator render 6 --cmap magma    # try another colour map
```

The computed timeline is cached next to the images (`.npz`), so trying a
different colour map takes seconds and doesn't touch the audio again. Use
`--recompute` to rebuild it.

| Option | Default | |
|---|---|---|
| `--mode` | `timeline` | `timeline` (song after song) or `average` (the average song) |
| `--align` | `stretch` | average only: `stretch` (A) or `start` (B) |
| `--kind` | `mel` | `mel` or `stft` |
| `--width` | `6000` / `2000` | columns (timeline / average); `0` keeps every frame in a timeline |
| `--height` | `1200` | poster height in pixels |
| `--cmap` | `twilight` | any [matplotlib colormap](https://matplotlib.org/stable/gallery/color/colormap_reference.html) |

> `twilight` is a *cyclic* colour map: its two ends are the same colour, so
> silence (−80 dB) and the loudest passages (0 dB) both come out near white.
> For a scale where brighter always means louder, try `magma`, `inferno` or
> `cividis`.

## Status

Work in progress. [`spectrogramator.ipynb`](spectrogramator.ipynb) is the
original exploration; [`album_average.ipynb`](album_average.ipynb) continues
the average-song idea, and the `spectrogramator` package builds both the album
timeline and the average song.

## License

[MIT](LICENSE) for the code. The music belongs to its rights holders.

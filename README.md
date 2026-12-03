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

## Status

Work in progress. [`spectrogramator.ipynb`](spectrogramator.ipynb) is the
original exploration (one averaged spectrogram per album); the album timeline
approach described above is the direction the project is moving in.

## Setup

```bash
pip install -r requirements.txt
```

## License

[MIT](LICENSE) for the code. The music belongs to its rights holders.

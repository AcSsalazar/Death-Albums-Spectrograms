"""Death Discography Spectrograms: one long spectrogram per album.

    from spectrogramator import list_tracks, build_timeline
    timeline = build_timeline(list_tracks("D:/Audio Databases/Death Discography/6-symbolic"))
"""

from spectrogramator.timeline import AlbumTimeline, build_timeline
from spectrogramator.tracks import Track, list_tracks

__all__ = ["AlbumTimeline", "Track", "build_timeline", "list_tracks"]
__version__ = "0.1.0"

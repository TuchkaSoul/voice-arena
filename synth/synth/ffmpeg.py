"""Locate the FFmpeg executable used by audio tools."""

import shutil


class FfmpegMissing(RuntimeError):
    pass


def ffmpeg_path() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise FfmpegMissing(
            "ffmpeg не найден в PATH. Windows: winget install Gyan.FFmpeg, "
            "затем перезапустить терминал."
        )
    return path

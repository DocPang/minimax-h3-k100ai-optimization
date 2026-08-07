"""Minimal torchaudio import stub for the K100AI H3-only DTK runtime.

The tested SourceFind DTK image provides the required Torch/Triton stack but does
not ship torchaudio. Standard MiniMax H3 generation and its native video/audio
VAE decode path do not require torchaudio. Modules that genuinely need
resampling/Mel transforms fail explicitly instead of silently using a different
implementation.
"""

from . import functional, transforms


def __getattr__(name):
    raise RuntimeError(
        f"torchaudio.{name} is unavailable in the K100AI H3-only runtime; "
        "install a torchaudio build compatible with your DTK Torch stack if you "
        "need external audio-resampling/encoder features."
    )

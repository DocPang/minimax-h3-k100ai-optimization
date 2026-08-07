def __getattr__(name):
    def _unsupported(*args, **kwargs):
        raise RuntimeError(
            f"torchaudio.functional.{name} is unavailable in the K100AI H3-only runtime; "
            "use a torchaudio build matched to the DTK Torch stack for this feature."
        )

    return _unsupported

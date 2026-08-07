def __getattr__(name):
    class _Unsupported:
        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                f"torchaudio.transforms.{name} is unavailable in the K100AI H3-only runtime; "
                "use a torchaudio build matched to the DTK Torch stack for this feature."
            )

    return _Unsupported

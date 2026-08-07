#!/usr/bin/env python3
from __future__ import annotations

import json

import torch

try:
    import triton
except Exception:
    triton = None


def main() -> None:
    result: dict[str, object] = {
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "triton": getattr(triton, "__version__", None),
        "cuda_api_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
        "devices": [],
        "peer_access": {},
    }

    for i in range(torch.cuda.device_count()):
        prop = torch.cuda.get_device_properties(i)
        arch = getattr(prop, "gcnArchName", None)
        result["devices"].append(
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "arch": arch,
                "total_memory_gib": round(prop.total_memory / 1024**3, 2),
            }
        )

    for i in range(torch.cuda.device_count()):
        for j in range(torch.cuda.device_count()):
            if i == j:
                continue
            key = f"{i}->{j}"
            try:
                result["peer_access"][key] = bool(torch.cuda.can_device_access_peer(i, j))
            except Exception as exc:
                result["peer_access"][key] = f"error: {type(exc).__name__}: {exc}"

    print(json.dumps(result, indent=2, ensure_ascii=False))

    arches = {d.get("arch") for d in result["devices"] if isinstance(d, dict)}
    if arches and not any(arch and "gfx928" in str(arch) for arch in arches):
        print("WARNING: no gfx928 device was detected; published K100AI tuning may not apply.")


if __name__ == "__main__":
    main()

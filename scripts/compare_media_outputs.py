import argparse
import av
import hashlib
import json
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("optimized", help="Optimized MP4")
parser.add_argument("reference", help="Reference MP4")
args = parser.parse_args()
FILES = {"optimized": args.optimized, "reference": args.reference}


def digest_parts(parts):
    h = hashlib.sha256()
    for part in parts:
        h.update(part)
    return h.hexdigest()


def inspect(path):
    result = {"path": path}
    with av.open(path) as container:
        result["container"] = {
            "format": container.format.name,
            "duration": container.duration,
            "metadata": dict(container.metadata),
        }
        result["streams"] = []
        for stream in container.streams:
            result["streams"].append({
                "index": stream.index,
                "type": stream.type,
                "codec": stream.codec_context.name,
                "time_base": str(stream.time_base),
                "duration": stream.duration,
                "frames": stream.frames,
                "rate": str(getattr(stream, "average_rate", None)),
                "sample_rate": getattr(stream.codec_context, "sample_rate", None),
                "channels": getattr(stream.codec_context, "channels", None),
                "width": getattr(stream.codec_context, "width", None),
                "height": getattr(stream.codec_context, "height", None),
            })

    video_parts = []
    audio_parts = []
    video_frame_hashes = []
    audio_frame_hashes = []
    video_shapes = []
    audio_shapes = []
    with av.open(path) as container:
        for frame in container.decode():
            if isinstance(frame, av.VideoFrame):
                arr = frame.to_ndarray(format="rgb24")
                payload = arr.tobytes(order="C")
                video_parts.append(payload)
                video_frame_hashes.append(hashlib.sha256(payload).hexdigest())
                video_shapes.append(list(arr.shape))
            elif isinstance(frame, av.AudioFrame):
                arr = frame.to_ndarray()
                header = f"{arr.dtype}:{arr.shape}".encode()
                payload = header + arr.tobytes(order="C")
                audio_parts.append(payload)
                audio_frame_hashes.append(hashlib.sha256(payload).hexdigest())
                audio_shapes.append(list(arr.shape))
    result["decoded"] = {
        "video_sha256": digest_parts(video_parts),
        "audio_sha256": digest_parts(audio_parts),
        "video_frames": len(video_parts),
        "audio_frames": len(audio_parts),
        "video_shapes": sorted({tuple(x) for x in video_shapes}),
        "audio_shapes_head": audio_shapes[:10],
        "video_frame_hashes": video_frame_hashes,
        "audio_frame_hashes": audio_frame_hashes,
    }

    packet_hashes = {"video": [], "audio": []}
    with av.open(path) as container:
        for packet in container.demux():
            if packet.size <= 0:
                continue
            packet_hashes[packet.stream.type].append(hashlib.sha256(bytes(packet)).hexdigest())
    result["packets"] = {
        key: {
            "count": len(values),
            "aggregate_sha256": digest_parts([bytes.fromhex(x) for x in values]),
            "hashes": values,
        }
        for key, values in packet_hashes.items()
    }
    return result


out = {name: inspect(path) for name, path in FILES.items()}
a = out["optimized"]
b = out["reference"]
out["comparison"] = {
    "decoded_video_equal": a["decoded"]["video_sha256"] == b["decoded"]["video_sha256"],
    "decoded_audio_equal": a["decoded"]["audio_sha256"] == b["decoded"]["audio_sha256"],
    "video_packets_equal": a["packets"]["video"]["hashes"] == b["packets"]["video"]["hashes"],
    "audio_packets_equal": a["packets"]["audio"]["hashes"] == b["packets"]["audio"]["hashes"],
    "video_frame_mismatch_indices": [
        i for i, (x, y) in enumerate(zip(a["decoded"]["video_frame_hashes"], b["decoded"]["video_frame_hashes"])) if x != y
    ],
    "audio_frame_mismatch_indices": [
        i for i, (x, y) in enumerate(zip(a["decoded"]["audio_frame_hashes"], b["decoded"]["audio_frame_hashes"])) if x != y
    ],
}
# Remove long per-frame/packet lists from printed output after comparison.
for item in out.values():
    if not isinstance(item, dict):
        continue
    if "decoded" in item:
        item["decoded"].pop("video_frame_hashes", None)
        item["decoded"].pop("audio_frame_hashes", None)
    if "packets" in item:
        for packet_info in item["packets"].values():
            packet_info.pop("hashes", None)
print(json.dumps(out, indent=2, default=str))

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time

import requests


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18192")
    parser.add_argument("--width", type=int, default=608)
    parser.add_argument("--height", type=int, default=352)
    parser.add_argument("--frames", type=int, default=124)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260808)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--prefix", default="k100ai_h3_benchmark")
    parser.add_argument("--unet", default="MiniMax_H3_FL2VA_pruned_int8_convrot.safetensors")
    parser.add_argument("--text-encoder", default="qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
    parser.add_argument("--video-vae", default="minimax_h3_video_vae_fp16.safetensors")
    parser.add_argument("--audio-vae", default="minimax_h3_audio_vae_fp32.safetensors")
    parser.add_argument(
        "--prompt",
        default=(
            "A glossy red ball rolls slowly from left to right across a plain wooden table "
            "beside a sunlit window. Static camera, natural shadows, stable geometry. "
            "Audio: a soft rolling sound on wood and quiet room ambience. No text, no logo."
        ),
    )
    args = parser.parse_args()

    if args.tile_size > 256:
        raise SystemExit("For the published K100AI path, keep H3 VAE tile-size <= 256.")

    graph = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": args.unet, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": args.text_encoder, "type": "minimax", "device": "cuda:1"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": args.video_vae}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": args.audio_vae}},
        "5": {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {
                "clip": ["2", 0],
                "vae": ["3", 0],
                "prompt": args.prompt,
                "width": args.width,
                "height": args.height,
                "length": args.frames,
            },
        },
        "6": {"class_type": "RandomNoise", "inputs": {"noise_seed": args.seed}},
        "7": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
        "8": {
            "class_type": "BasicScheduler",
            "inputs": {"model": ["1", 0], "scheduler": "simple", "steps": args.steps, "denoise": 1.0},
        },
        "9": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["5", 0]}},
        "10": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["6", 0],
                "guider": ["9", 0],
                "sampler": ["7", 0],
                "sigmas": ["8", 0],
                "latent_image": ["5", 1],
            },
        },
        "11": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["10", 0], "vae": ["3", 0], "tile_size": args.tile_size, "compile_decoder": False},
        },
        "12": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["10", 0], "vae": ["4", 0]}},
        "13": {"class_type": "CreateVideo", "inputs": {"images": ["11", 0], "fps": 24.0, "audio": ["12", 0], "bit_depth": 8}},
        "14": {"class_type": "SaveVideo", "inputs": {"video": ["13", 0], "filename_prefix": args.prefix, "format": "mp4", "codec": "h264"}},
    }

    start = time.perf_counter()
    response = requests.post(
        args.url.rstrip("/") + "/prompt",
        json={"prompt": graph, "client_id": "k100ai-h3-benchmark"},
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    prompt_id = payload["prompt_id"]
    print(json.dumps({"submitted": prompt_id, "node_errors": payload.get("node_errors", {})}), flush=True)

    while time.perf_counter() - start < args.timeout:
        history = requests.get(args.url.rstrip("/") + "/history/" + prompt_id, timeout=30).json()
        if prompt_id in history:
            item = history[prompt_id]
            status = item.get("status", {})
            if status.get("completed") or status.get("status_str") == "error":
                elapsed = time.perf_counter() - start
                summary = {
                    "elapsed_seconds": round(elapsed, 3),
                    "status": status.get("status_str"),
                    "width": args.width,
                    "height": args.height,
                    "frames": args.frames,
                    "steps": args.steps,
                    "seed": args.seed,
                    "tile_size": args.tile_size,
                    "outputs": item.get("outputs", {}),
                }
                print(json.dumps(summary, indent=2), flush=True)
                raise SystemExit(0 if status.get("status_str") == "success" else 1)
        time.sleep(0.5)

    raise TimeoutError(prompt_id)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Boolean cartoon-car test for LocateAnything.

LocateAnything is a grounding model, so it still predicts boxes internally.
This wrapper converts the two grounding queries into booleans:

- cartoon_car_present: found cartoon/illustrated/toy-like car boxes
- real_world_car_present: found photographic real-world car boxes
- pass: depends on --expect
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from PIL import Image


BOX_RE = re.compile(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>", re.IGNORECASE)

CARTOON_PROMPT = "Locate all cartoon, illustrated, toy-like, or non-photographic depictions of cars."
REAL_WORLD_CAR_PROMPT = (
    "Locate all real-world, photographic cars in this image. "
    "Do not include toy cars, drawings, cartoons, icons, logos, signs, or printed pictures of cars."
)
REAL_WORLD_VEHICLE_PROMPT = (
    "Locate all real-world vehicles in this image. "
    "Include damaged or crashed vehicles. "
    "Do not include drawings, cartoons, toy vehicles, icons, signs, or printed pictures of vehicles."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", action="append", required=True, help="Image path. Can be used more than once.")
    parser.add_argument(
        "--model",
        default=os.environ.get("LOCATEANYTHING_MODEL", "models/LocateAnything-3B"),
        help="HF model id or local model directory.",
    )
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--generation-mode", default="slow", choices=["hybrid", "fast", "slow"])
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-image-side", type=int, default=512)
    parser.add_argument(
        "--real-world-label",
        default="car",
        choices=["car", "vehicle"],
        help="Use vehicle for damaged/crashed cars or broader real-world vehicle tests.",
    )
    parser.add_argument("--out", default="", help="Optional JSONL output file.")
    parser.add_argument(
        "--expect",
        default="cartoon_only",
        choices=["cartoon_only", "mixed", "real_world_only", "neither"],
        help="Expected image type. mixed means both cartoon and real-world cars should be present.",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Print only true/false for each image, instead of JSON.",
    )
    return parser.parse_args()


def load_worker(args: argparse.Namespace) -> Any:
    import torch
    from locateanything_worker import LocateAnythingWorker

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    return LocateAnythingWorker(args.model, device=args.device, dtype=dtype_map[args.dtype])


def resize_for_inference(image: Image.Image, max_side: int) -> tuple[Image.Image, float]:
    if max_side <= 0:
        return image, 1.0
    width, height = image.size
    longest = max(width, height)
    if longest <= max_side:
        return image, 1.0
    scale = max_side / longest
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(new_size, Image.Resampling.LANCZOS), scale


def has_box(answer: str) -> bool:
    return bool(BOX_RE.search(answer or ""))


def run_query(worker: Any, image: Image.Image, prompt: str, args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    result = worker.predict(
        image=image,
        question=prompt,
        generation_mode=args.generation_mode,
        max_new_tokens=args.max_new_tokens,
        temperature=0.0,
        top_p=0.9,
        verbose=True,
    )
    answer = result.get("answer", "")
    return {
        "present": has_box(answer),
        "answer": answer,
        "elapsed_s": time.time() - started,
        "stats": result.get("stats"),
    }


def expected_pass(expect: str, cartoon_present: bool, real_world_present: bool) -> bool:
    if expect == "cartoon_only":
        return cartoon_present and not real_world_present
    if expect == "mixed":
        return cartoon_present and real_world_present
    if expect == "real_world_only":
        return not cartoon_present and real_world_present
    if expect == "neither":
        return not cartoon_present and not real_world_present
    raise ValueError(f"Unknown expectation: {expect}")


def main() -> int:
    args = parse_args()
    worker = load_worker(args)
    out_file = Path(args.out).open("w", encoding="utf-8") if args.out else None

    try:
        for raw_path in args.image:
            image_path = Path(raw_path).resolve()
            original = Image.open(image_path).convert("RGB")
            image, scale = resize_for_inference(original, args.max_image_side)

            cartoon = run_query(worker, image, CARTOON_PROMPT, args)
            real_world_prompt = (
                REAL_WORLD_VEHICLE_PROMPT if args.real_world_label == "vehicle" else REAL_WORLD_CAR_PROMPT
            )
            real_world = run_query(worker, image, real_world_prompt, args)
            passed = expected_pass(args.expect, cartoon["present"], real_world["present"])
            row = {
                "image": str(image_path),
                "expect": args.expect,
                "original_size": list(original.size),
                "inference_size": list(image.size),
                "resize_scale": scale,
                "cartoon_car_present": cartoon["present"],
                "real_world_car_present": real_world["present"],
                "pass": passed,
                "cartoon_prompt": CARTOON_PROMPT,
                "real_world_prompt": real_world_prompt,
                "cartoon_answer": cartoon["answer"],
                "real_world_answer": real_world["answer"],
                "cartoon_elapsed_s": cartoon["elapsed_s"],
                "real_world_elapsed_s": real_world["elapsed_s"],
            }

            if args.plain:
                print(str(row["pass"]).lower())
            else:
                print(json.dumps(row, ensure_ascii=False))
            if out_file:
                out_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_file.flush()
    finally:
        if out_file:
            out_file.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

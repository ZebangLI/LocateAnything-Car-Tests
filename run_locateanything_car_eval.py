#!/usr/bin/env python3
"""
Run targeted LocateAnything tests for car-presence and collision-region cases.

The input manifest is JSONL. Each row describes one image and a list of tasks.
The script writes a JSONL result file and optional annotated images with parsed
LocateAnything boxes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


BOX_RE = re.compile(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>")


PROMPT_PRESETS = {
    "any_car": "Locate all the instances that matches the following description: car.",
    "real_world_car": (
        "Locate all real-world, photographic cars in this image. "
        "Do not include toy cars, drawings, cartoons, icons, logos, signs, or printed pictures of cars."
    ),
    "main_subject_real_world_car": (
        "Locate the real-world car only if it is the main subject of the image. "
        "Ignore cars that are only in the background, printed on signs, reflected, or incidental."
    ),
    "cartoon_car": (
        "Locate all cartoon, illustrated, toy-like, or non-photographic depictions of cars."
    ),
    "driver_side_collision": (
        "Locate the visible collision damage on the driver's side of the real-world car."
    ),
    "passenger_side_collision": (
        "Locate the visible collision damage on the passenger side of the real-world car."
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, help="JSONL test manifest.")
    parser.add_argument(
        "--model",
        default=os.environ.get("LOCATEANYTHING_MODEL", "nvidia/LocateAnything-3B"),
        help="HF model id or local model directory.",
    )
    parser.add_argument("--out", default="results.jsonl", help="Output JSONL path.")
    parser.add_argument(
        "--annotated-dir",
        default="annotated",
        help="Directory for annotated images. Pass empty string to disable.",
    )
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument(
        "--dtype",
        default="float16",
        choices=["float16", "bfloat16", "float32"],
        help="Use float16 on RTX 30-series cards if bfloat16 is unsupported.",
    )
    parser.add_argument("--generation-mode", default="hybrid", choices=["hybrid", "fast", "slow"])
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument(
        "--max-image-side",
        type=int,
        default=768,
        help="Resize images so the longest side is at most this many pixels before inference. Use 0 to disable.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--use-batch-runtime", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifest and write prompts without loading the model.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit nonzero if any task with expected_present has an unexpected result.",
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
    return LocateAnythingWorker(
        args.model,
        device=args.device,
        dtype=dtype_map[args.dtype],
        use_batch_runtime=args.use_batch_runtime,
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return rows


def parse_boxes(answer: str, image_width: int, image_height: int) -> list[dict[str, float]]:
    boxes = []
    for match in BOX_RE.finditer(answer or ""):
        x1, y1, x2, y2 = [int(v) for v in match.groups()]
        boxes.append(
            {
                "x1": x1 / 1000 * image_width,
                "y1": y1 / 1000 * image_height,
                "x2": x2 / 1000 * image_width,
                "y2": y2 / 1000 * image_height,
                "cx": (x1 + x2) / 2000 * image_width,
                "cy": (y1 + y2) / 2000 * image_height,
            }
        )
    return boxes


def iou(a: dict[str, float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a["x1"], a["y1"], a["x2"], a["y2"]
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return 0.0 if denom <= 0 else inter / denom


def task_prompt(task: dict[str, Any]) -> str:
    if "prompt" in task:
        return str(task["prompt"])
    preset = task.get("preset")
    if preset not in PROMPT_PRESETS:
        known = ", ".join(sorted(PROMPT_PRESETS))
        raise ValueError(f"Unknown preset {preset!r}; known presets: {known}")
    return PROMPT_PRESETS[preset]


def evaluate_expectations(task: dict[str, Any], boxes: list[dict[str, float]]) -> dict[str, Any]:
    present = bool(boxes)
    verdict = {"present": present, "pass": None, "notes": []}

    if "expected_present" in task:
        expected = bool(task["expected_present"])
        verdict["pass"] = present == expected
        if present != expected:
            verdict["notes"].append(f"expected_present={expected}, got {present}")

    if "expected_region" in task and boxes:
        threshold = float(task.get("iou_threshold", 0.3))
        best = max(iou(box, task["expected_region"]) for box in boxes)
        verdict["best_iou"] = best
        region_pass = best >= threshold
        verdict["pass"] = region_pass if verdict["pass"] is None else verdict["pass"] and region_pass
        if not region_pass:
            verdict["notes"].append(f"best_iou={best:.3f} < {threshold:.3f}")

    return verdict


def draw_annotations(
    image: Image.Image,
    annotations: list[dict[str, Any]],
    out_path: Path,
) -> None:
    canvas = image.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)
    colors = ["#e53935", "#1e88e5", "#43a047", "#fb8c00", "#8e24aa", "#00acc1"]
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    for idx, ann in enumerate(annotations):
        color = colors[idx % len(colors)]
        label = ann["task_id"]
        for box in ann["boxes"]:
            xy = [box["x1"], box["y1"], box["x2"], box["y2"]]
            draw.rectangle(xy, outline=color, width=4)
            text_xy = (box["x1"] + 3, max(0, box["y1"] - 20))
            draw.text(text_xy, label, fill=color, font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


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


def main() -> int:
    args = parse_args()
    manifest_path = Path(args.manifest).resolve()
    out_path = Path(args.out).resolve()
    annotated_dir = Path(args.annotated_dir).resolve() if args.annotated_dir else None
    rows = read_jsonl(manifest_path)

    worker = None if args.dry_run else load_worker(args)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    failures = 0
    with out_path.open("w", encoding="utf-8") as out_file:
        for case in rows:
            image_path = (manifest_path.parent / case["image"]).resolve()
            original_image = Image.open(image_path).convert("RGB")
            image, resize_scale = resize_for_inference(original_image, args.max_image_side)
            width, height = image.size
            case_annotations = []

            for task in case["tasks"]:
                task_id = task.get("id") or task.get("preset") or "task"
                prompt = task_prompt(task)
                started = time.time()
                if args.dry_run:
                    result = {"answer": "", "stats": {"dry_run": True}}
                else:
                    result = worker.predict(
                        image=image,
                        question=prompt,
                        generation_mode=args.generation_mode,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        verbose=True,
                    )
                elapsed_s = time.time() - started
                answer = result.get("answer", "")
                boxes = parse_boxes(answer, width, height)
                if args.dry_run:
                    verdict = {"present": None, "pass": None, "notes": ["dry_run: model was not loaded"]}
                else:
                    verdict = evaluate_expectations(task, boxes)
                if verdict["pass"] is False:
                    failures += 1

                output_row = {
                    "case_id": case.get("id", image_path.stem),
                    "image": str(image_path),
                    "original_size": list(original_image.size),
                    "inference_size": [width, height],
                    "resize_scale": resize_scale,
                    "task_id": task_id,
                    "prompt": prompt,
                    "answer": answer,
                    "boxes": boxes,
                    "elapsed_s": elapsed_s,
                    "verdict": verdict,
                    "model_stats": result.get("stats"),
                }
                out_file.write(json.dumps(output_row, ensure_ascii=False) + "\n")
                out_file.flush()
                case_annotations.append({"task_id": task_id, "boxes": boxes})

            if annotated_dir:
                draw_annotations(image, case_annotations, annotated_dir / f"{case.get('id', image_path.stem)}.jpg")

    if args.strict and failures:
        print(f"{failures} expectation(s) failed. See {out_path}", file=sys.stderr)
        return 1
    print(f"Wrote {out_path}")
    if annotated_dir:
        print(f"Wrote annotations to {annotated_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

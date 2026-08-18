#!/usr/bin/env python3
"""
Create small synthetic smoke-test images for the car evaluation harness.

These images are intentionally simple. They are useful for checking that the
pipeline runs and annotation files are produced, not for judging production
model quality. Use real photos for final evaluation.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "sample_images"


def font(size: int = 24) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def draw_simple_car(draw: ImageDraw.ImageDraw, x: int, y: int, scale: float, fill: str, outline: str) -> None:
    body = [x, y + int(35 * scale), x + int(150 * scale), y + int(80 * scale)]
    roof = [
        x + int(35 * scale),
        y + int(5 * scale),
        x + int(105 * scale),
        y + int(45 * scale),
    ]
    draw.rounded_rectangle(body, radius=int(12 * scale), fill=fill, outline=outline, width=max(1, int(3 * scale)))
    draw.polygon(
        [
            (roof[0], roof[3]),
            (roof[0] + int(20 * scale), roof[1]),
            (roof[2] - int(20 * scale), roof[1]),
            (roof[2], roof[3]),
        ],
        fill="#b9e3ff",
        outline=outline,
    )
    for cx in (x + int(35 * scale), x + int(115 * scale)):
        draw.ellipse(
            [
                cx - int(15 * scale),
                y + int(68 * scale),
                cx + int(15 * scale),
                y + int(98 * scale),
            ],
            fill="#232323",
            outline=outline,
        )


def background_car_case() -> None:
    img = Image.new("RGB", (900, 600), "#dbeafe")
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 390, 900, 600], fill="#9ca3af")
    draw.rectangle([0, 330, 900, 390], fill="#86efac")
    draw_simple_car(draw, 650, 300, 0.7, "#64748b", "#111827")
    draw.ellipse([250, 115, 430, 295], fill="#f4c2a1", outline="#111827", width=4)
    draw.rectangle([285, 295, 395, 520], fill="#2563eb", outline="#111827", width=4)
    draw.line([285, 340, 190, 450], fill="#111827", width=12)
    draw.line([395, 340, 500, 450], fill="#111827", width=12)
    draw.text((30, 30), "Main subject: person; car is background", fill="#111827", font=font(28))
    img.save(IMAGE_DIR / "01_background_car_main_person.png")


def cartoon_car_case() -> None:
    img = Image.new("RGB", (900, 600), "#fff7ed")
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 465, 900, 600], fill="#fde68a")
    draw_simple_car(draw, 235, 205, 2.0, "#ef4444", "#7f1d1d")
    draw.arc([160, 140, 730, 520], 200, 340, fill="#f97316", width=9)
    draw.text((70, 55), "Cartoon car drawing, not a real-world car", fill="#111827", font=font(30))
    img.save(IMAGE_DIR / "02_cartoon_car.png")


def collision_case(filename: str, damage_left: bool) -> None:
    img = Image.new("RGB", (1000, 650), "#e0f2fe")
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 455, 1000, 650], fill="#71717a")
    draw.rounded_rectangle([170, 245, 850, 440], radius=35, fill="#1d4ed8", outline="#0f172a", width=5)
    draw.polygon([(300, 245), (415, 135), (640, 135), (760, 245)], fill="#93c5fd", outline="#0f172a")
    draw.line([510, 245, 510, 440], fill="#0f172a", width=4)
    draw.line([170, 350, 850, 350], fill="#0f172a", width=3)
    for cx in (300, 720):
        draw.ellipse([cx - 65, 390, cx + 65, 520], fill="#111827", outline="#030712", width=5)
        draw.ellipse([cx - 28, 427, cx + 28, 483], fill="#d1d5db")
    damage_x = 250 if damage_left else 650
    draw.polygon(
        [
            (damage_x, 280),
            (damage_x + 75, 315),
            (damage_x + 35, 360),
            (damage_x + 95, 405),
            (damage_x + 5, 395),
            (damage_x - 35, 335),
        ],
        fill="#dc2626",
        outline="#7f1d1d",
    )
    label = "driver-side damage on left door" if damage_left else "passenger-side damage on right door"
    draw.text((50, 55), label, fill="#111827", font=font(32))
    img.save(IMAGE_DIR / filename)


def main() -> None:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    background_car_case()
    cartoon_car_case()
    collision_case("03_driver_side_damage_left_view.png", damage_left=True)
    collision_case("04_passenger_side_damage_right_view.png", damage_left=False)
    print(f"Wrote sample images to {IMAGE_DIR}")


if __name__ == "__main__":
    main()

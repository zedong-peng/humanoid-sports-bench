"""Regenerate the gym's small texture assets with Pillow. Run from the repository root."""

import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DEST = Path(__file__).resolve().parents[1] / "sports_bench/data/gym_art"
DEST.mkdir(parents=True, exist_ok=True)
rng = random.Random(2601)


def bold(size):
    for name in (
        "DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise RuntimeError("Install DejaVu Sans or Arial to regenerate the labels")


def label(key, title, size, background, ink):
    image = Image.new("RGB", size, background)
    draw = ImageDraw.Draw(image)
    font = bold(size[1] * 2)
    bounds = draw.textbbox((0, 0), title, font=font)
    scale = min(
        size[0] * 0.88 / (bounds[2] - bounds[0]),
        size[1] * 0.67 / (bounds[3] - bounds[1]),
    )
    font = bold(max(1, round(font.size * scale)))
    left, top, right, bottom = draw.textbbox((0, 0), title, font=font)
    draw.text(
        ((size[0] - right - left) / 2, (size[1] - bottom - top) / 2),
        title,
        font=font,
        fill=ink,
    )
    image.save(DEST / (key + ".png"), optimize=True)


for kg in sorted({i * 2.5 for i in range(1, 11)} | {i * 5 for i in range(1, 16)}):
    label(
        "kg_" + format(kg, "g").replace(".", "p"),
        f"{kg:g} KG",
        (224, 80),
        (39, 44, 44),
        (245, 236, 215),
    )
for key, title in (
    ("dumbbells", "DUMBBELLS"),
    ("bench_press", "BENCH PRESS"),
    ("cables", "DUAL PULLEY"),
    ("smith", "SMITH MACHINE"),
    ("power_rack", "POWER RACK"),
    ("gym", "EMBODIED GYM"),
):
    label(key, title, (960, 160), (31, 49, 51), (242, 229, 200))

size = 512
tile = Image.new("RGB", (size, size))
tile.putdata(
    [(44 + (a := rng.randint(-4, 5)), 48 + a, 48 + a) for _ in range(size * size)]
)
d = ImageDraw.Draw(tile)
for i in range(13000):
    x, y = rng.randrange(size), rng.randrange(size)
    col = rng.choice([(64, 69, 69), (71, 73, 71), (37, 40, 42), (88, 86, 77)])
    d.line((x, y, x + rng.randrange(2), y + rng.randrange(2)), fill=col)
d.line((0, 0, size - 1, 0), fill=(29, 31, 32), width=2)
d.line((0, 0, 0, size - 1), fill=(29, 31, 32), width=2)
tile.save(DEST / "floor.png", optimize=True)

wood = Image.new("RGB", (512, 256))
wood.putdata(
    [
        (
            int(
                160
                + (
                    a := 8 * math.sin(0.55 * y + 1.4 * math.sin(x / 108))
                    + 4 * math.sin(y * 0.21 + x * 0.01)
                    + rng.uniform(-4, 4)
                )
            ),
            int(119 + a),
            int(75 + a * 0.72),
        )
        for y in range(256)
        for x in range(512)
    ]
)
d = ImageDraw.Draw(wood)
for y in range(0, 256, 64):
    d.line((0, y, 512, y), fill=(112, 84, 59))
wood.save(DEST / "oak.png", optimize=True)

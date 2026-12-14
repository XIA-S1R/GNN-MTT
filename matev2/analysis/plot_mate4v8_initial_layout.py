from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mate.config import load_config  # noqa: E402
from mate.placement import place_entities  # noqa: E402
from mate import constants  # noqa: E402


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    filename = "arialbd.ttf" if bold else "arial.ttf"
    path = Path("C:/Windows/Fonts") / filename
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default()


def dashed_rectangle(draw: ImageDraw.ImageDraw, box, fill, width=2, dash=12, gap=8):
    x0, y0, x1, y1 = box
    for y in (y0, y1):
        x = x0
        while x < x1:
            draw.line((x, y, min(x + dash, x1), y), fill=fill, width=width)
            x += dash + gap
    for x in (x0, x1):
        y = y0
        while y < y1:
            draw.line((x, y, x, min(y + dash, y1)), fill=fill, width=width)
            y += dash + gap


def dashed_circle(draw: ImageDraw.ImageDraw, center, radius, fill, width=2):
    cx, cy = center
    box = (cx - radius, cy - radius, cx + radius, cy + radius)
    for start in range(0, 360, 18):
        draw.arc(box, start=start, end=start + 9, fill=fill, width=width)


def main() -> None:
    config_path = ROOT / "mate" / "assets" / "MATE-4v8-9.yaml"
    cfg = load_config(config_path)

    # Use a fixed CPU seed to make this illustrative reset reproducible.
    generator = torch.Generator(device="cpu").manual_seed(0)
    placement = place_entities(
        cfg,
        batch=32,
        generator=generator,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    camera_xy = placement.camera_location[0].tolist()
    obstacle_xy = placement.obstacle_location[0].tolist()
    obstacle_r = placement.obstacle_radius[0].tolist()

    width, height = 1600, 1160
    image = Image.new("RGBA", (width, height), (250, 251, 253, 255))
    draw = ImageDraw.Draw(image)

    title_font = font(31, bold=True)
    section_font = font(21, bold=True)
    body_font = font(18)
    small_font = font(15)

    draw.text((75, 28), "MATE-4v8-9: one initial layout", font=title_font, fill=(28, 39, 55))
    draw.text(
        (78, 72),
        "Seed 0, environment 0 (reproducible CPU placement sample; positions randomize at reset)",
        font=small_font,
        fill=(88, 99, 112),
    )

    left, top, side = 125, 140, 850
    right, bottom = left + side, top + side
    arena = constants.TERRAIN_SIZE

    def xy(point):
        x, y = point
        return (
            left + (x + arena) / (2 * arena) * side,
            top + (arena - y) / (2 * arena) * side,
        )

    def box_px(xmin, ymin, xmax, ymax):
        # Thin legal placement segments are drawn with a small visible width.
        if xmin == xmax:
            xmin -= 10
            xmax += 10
        if ymin == ymax:
            ymin -= 10
            ymax += 10
        x0, y0 = xy((xmin, ymax))
        x1, y1 = xy((xmax, ymin))
        return (x0, y0, x1, y1)

    # Grid and arena boundary.
    for tick in range(-1000, 1001, 250):
        x0, y0 = xy((tick, -1000))
        x1, y1 = xy((tick, 1000))
        gx0, gy0 = xy((-1000, tick))
        gx1, gy1 = xy((1000, tick))
        color = (202, 209, 218) if tick == 0 else (231, 235, 240)
        draw.line((x0, y0, x1, y1), fill=color, width=2 if tick == 0 else 1)
        draw.line((gx0, gy0, gx1, gy1), fill=color, width=2 if tick == 0 else 1)
    draw.rectangle((left, top, right, bottom), outline=(62, 74, 90), width=3)

    # UAV start regions (solid blue) and obstacle center placement regions (dashed amber).
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    for lo, hi in zip(cfg.camera_boxes.low, cfg.camera_boxes.high):
        overlay_draw.rectangle(box_px(lo[0], lo[1], hi[0], hi[1]), fill=(44, 117, 214, 28))
    for lo, hi in zip(cfg.obstacle_boxes.low, cfg.obstacle_boxes.high):
        overlay_draw.rectangle(box_px(lo[0], lo[1], hi[0], hi[1]), fill=(238, 157, 55, 24))
    image = Image.alpha_composite(image, overlay)
    draw = ImageDraw.Draw(image)
    for lo, hi in zip(cfg.camera_boxes.low, cfg.camera_boxes.high):
        draw.rectangle(box_px(lo[0], lo[1], hi[0], hi[1]), outline=(50, 112, 194), width=2)
    for lo, hi in zip(cfg.obstacle_boxes.low, cfg.obstacle_boxes.high):
        dashed_rectangle(draw, box_px(lo[0], lo[1], hi[0], hi[1]), (204, 128, 37), width=2)

    # Tick labels.
    for tick in (-1000, -500, 0, 500, 1000):
        x, _ = xy((tick, -1000))
        draw.text((x - 20, bottom + 12), str(tick), font=small_font, fill=(65, 75, 89))
        _, y = xy((-1000, tick))
        draw.text((left - 52, y - 10), str(tick), font=small_font, fill=(65, 75, 89))
    draw.text((left + side / 2 - 58, bottom + 42), "x (simulation units)", font=small_font, fill=(50, 61, 76))
    draw.text((35, top + side / 2 - 50), "y (simulation units)", font=small_font, fill=(50, 61, 76))

    scale = side / (2 * arena)
    cam_radius_px = cfg.camera_radius * scale

    # Collision envelopes for camera centers, then physical obstacle disks.
    for idx, (center, radius) in enumerate(zip(obstacle_xy, obstacle_r), start=1):
        cx, cy = xy(center)
        exclusion_radius = (radius + cfg.camera_radius) * scale
        dashed_circle(draw, (cx, cy), exclusion_radius, (218, 130, 45), width=2)
        rpx = radius * scale
        draw.ellipse(
            (cx - rpx, cy - rpx, cx + rpx, cy + rpx),
            fill=(211, 71, 68, 190),
            outline=(153, 42, 43),
            width=2,
        )
        draw.text((cx + 5, cy - 13), str(idx), font=small_font, fill=(255, 255, 255))

    # Initial camera disks and triangular markers.
    for idx, center in enumerate(camera_xy, start=1):
        cx, cy = xy(center)
        draw.ellipse(
            (cx - cam_radius_px, cy - cam_radius_px, cx + cam_radius_px, cy + cam_radius_px),
            outline=(37, 91, 166),
            width=2,
        )
        points = [(cx, cy - 12), (cx - 10, cy + 9), (cx + 10, cy + 9)]
        draw.polygon(points, fill=(35, 106, 204), outline=(18, 62, 126))
        draw.text((cx + 10, cy + 8), f"U{idx}", font=small_font, fill=(20, 68, 137))

    # Right-side legend and quantitative summary.
    panel_x = 1035
    draw.text((panel_x, 145), "Map setup", font=section_font, fill=(28, 39, 55))
    entries = [
        ((44, 117, 214), "Solid blue boxes: camera start regions"),
        ((204, 128, 37), "Dashed amber boxes: obstacle center ranges"),
        ((190, 58, 57), "Red disks: sampled physical obstacles"),
        ((218, 130, 45), "Amber rings: obstacle radius + camera radius"),
        ((35, 106, 204), "Blue triangles: initial UAV centers"),
    ]
    y = 185
    for color, label in entries:
        if "boxes" in label and "Dashed" not in label:
            draw.rectangle((panel_x, y + 3, panel_x + 23, y + 23), outline=color, fill=(44, 117, 214, 45), width=2)
        elif "Dashed" in label:
            dashed_rectangle(draw, (panel_x, y + 3, panel_x + 23, y + 23), color, width=2, dash=5, gap=3)
        elif "disks" in label:
            draw.ellipse((panel_x + 2, y + 3, panel_x + 22, y + 23), fill=color, outline=(153, 42, 43))
        elif "rings" in label:
            dashed_circle(draw, (panel_x + 12, y + 13), 10, color, width=2)
        else:
            draw.polygon([(panel_x + 12, y + 2), (panel_x + 2, y + 22), (panel_x + 22, y + 22)], fill=color)
        draw.text((panel_x + 36, y + 1), label, font=small_font, fill=(54, 64, 78))
        y += 37

    draw.line((panel_x, y + 4, width - 65, y + 4), fill=(210, 216, 224), width=2)
    y += 27
    draw.text((panel_x, y), "Density and geometry", font=section_font, fill=(28, 39, 55))
    y += 43

    area = (2 * constants.TERRAIN_SIZE) ** 2
    r_low, r_high = cfg.obstacle_radius_range
    mean_r = (r_low + r_high) / 2
    mean_r2 = (r_low * r_low + r_low * r_high + r_high * r_high) / 3
    obstacle_area_pct = cfg.num_obstacles * math.pi * mean_r2 / area * 100
    expanded_area_pct = (
        cfg.num_obstacles
        * math.pi
        * (mean_r2 + 2 * cfg.camera_radius * mean_r + cfg.camera_radius**2)
        / area
        * 100
    )
    summary = [
        f"Arena: {2 * constants.TERRAIN_SIZE:.0f} x {2 * constants.TERRAIN_SIZE:.0f} units",
        f"Obstacles: {cfg.num_obstacles} per scene; radius {r_low:.0f}-{r_high:.0f}",
        f"Cameras: {cfg.num_cameras}; radius {cfg.camera_radius:.0f}",
        f"Expected physical disk area: about {obstacle_area_pct:.1f}% of arena",
        f"Expected sum of collision envelopes: about {expanded_area_pct:.1f}%",
        "(r_obstacle + 40; sum ignores overlap and edge clipping)",
        "Obstacle centers use fixed boxes, not uniform whole-map sampling.",
        "Initial camera zones occupy four 300 x 300 corner blocks.",
    ]
    for line in summary:
        draw.text((panel_x, y), line, font=small_font, fill=(54, 64, 78))
        y += 30

    draw.rounded_rectangle((panel_x, 790, width - 65, 960), radius=12, fill=(241, 244, 248), outline=(205, 212, 221), width=2)
    draw.text((panel_x + 18, 807), "What this says", font=section_font, fill=(28, 39, 55))
    notes = [
        "Global obstacle area is modest, but obstacles are concentrated",
        "in four quadrant bands, the center, and four edge slots.",
        "The spawn sampler avoids initial overlaps; later movement can",
        "still enter the expanded collision envelopes shown on the map.",
    ]
    for i, line in enumerate(notes):
        draw.text((panel_x + 18, 846 + i * 25), line, font=small_font, fill=(54, 64, 78))

    draw.text(
        (78, 1094),
        "Illustrative seeded placement from the current YAML and placement code; every environment reset samples a new layout.",
        font=small_font,
        fill=(88, 99, 112),
    )

    out = Path(__file__).resolve().parent / "MATE-4v8-9-initial-layout-seed0.png"
    image.convert("RGB").save(out, quality=95)
    print(out)
    print("camera_xy", camera_xy)
    print("obstacle_xy", obstacle_xy)
    print("obstacle_radii", obstacle_r)
    print("expected_physical_area_percent", obstacle_area_pct)
    print("expected_collision_envelope_sum_percent", expanded_area_pct)


if __name__ == "__main__":
    main()

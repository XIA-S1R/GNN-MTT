from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
DATA = HERE / "MATE-4v8-9-policy-test-episode.json"
OUT_PNG = HERE / "MATE-4v8-9-policy-test-episode.png"
OUT_GIF = HERE / "MATE-4v8-9-policy-test-episode.gif"

W, H = 1600, 1160
LEFT, TOP, SIDE = 125, 140, 850
RIGHT, BOTTOM = LEFT + SIDE, TOP + SIDE
LIM = 1000.0
PALETTE = [(35, 105, 205), (37, 145, 92), (145, 86, 185), (224, 126, 32)]


def get_font(size: int, bold: bool = False):
    path = Path("C:/Windows/Fonts") / ("arialbd.ttf" if bold else "arial.ttf")
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default()


TITLE = get_font(30, True)
HEADER = get_font(21, True)
BODY = get_font(17)
SMALL = get_font(15)


def project(x: float, y: float) -> tuple[float, float]:
    return (
        LEFT + (x + LIM) / (2 * LIM) * SIDE,
        TOP + (LIM - y) / (2 * LIM) * SIDE,
    )


def dashed_circle(draw: ImageDraw.ImageDraw, center, radius: float, color, width=2):
    x, y = center
    box = (x - radius, y - radius, x + radius, y + radius)
    for start in range(0, 360, 18):
        draw.arc(box, start=start, end=start + 9, fill=color, width=width)


def star(draw: ImageDraw.ImageDraw, center, radius=15, color=(210, 35, 38)):
    x, y = center
    points = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        r = radius if i % 2 == 0 else radius * 0.45
        points.append((x + r * math.cos(a), y + r * math.sin(a)))
    draw.polygon(points, fill=color, outline=(115, 20, 22))


def make_base(data, colliding_camera: int, colliding_obstacle: int) -> Image.Image:
    image = Image.new("RGB", (W, H), (250, 251, 253))
    d = ImageDraw.Draw(image)
    d.text((75, 28), "MATE-4v8-9: deterministic policy test episode", font=TITLE, fill=(28, 39, 55))
    d.text(
        (78, 72),
        f"Checkpoint {data['checkpoint_iteration']} | seed {data['seed']} | {data['num_steps']} steps",
        font=SMALL,
        fill=(88, 99, 112),
    )

    for tick in range(-1000, 1001, 250):
        x0, y0 = project(tick, -1000)
        x1, y1 = project(tick, 1000)
        gx0, gy0 = project(-1000, tick)
        gx1, gy1 = project(1000, tick)
        color = (202, 209, 218) if tick == 0 else (231, 235, 240)
        d.line((x0, y0, x1, y1), fill=color, width=2 if tick == 0 else 1)
        d.line((gx0, gy0, gx1, gy1), fill=color, width=2 if tick == 0 else 1)
    d.rectangle((LEFT, TOP, RIGHT, BOTTOM), outline=(62, 74, 90), width=3)

    for tick in (-1000, -500, 0, 500, 1000):
        x, _ = project(tick, -1000)
        _, y = project(-1000, tick)
        d.text((x - 20, BOTTOM + 12), str(tick), font=SMALL, fill=(65, 75, 89))
        d.text((LEFT - 52, y - 10), str(tick), font=SMALL, fill=(65, 75, 89))
    d.text((LEFT + SIDE / 2 - 58, BOTTOM + 42), "x (simulation units)", font=SMALL, fill=(50, 61, 76))
    d.text((35, TOP + SIDE / 2 - 50), "y (simulation units)", font=SMALL, fill=(50, 61, 76))

    scale = SIDE / (2 * LIM)
    for i, (center, radius) in enumerate(zip(data["obstacle_xy"], data["obstacle_radii"]), start=1):
        cx, cy = project(*center)
        r = radius * scale
        dashed_circle(d, (cx, cy), (radius + data["camera_radius"]) * scale, (224, 137, 48), 2)
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(216, 77, 72), outline=(143, 42, 43), width=2)
        d.text((cx + 3, cy - 12), str(i), font=SMALL, fill=(255, 255, 255))

    panel_x = 1035
    d.text((panel_x, 145), "Episode result", font=HEADER, fill=(28, 39, 55))
    collision = data["collision"]
    info = [
        f"Outcome: obstacle collision at step {collision.get('collision_step', data['num_steps'])}",
        f"Closest contact: UAV {colliding_camera + 1} with obstacle {colliding_obstacle + 1}",
        f"Within-step contact fraction: {collision.get('collision_time', 0.0):.3f}",
        f"Task reward on terminal step: {collision.get('task_reward', 0.0):.2f}",
        f"Collision penalty: {collision.get('collision_penalty', 0.0):.2f}",
        f"Episode return: {data['episode_return']:.2f}",
        f"Inter-UAV collision: {collision.get('collision_inter_uav', False)}",
        f"Boundary collision: {collision.get('collision_boundary', False)}",
    ]
    y = 185
    for line in info:
        d.text((panel_x, y), line, font=BODY, fill=(54, 64, 78))
        y += 34

    d.line((panel_x, 474, W - 65, 474), fill=(210, 216, 224), width=2)
    d.text((panel_x, 496), "Legend", font=HEADER, fill=(28, 39, 55))
    y = 536
    legend = [
        (PALETTE[0], "UAV 1 path"),
        (PALETTE[1], "UAV 2 path"),
        (PALETTE[2], "UAV 3 path"),
        (PALETTE[3], "UAV 4 path"),
    ]
    for color, label in legend:
        d.line((panel_x, y + 10, panel_x + 42, y + 10), fill=color, width=5)
        d.ellipse((panel_x + 16, y + 3, panel_x + 29, y + 16), fill=color, outline=(30, 45, 60))
        d.text((panel_x + 55, y), label, font=BODY, fill=(54, 64, 78))
        y += 34
    dashed_circle(d, (panel_x + 18, y + 12), 12, (224, 137, 48), 2)
    d.text((panel_x + 55, y), "Obstacle + UAV collision radius", font=BODY, fill=(54, 64, 78))
    y += 39
    d.ellipse((panel_x + 7, y + 1, panel_x + 29, y + 23), outline=(55, 75, 95), width=2)
    d.text((panel_x + 55, y), "UAV start / current position", font=BODY, fill=(54, 64, 78))
    y += 37
    star(d, (panel_x + 18, y + 12), 12)
    d.text((panel_x + 55, y), "First collision point", font=BODY, fill=(54, 64, 78))

    d.rounded_rectangle((panel_x, 790, W - 65, 955), radius=12, fill=(241, 244, 248), outline=(205, 212, 221), width=2)
    d.text((panel_x + 18, 808), "Reading this replay", font=HEADER, fill=(28, 39, 55))
    notes = [
        "Paths stop at the earliest team collision. The orange ring",
        "marks obstacle radius plus UAV radius (40 units).",
        "The test actor uses deterministic argmax actions; the",
        "episode seed fixes the environment and target-policy draws.",
    ]
    for i, line in enumerate(notes):
        d.text((panel_x + 18, 849 + 25 * i), line, font=SMALL, fill=(54, 64, 78))
    d.text(
        (78, 1094),
        "Coordinates and obstacle geometry were captured from one independent CPU replay; the training process was not modified.",
        font=SMALL,
        fill=(88, 99, 112),
    )
    return image


def draw_state(base: Image.Image, data, step: int, colliding_camera: int, colliding_obstacle: int):
    frame = base.copy()
    d = ImageDraw.Draw(frame)
    positions = data["camera_positions_by_step"]
    upto = min(step, len(positions) - 1)
    for agent in range(len(positions[0])):
        points = [project(*positions[t][agent]) for t in range(upto + 1)]
        color = PALETTE[agent % len(PALETTE)]
        if len(points) > 1:
            d.line(points, fill=color, width=4, joint="curve")
        sx, sy = points[0]
        ex, ey = points[-1]
        d.ellipse((sx - 7, sy - 7, sx + 7, sy + 7), fill=(255, 255, 255), outline=color, width=3)
        d.ellipse((ex - 9, ey - 9, ex + 9, ey + 9), fill=color, outline=(30, 45, 60), width=2)
        d.text((ex + 8, ey + 4), f"U{agent + 1}", font=SMALL, fill=color)
    if step >= data["num_steps"]:
        collision_pos = positions[-1][colliding_camera]
        star(d, project(*collision_pos), 18)
    d.rounded_rectangle((LEFT + 12, TOP + 12, LEFT + 170, TOP + 52), radius=8, fill=(255, 255, 255), outline=(200, 207, 216), width=1)
    label = f"Step {upto}/{data['num_steps']}"
    if step >= data["num_steps"]:
        label += "  COLLISION"
    d.text((LEFT + 25, TOP + 20), label, font=SMALL, fill=(40, 50, 65))
    return frame


def main() -> None:
    data = json.loads(DATA.read_text(encoding="utf8"))
    obstacles = data["obstacle_xy"]
    radii = data["obstacle_radii"]
    final = data["camera_positions_by_step"][-1]
    best = (float("inf"), 0, 0)
    for i, pos in enumerate(final):
        for j, center in enumerate(obstacles):
            distance = math.hypot(pos[0] - center[0], pos[1] - center[1])
            clearance = distance - radii[j] - data["camera_radius"]
            if clearance < best[0]:
                best = (clearance, i, j)
    clearance, colliding_camera, colliding_obstacle = best

    base = make_base(data, colliding_camera, colliding_obstacle)
    final_frame = draw_state(base, data, data["num_steps"], colliding_camera, colliding_obstacle)
    final_frame.save(OUT_PNG)

    frames = [draw_state(base, data, step, colliding_camera, colliding_obstacle) for step in range(data["num_steps"] + 1)]
    durations = [450] * len(frames)
    durations[-1] = 1800
    frames[0].save(OUT_GIF, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print("png", OUT_PNG)
    print("gif", OUT_GIF)
    print("collision_camera", colliding_camera + 1)
    print("nearest_obstacle", colliding_obstacle + 1)
    print("terminal_clearance", clearance)


if __name__ == "__main__":
    main()

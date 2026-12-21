from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "entropy-trial-replays-2026-11-05" / "replays.json"
OUT_PATH = HERE / "entropy-trial-replays-2026-11-05" / "policy-rollout-comparison.png"
GIF_PATH = HERE / "entropy-trial-replays-2026-11-05" / "slow-entropy-sampled-rollout.gif"

COLORS = [(34, 105, 205), (35, 143, 91), (142, 79, 174), (220, 119, 30)]
OBSTACLE = (202, 67, 62)
ENVELOPE = (224, 139, 44)
INK = (35, 45, 59)
MUTED = (90, 101, 116)
GRID = (222, 227, 233)
ARENA = 1000.0


def font(size: int, bold: bool = False):
    name = "arialbd.ttf" if bold else "arial.ttf"
    path = Path("C:/Windows/Fonts") / name
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default()


TITLE = font(31, True)
PANEL_TITLE = font(20, True)
BODY = font(16)
SMALL = font(13)
TINY = font(11)


def project(x: float, y: float, left: float, top: float, side: float):
    return (
        left + (x + ARENA) / (2 * ARENA) * side,
        top + (ARENA - y) / (2 * ARENA) * side,
    )


def dashed_circle(draw, box, color, width=2, dash=10, gap=7):
    x0, y0, x1, y1 = box
    for start in range(0, 360, dash + gap):
        draw.arc(box, start=start, end=min(start + dash, 360), fill=color, width=width)


def dashed_segment(draw, p0, p1, color, width=3, dash=11, gap=7):
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length <= 0:
        return
    ux, uy = dx / length, dy / length
    start = 0.0
    while start < length:
        end = min(start + dash, length)
        draw.line(
            (p0[0] + ux * start, p0[1] + uy * start,
             p0[0] + ux * end, p0[1] + uy * end),
            fill=color,
            width=width,
        )
        start += dash + gap


def draw_star(draw, x, y, radius=11, color=(190, 30, 35)):
    points = []
    for i in range(10):
        angle = -math.pi / 2 + i * math.pi / 5
        r = radius if i % 2 == 0 else radius * 0.45
        points.append((x + r * math.cos(angle), y + r * math.sin(angle)))
    draw.polygon(points, fill=color, outline=(110, 20, 22))


def draw_arena(draw, box, data):
    left, top, side = box
    right, bottom = left + side, top + side
    for tick in (-1000, -500, 0, 500, 1000):
        x0, y0 = project(tick, -1000, left, top, side)
        x1, y1 = project(tick, 1000, left, top, side)
        gx0, gy0 = project(-1000, tick, left, top, side)
        gx1, gy1 = project(1000, tick, left, top, side)
        color = (182, 191, 203) if tick == 0 else GRID
        draw.line((x0, y0, x1, y1), fill=color, width=2 if tick == 0 else 1)
        draw.line((gx0, gy0, gx1, gy1), fill=color, width=2 if tick == 0 else 1)
        draw.text((x0 - 12, bottom + 7), str(tick), font=TINY, fill=MUTED)
        draw.text((left - 42, y1 - 7), str(tick), font=TINY, fill=MUTED)
    draw.rectangle((left, top, right, bottom), outline=(76, 88, 104), width=2)

    scale = side / (2 * ARENA)
    camera_radius = data["camera_radius"]
    for center, radius in zip(data["obstacle_xy"], data["obstacle_radii"]):
        cx, cy = project(center[0], center[1], left, top, side)
        r = radius * scale
        rr = (radius + camera_radius) * scale
        dashed_circle(draw, (cx - rr, cy - rr, cx + rr, cy + rr), ENVELOPE, width=2)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=OBSTACLE, outline=(131, 37, 36), width=1)


def collision_position(replay, data):
    positions = replay["positions"][-1]
    kind = replay["collision"]
    if not kind["any"]:
        return None
    if kind["obstacle"]:
        best = (float("inf"), None)
        for i, pos in enumerate(positions):
            for center, radius in zip(data["obstacle_xy"], data["obstacle_radii"]):
                clearance = abs(math.hypot(pos[0] - center[0], pos[1] - center[1]) - radius - data["camera_radius"])
                if clearance < best[0]:
                    best = (clearance, pos)
        return best[1]
    if kind["boundary"]:
        return min(
            positions,
            key=lambda p: min(ARENA - data["camera_radius"] - abs(p[0]), ARENA - data["camera_radius"] - abs(p[1])),
        )
    if kind["inter_uav"] and len(positions) > 1:
        best = (float("inf"), None)
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                distance = math.hypot(positions[i][0] - positions[j][0], positions[i][1] - positions[j][1])
                if distance < best[0]:
                    best = (distance, ((positions[i][0] + positions[j][0]) / 2, (positions[i][1] + positions[j][1]) / 2))
        return best[1]
    return positions[0]


def draw_paths(draw, box, replay, data, sampled=False):
    left, top, side = box
    paths = replay["positions"]
    agents = len(paths[0])
    for agent in range(agents):
        points = [project(p[agent][0], p[agent][1], left, top, side) for p in paths]
        color = COLORS[agent % len(COLORS)]
        for a, b in zip(points[:-1], points[1:]):
            if sampled:
                dashed_segment(draw, a, b, color, width=3, dash=8, gap=5)
            else:
                draw.line((a[0], a[1], b[0], b[1]), fill=color, width=3)
        sx, sy = points[0]
        ex, ey = points[-1]
        draw.ellipse((sx - 6, sy - 6, sx + 6, sy + 6), fill=(250, 251, 253), outline=color, width=2)
        if sampled:
            draw.polygon(((ex, ey - 8), (ex - 7, ey + 6), (ex + 7, ey + 6)), fill=color, outline=INK)
        else:
            draw.rectangle((ex - 5, ey - 5, ex + 5, ey + 5), fill=color, outline=INK)
        if agent < 4:
            draw.text((sx + 7, sy + 6), f"U{agent + 1}", font=TINY, fill=color)

    if sampled:
        point = collision_position(replay, data)
        if point is not None:
            px, py = project(point[0], point[1], left, top, side)
            draw_star(draw, px, py)


def outcome_name(collision):
    if not collision["any"]:
        return "no collision"
    types = [name for key, name in (("obstacle", "obstacle"), ("inter_uav", "UAV-UAV"), ("boundary", "boundary")) if collision[key]]
    return "+".join(types) or "collision"


def mode_description(replay, key):
    stats = replay[key]
    action = stats["mode_action"]
    suffix = " (zero translation)" if key == "movement_action_stats" and action == 12 else ""
    return f"mode {action}{suffix}: {100 * stats['mode_share']:.0f}%; {stats['unique']}/25 classes"


def main():
    data = json.loads(DATA_PATH.read_text(encoding="utf8"))
    width, height = 2200, 1950
    image = Image.new("RGB", (width, height), (250, 251, 253))
    draw = ImageDraw.Draw(image)
    draw.text((55, 30), "MATE-4v8-9: policy behavior across trial settings", font=TITLE, fill=INK)
    draw.text((58, 76), "Same seeded scene (2026) | solid = deterministic argmax | dashed = sampled training policy | units: simulation units",
              font=BODY, fill=MUTED)

    cell_w, cell_h = 1040, 905
    origins = [(35, 125), (1125, 125), (35, 1080), (1125, 1080)]
    map_side = 700
    for index, (record, (px, py)) in enumerate(zip(data, origins)):
        draw.text((px + 8, py), record["name"], font=PANEL_TITLE, fill=INK)
        best_iter = record.get("best_eval_iteration")
        best_return = record.get("best_eval_return_24")
        best_coll = record.get("best_eval_collision_rate_24")
        eval_line = "best 24-episode eval: "
        if best_return is not None:
            eval_line += f"return {best_return:.0f}, collision {100 * best_coll:.0f}% (iter {best_iter})"
        else:
            eval_line += "not available"
        draw.text((px + 8, py + 31), eval_line, font=SMALL, fill=MUTED)

        map_left, map_top = px + 55, py + 73
        box = (map_left, map_top, map_side)
        draw_arena(draw, box, record)
        draw_paths(draw, box, record["argmax_episode"], record, sampled=False)
        draw_paths(draw, box, record["sampled_episode"], record, sampled=True)
        draw.text((map_left + map_side / 2 - 44, map_top + map_side + 27), "x (simulation units)", font=SMALL, fill=INK)
        draw.text((map_left - 48, map_top + map_side / 2 - 38), "y", font=SMALL, fill=INK)

        info_x, info_y = px + 785, py + 110
        greedy = record["argmax_episode"]
        sampled = record["sampled_episode"]
        lines = [
            "ARGMAX REPLAY",
            f"{greedy['steps']} steps; return {greedy['return']:.0f}",
            f"Outcome: {outcome_name(greedy['collision'])}",
            f"Move: {mode_description(greedy, 'movement_action_stats')}",
            f"Pan/zoom: {greedy['pan_zoom_action_stats']['unique']}/25 classes",
            f"Mean entropy: {greedy['mean_entropy_pan_zoom']:.2f} / {greedy['mean_entropy_movement']:.2f}",
            "",
            "SAMPLED REPLAY",
            f"{sampled['steps']} steps; return {sampled['return']:.0f}",
            f"Outcome: {outcome_name(sampled['collision'])}",
            f"Move: {mode_description(sampled, 'movement_action_stats')}",
            f"Pan/zoom: {sampled['pan_zoom_action_stats']['unique']}/25 classes",
            f"Mean entropy: {sampled['mean_entropy_pan_zoom']:.2f} / {sampled['mean_entropy_movement']:.2f}",
        ]
        y = info_y
        for line in lines:
            if line in ("ARGMAX REPLAY", "SAMPLED REPLAY"):
                draw.text((info_x, y), line, font=font(15, True), fill=INK)
                y += 27
            elif line:
                draw.text((info_x, y), line, font=TINY, fill=MUTED)
                y += 24
            else:
                y += 13

    # Compact legend at the bottom.
    ly = 1900
    draw.line((70, ly, 115, ly), fill=INK, width=3)
    draw.text((123, ly - 9), "argmax path", font=SMALL, fill=INK)
    dashed_segment(draw, (260, ly), (305, ly), INK, width=3, dash=8, gap=5)
    draw.text((315, ly - 9), "sampled path", font=SMALL, fill=INK)
    draw.ellipse((470, ly - 6, 482, ly + 6), fill=(250, 251, 253), outline=INK, width=2)
    draw.text((490, ly - 9), "start", font=SMALL, fill=INK)
    draw.rectangle((580, ly - 5, 590, ly + 5), fill=INK)
    draw.text((600, ly - 9), "argmax end", font=SMALL, fill=INK)
    draw.polygon(((725, ly - 7), (718, ly + 6), (732, ly + 6)), fill=INK)
    draw.text((740, ly - 9), "sampled end", font=SMALL, fill=INK)
    draw_star(draw, 887, ly, radius=9)
    draw.text((902, ly - 9), "collision", font=SMALL, fill=INK)
    draw.text((1085, ly - 9), "UAV colors: 1 blue, 2 green, 3 purple, 4 orange; dashed rings include UAV radius 40.", font=SMALL, fill=MUTED)

    image.save(OUT_PATH)

    # Animate the slow-entropy configuration's sampled rollout as a closer look.
    record = next(r for r in data if "slow entropy" in r["name"])
    replay = record["sampled_episode"]
    frames = []
    step_count = replay["steps"]
    for upto in list(range(0, step_count, 2)) + [step_count]:
        frame = Image.new("RGB", (920, 860), (250, 251, 253))
        fd = ImageDraw.Draw(frame)
        fd.text((38, 24), "Sampled rollout | LR 3e-4, 3 PPO epochs", font=PANEL_TITLE, fill=INK)
        fd.text((40, 56), f"Step {upto}/{step_count} | fixed scene seed 2026", font=BODY, fill=MUTED)
        side = 760
        left, top = 110, 90
        draw_arena(fd, (left, top, side), record)
        agents = len(replay["positions"][0])
        for agent in range(agents):
            pts = [project(p[agent][0], p[agent][1], left, top, side) for p in replay["positions"][:upto + 1]]
            color = COLORS[agent % len(COLORS)]
            if len(pts) > 1:
                fd.line(pts, fill=color, width=4, joint="curve")
            sx, sy = pts[0]
            ex, ey = pts[-1]
            fd.ellipse((sx - 6, sy - 6, sx + 6, sy + 6), fill=(250, 251, 253), outline=color, width=2)
            fd.ellipse((ex - 6, ey - 6, ex + 6, ey + 6), fill=color, outline=INK, width=1)
            if upto == step_count:
                fd.text((ex + 5, ey + 3), f"U{agent + 1}", font=TINY, fill=color)
        if upto == step_count and replay["collision"]["any"]:
            p = collision_position(replay, record)
            if p is not None:
                x, y = project(p[0], p[1], left, top, side)
                draw_star(fd, x, y, radius=13)
        frames.append(frame)
    durations = [120] * len(frames)
    if frames:
        durations[-1] = 1400
        frames[0].save(GIF_PATH, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(OUT_PATH)
    print(GIF_PATH)


if __name__ == "__main__":
    main()

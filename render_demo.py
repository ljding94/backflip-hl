"""CPU-only side view of MuJoCo capsules, drawn directly from simulated poses."""
import runpy
import subprocess
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
from imageio_ffmpeg import get_ffmpeg_exe
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from eval_policy import episode

INK = "#101929"
WHITE = "#f4f6ff"
MINT = "#51e4bc"
FPS = 30


FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "DejaVuSans-Bold.ttf",
    "LiberationSans-Bold.ttf",
    "arialbd.ttf",
)


def load_font(size):
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def label(draw, x, y, text, size, color=WHITE):
    draw.text((x, y), text, font=load_font(size), fill=color, anchor="mm")


def replay(env, number):
    path = Path(f"rounds/r{number:02}/policy.py")
    poses = []
    model = env.unwrapped.model
    view = mujoco.MjData(model)

    def capture(data, step):
        view.qpos[:] = data.qpos
        mujoco.mj_forward(model, view)
        ends = view.geom_xmat[:, (2, 8)] * model.geom_size[:, 1:2]
        centers = view.geom_xpos[:, (0, 2)]
        poses.append((data.qpos[0], centers - ends, centers + ends))

    row = episode(env, runpy.run_path(str(path))["policy"], 3000, capture)
    loc = sum(bool(line.split("#")[0].strip()) for line in path.read_text().splitlines())
    return poses, row, loc


def scene(pose, radii, accent):
    x, start, end = pose
    x -= 0.24  # Leave space for the trailing foot during a forward fall.
    panel = Image.new("RGB", (1240, 1200), "#19263a")
    draw = ImageDraw.Draw(panel)
    floor = 1080
    scale = 630
    for i in range(-4, 5):
        col = round(620 + (int(x * 2) / 2 + i / 2 - x) * scale)
        draw.line((col, 0, col, floor), "#24334a", 2)
        draw.line((col, floor, col, floor + 32), "#748599", 5)
    draw.line((0, floor, 1240, floor), "#748599", 5)
    for i in (5, 6, 7, 2, 3, 4, 1):
        color = "#899fc1" if i >= 5 else WHITE if i == 1 else accent
        radius = round(scale * radii[i])
        points = [(round(620 + (a-x)*scale), round(floor-b*scale))
                  for a, b in (start[i], end[i])]
        draw.line(points, color, 2 * radius)
        for px, py in points:
            draw.ellipse((px-radius, py-radius, px+radius, py+radius), color)
        if i != 1:
            draw.circle(points[0], 10, INK)
    return panel.resize((620, 600), Image.Resampling.LANCZOS)


def main():
    stages = [(0, "Random", "#ff8873"), (4, "Early wobble", "#ffca68"),
              (12, "Pure Python", MINT)]
    base = Image.new("RGB", (1920, 1080), INK)
    draw = ImageDraw.Draw(base)
    label(draw, 960, 68, "WALKER 2D    /    HEURISTIC LEARNING", 56)
    clips = []
    with gym.make("Walker2d-v5") as env:
        radii = env.unwrapped.model.geom_size[:, 0].copy()
        for index, (number, title, color) in enumerate(stages):
            poses, row, loc = replay(env, number)
            clips.append(poses)
            cx = 328 + index * 632
            label(draw, cx, 171, f"Round {number}  ·  {title}", 45, color)
            duration = row["steps"] * env.unwrapped.dt
            rate = min(1, duration / 2)
            label(draw, cx, 927, f"{duration:.2f} s   ·   {rate:.2f}× playback", 30, "#adbed6")
            label(draw, cx, 864, f"Score {row['return']:,.1f}  ·  {loc} LOC", 43)
    label(draw, 960, 1010, "UNSEEN SEED 3000     /     CPU ONLY     /     ZERO NEURAL NETS", 39, MINT)
    path = Path("artifacts/walker_hl_demo.mp4")
    path.parent.mkdir(exist_ok=True)
    preview = path.with_name("walker_hl_preview.gif")
    filters = ("scale=960:540:flags=lanczos,split[a][b];"
               "[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=none")
    with subprocess.Popen([
        get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", "15", "-i", "-",
        "-filter_complex", filters, "-loop", "0", str(preview),
    ], stdin=subprocess.PIPE) as gif, imageio.get_writer(path, fps=FPS, codec="libx264", quality=9,
                            macro_block_size=1, ffmpeg_params=["-threads", "4"]) as writer:
        for frame in range(9 * FPS):
            for index, poses in enumerate(clips):
                # Slow short falls to at least two seconds, then hold the last pose.
                length = max(2, (len(poses)-1) * .008)
                if frame <= np.ceil(length * FPS):
                    pos = round(min(1, frame / (FPS * length)) * (len(poses)-1))
                    base.paste(scene(poses[pos], radii, stages[index][2]), (18+632*index, 220))
            writer.append_data(np.asarray(base))
            if frame % 2 == 0:
                gif.stdin.write(base.tobytes())
    if gif.returncode:
        raise RuntimeError("FFmpeg failed to encode the preview")


if __name__ == "__main__":
    main()

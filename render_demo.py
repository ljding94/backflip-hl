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

from eval_backflip import episode, POLICIES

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


def replay(env, name):
    poses = []
    model = env.unwrapped.model
    view = mujoco.MjData(model)

    def capture(data, clean):
        view.qpos[:] = data.qpos
        mujoco.mj_forward(model, view)
        ends = view.geom_xmat[:, (2, 8)] * model.geom_size[:, 1:2]
        centers = view.geom_xpos[:, (0, 2)]
        poses.append((centers-ends, centers+ends, clean))

    row = episode(env, runpy.run_path(POLICIES[name])["policy"], 1000, capture)
    return poses, row["crash_step"]


def scene(pose, radii, accent):
    a, b, _ = pose
    panel = Image.new("RGB", (1200, 1220), "#19263b")
    draw = ImageDraw.Draw(panel)
    edges = np.r_[a[1:, 0], b[1:, 0]]
    origin = 600 - 310 * (min(edges)+max(edges))
    draw.rectangle((0, 1100, 1200, 1220), fill="#24334a")
    for x in range(round(origin)%155, 1200, 155):
        draw.line((x, 1100, x, 1135), "#60728d", 5)
    draw.line((0, 1100, 1200, 1100), "#8fa4ba", 6)
    for i in (4, 3, 2, 1):
        points = [(round(origin+620*x), round(1100-620*z)) for x,z in (a[i], b[i])]
        for extra, color in [(5, INK), (0, WHITE if i in (2,3) else accent)]:
            radius = round(radii[i]*620)+extra
            draw.line(points, color, 2*radius)
            for point in points:
                draw.circle(point, radius, color)
        if i in (2,3):
            for point in points:
                draw.circle(point, 10, INK)
    return panel.resize((600, 610), Image.Resampling.LANCZOS)


def main():
    stages = [("r00", "Round 0 · Random", "#ff907a"),
              ("r01", "Round 1 · Low flip", "#ffc96b"),
              ("golf", "Final · 223B Pure Python", MINT)]
    base = Image.new("RGB", (1920, 1080), INK)
    draw = ImageDraw.Draw(base)
    label(draw, 960, 72, "BACKFLIP    /    HOPPER-v5", 68)
    clips = []
    with gym.make("Hopper-v5", terminate_when_unhealthy=False) as env:
        radii = env.unwrapped.model.geom_size[:, 0].copy()
        for i, (name, title, accent) in enumerate(stages):
            clips.append(replay(env, name))
            label(draw, 330+i*630, 176, title, 43, accent)
    label(draw, 960, 1014, "BLIND SEED 1000     /     STOCK PHYSICS     /     ZERO NEURAL NETS", 35)
    path = Path("artifacts/backflip_hl_demo.mp4")
    path.parent.mkdir(exist_ok=True)
    preview = path.with_name("backflip_hl_preview.gif")
    filters = ("scale=960:540:flags=lanczos,split[a][b];"
               "[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=none")
    with subprocess.Popen([
        get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", "15", "-i", "-",
        "-filter_complex", filters, "-loop", "0", str(preview),
    ], stdin=subprocess.PIPE) as gif, imageio.get_writer(path, fps=FPS, codec="libx264", quality=9,
                            macro_block_size=1, ffmpeg_params=["-threads", "4"]) as writer:
        for frame in range(8 * FPS):
            step = round(frame * 125 / FPS)
            for i, (poses, crash) in enumerate(clips):
                name, _, color = stages[i]
                cx = 330+i*630
                base.paste(scene(poses[step], radii, color), (cx-300, 230))
                draw.rounded_rectangle((cx-300, 858, cx+300, 944), 24, "#19263b")
                status = "Crash" if crash and step >= crash else "Live"
                size = Path(POLICIES[name]).stat().st_size
                label(draw, cx, 901, f"{status}   ·   Flips {poses[step][2]}   ·   {size} B", 37, color)
            writer.append_data(np.asarray(base))
            if frame % 2 == 0:
                gif.stdin.write(base.tobytes())
    if gif.returncode or preview.stat().st_size >= 2500000:
        raise RuntimeError("Check preview encoding or size")


if __name__ == "__main__":
    main()

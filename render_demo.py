"""3D MuJoCo studio renderer driven directly by stock Hopper-v5 trajectories."""
import math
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

FPS = 60
GIF_STRIDE = 5  # 12 fps inline GitHub preview (<2.5 MB)
DURATION_SEC = 8

FONT_BOLD = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "DejaVuSans-Bold.ttf",
    "LiberationSans-Bold.ttf",
    "arialbd.ttf",
)
FONT_MONO = (
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    "DejaVuSansMono-Bold.ttf",
)

_FONT_CACHE = {}


def load_font(size, kind="bold"):
    key = (size, kind)
    if key not in _FONT_CACHE:
        cands = FONT_MONO if kind == "mono" else FONT_BOLD
        font = None
        for path in cands:
            try:
                font = ImageFont.truetype(path, size)
                break
            except OSError:
                continue
        _FONT_CACHE[key] = font or ImageFont.load_default(size=size)
    return _FONT_CACHE[key]


def build_visual_xml(accent_rgb, glow_rgb):
    """Visual-only 3D robotic model sharing the exact Hopper-v5 kinematic tree."""
    ar, ag, ab = accent_rgb
    gr, gg, gb = glow_rgb
    ticks = "".join(
        f'<geom type="box" pos="{x:.2f} 0.0 0.0008" size="0.005 0.26 0.0008" material="runway_tick"/>'
        for x in np.arange(-2.5, 4.5, 0.5)
    )
    return f"""
<mujoco model="hopper_studio_3d">
  <compiler angle="degree" inertiafromgeom="true"/>
  <option integrator="RK4" timestep="0.002"/>
  <visual>
    <global offwidth="1920" offheight="1080" fovy="38"/>
    <quality shadowsize="4096" offsamples="4"/>
    <map znear="0.02" zfar="40" fogstart="3.8" fogend="10.5" shadowclip="2.4"/>
    <rgba fog="0.044 0.064 0.106 1" haze="0.044 0.064 0.106 1"/>
    <headlight ambient="0.24 0.27 0.34" diffuse="0.30 0.33 0.40" specular="0.14 0.16 0.20"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.044 0.064 0.106" rgb2="0.044 0.064 0.106" width="128" height="128"/>
    <texture name="grid_tex" type="2d" builtin="checker"
             rgb1="0.072 0.094 0.142" rgb2="0.076 0.099 0.150"
             width="256" height="256" mark="edge" markrgb="0.110 0.145 0.215"/>
    <material name="studio_floor" texture="grid_tex" texrepeat="12 12" texuniform="true"
              reflectance="0.26" shininess="0.72" specular="0.45"/>

    <material name="dark_carbon" rgba="0.10 0.12 0.17 1" specular="0.45" shininess="0.45" reflectance="0.08"/>
    <material name="gunmetal" rgba="0.24 0.28 0.36 1" specular="0.72" shininess="0.72" reflectance="0.16"/>
    <material name="titanium" rgba="0.74 0.79 0.87 1" specular="0.92" shininess="0.88" reflectance="0.24"/>
    <material name="pearl_armor" rgba="0.87 0.91 0.96 1" specular="0.74" shininess="0.74" reflectance="0.12"/>
    <material name="chrome" rgba="0.88 0.92 0.98 1" specular="1.0" shininess="0.98" reflectance="0.40"/>
    <material name="rubber" rgba="0.07 0.08 0.11 1" specular="0.12" shininess="0.12"/>
    <material name="accent_shell" rgba="{ar:.3f} {ag:.3f} {ab:.3f} 1" specular="0.85" shininess="0.85" reflectance="0.18"/>
    <material name="accent_glow" rgba="{gr:.3f} {gg:.3f} {gb:.3f} 1" emission="0.95" specular="0.4" shininess="0.7"/>
    <material name="runway_rail" rgba="0.22 0.32 0.46 0.65" emission="0.16"/>
    <material name="runway_tick" rgba="0.26 0.37 0.52 0.55" emission="0.12"/>
  </asset>

  <worldbody>
    <light name="key_spot" pos="0.3 -1.2 4.2" dir="-0.08 0.28 -1.0" directional="false"
           diffuse="0.92 0.95 1.0" specular="0.80 0.84 0.92" cutoff="32" exponent="1.5" castshadow="true"/>
    <light name="rim" pos="0.5 3.6 2.4" dir="0.0 -0.85 -0.45" directional="true"
           diffuse="{0.26+0.34*ar:.2f} {0.32+0.34*ag:.2f} {0.44+0.30*ab:.2f}" specular="0.88 0.92 1.0" castshadow="false"/>
    <light name="fill" pos="-2.8 -2.5 1.8" dir="0.65 0.55 -0.35" directional="true"
           diffuse="0.26 0.30 0.38" specular="0.16 0.20 0.26" castshadow="false"/>

    <geom name="floor" type="plane" pos="0 0 0" size="30 30 0.1" material="studio_floor"/>
    <geom type="box" pos="0.5 0.26 0.0008" size="12 0.005 0.0008" material="runway_rail"/>
    <geom type="box" pos="0.5 -0.26 0.0008" size="12 0.005 0.0008" material="runway_rail"/>
    {ticks}

    <body name="torso" pos="0 0 1.25">
      <joint armature="0" axis="1 0 0" damping="0" limited="false" name="rootx" pos="0 0 -1.25" stiffness="0" type="slide"/>
      <joint armature="0" axis="0 0 1" damping="0" limited="false" name="rootz" pos="0 0 -1.25" ref="1.25" stiffness="0" type="slide"/>
      <joint armature="0" axis="0 1 0" damping="0" limited="false" name="rooty" pos="0 0 0" stiffness="0" type="hinge"/>

      <geom type="capsule" fromto="0 0 -0.17 0 0 0.15" size="0.044" material="dark_carbon"/>
      <geom type="box" pos="0.006 0 0.045" size="0.044 0.052 0.118" material="gunmetal"/>
      <geom type="box" pos="0.036 0 0.055" size="0.018 0.046 0.102" material="pearl_armor"/>
      <geom type="box" pos="-0.032 0 0.040" size="0.018 0.044 0.112" material="accent_shell"/>
      <geom type="box" pos="0.005 0.054 0.055" size="0.012 0.004 0.082" material="accent_glow"/>
      <geom type="box" pos="0.005 -0.054 0.055" size="0.012 0.004 0.082" material="accent_glow"/>

      <geom type="capsule" fromto="-0.018 0 0.185 0.022 0 0.185" size="0.044" material="pearl_armor"/>
      <geom type="box" pos="0.045 0 0.182" size="0.014 0.036 0.015" material="dark_carbon"/>
      <geom type="box" pos="0.054 0 0.182" size="0.007 0.032 0.010" material="accent_glow"/>

      <geom type="cylinder" pos="-0.024 0.064 0.075" euler="90 0 0" size="0.030 0.018" material="titanium"/>
      <geom type="cylinder" pos="-0.024 -0.064 0.075" euler="90 0 0" size="0.030 0.018" material="titanium"/>
      <geom type="cylinder" pos="-0.024 0.082 0.075" euler="90 0 0" size="0.020 0.005" material="dark_carbon"/>
      <geom type="cylinder" pos="-0.024 -0.082 0.075" euler="90 0 0" size="0.020 0.005" material="dark_carbon"/>
      <geom type="cylinder" pos="-0.024 0.086 0.075" euler="90 0 0" size="0.011 0.004" material="accent_glow"/>
      <geom type="cylinder" pos="-0.024 -0.086 0.075" euler="90 0 0" size="0.011 0.004" material="accent_glow"/>

      <geom type="cylinder" pos="0 0 -0.20" euler="90 0 0" size="0.055 0.066" material="titanium"/>
      <geom type="cylinder" pos="0 0 -0.20" euler="90 0 0" size="0.038 0.072" material="dark_carbon"/>
      <geom type="cylinder" pos="0 0 -0.20" euler="90 0 0" size="0.018 0.076" material="accent_glow"/>

      <body name="thigh" pos="0 0 -0.19999999999999996">
        <joint axis="0 -1 0" name="thigh_joint" pos="0 0 0" range="-150 0" type="hinge"/>
        <geom type="capsule" fromto="0 0.036 -0.03 0 0.036 -0.42" size="0.017" material="pearl_armor"/>
        <geom type="capsule" fromto="0 -0.036 -0.03 0 -0.036 -0.42" size="0.017" material="pearl_armor"/>
        <geom type="capsule" fromto="-0.020 0 -0.04 -0.020 0 -0.41" size="0.014" material="chrome"/>
        <geom type="box" pos="0.010 0 -0.225" size="0.034 0.044 0.135" material="gunmetal"/>
        <geom type="box" pos="0.038 0 -0.225" size="0.010 0.032 0.110" material="accent_shell"/>

        <body name="leg" pos="0 0 -0.70000000000000007">
          <joint axis="0 -1 0" name="leg_joint" pos="0 0 0.25" range="-150 0" type="hinge"/>
          <geom type="cylinder" pos="0 0 0.25" euler="90 0 0" size="0.048 0.060" material="titanium"/>
          <geom type="cylinder" pos="0 0 0.25" euler="90 0 0" size="0.031 0.066" material="dark_carbon"/>
          <geom type="cylinder" pos="0 0 0.25" euler="90 0 0" size="0.014 0.070" material="accent_glow"/>

          <geom type="capsule" fromto="0 0.028 0.22 0 0.028 -0.22" size="0.014" material="titanium"/>
          <geom type="capsule" fromto="0 -0.028 0.22 0 -0.028 -0.22" size="0.014" material="titanium"/>
          <geom type="capsule" fromto="0.015 0 0.20 0.015 0 -0.21" size="0.013" material="chrome"/>
          <geom type="box" pos="-0.010 0 0.02" size="0.026 0.036 0.138" material="gunmetal"/>
          <geom type="box" pos="-0.030 0 0.03" size="0.009 0.028 0.105" material="accent_shell"/>

          <body name="foot" pos="0.13 0 -0.35">
            <joint axis="0 -1 0" name="foot_joint" pos="-0.13 0 0.1" range="-45 45" type="hinge"/>
            <geom type="cylinder" pos="-0.13 0 0.10" euler="90 0 0" size="0.040 0.055" material="titanium"/>
            <geom type="cylinder" pos="-0.13 0 0.10" euler="90 0 0" size="0.024 0.060" material="dark_carbon"/>
            <geom type="cylinder" pos="-0.13 0 0.10" euler="90 0 0" size="0.012 0.063" material="accent_glow"/>

            <geom type="capsule" fromto="-0.24 0.026 0.068 0.11 0.026 0.068" size="0.028" material="rubber"/>
            <geom type="capsule" fromto="-0.24 -0.026 0.068 0.11 -0.026 0.068" size="0.028" material="rubber"/>
            <geom type="box" pos="-0.065 0 0.098" size="0.175 0.044 0.032" material="gunmetal"/>
            <geom type="box" pos="-0.055 0 0.124" size="0.145 0.036 0.016" material="accent_shell"/>
            <geom type="capsule" fromto="-0.22 0.046 0.098 0.09 0.046 0.098" size="0.007" material="accent_glow"/>
            <geom type="capsule" fromto="-0.22 -0.046 0.098 0.09 -0.046 0.098" size="0.007" material="accent_glow"/>
            <geom type="capsule" fromto="0.11 -0.034 0.088 0.11 0.034 0.088" size="0.025" material="titanium"/>
            <geom type="capsule" fromto="-0.24 -0.034 0.088 -0.24 0.034 0.088" size="0.023" material="titanium"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def add_glow_seg(scene, p1, p2, radius, rgba):
    if scene.ngeom >= scene.maxgeom or np.linalg.norm(p2 - p1) < 1e-5:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g, mujoco.mjtGeom.mjGEOM_CYLINDER, np.zeros(3),
        np.zeros(3), np.eye(3).flatten(), np.array(rgba, dtype=np.float32)
    )
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CYLINDER, radius, p1, p2)
    g.emission = 0.92
    g.specular = 0.12
    g.castshadow = 0
    scene.ngeom += 1


def add_ring(scene, cx, radius, thickness, rgba, segments=40):
    pts = [
        np.array([cx + radius * math.cos(2 * math.pi * i / segments),
                  radius * math.sin(2 * math.pi * i / segments), 0.005])
        for i in range(segments + 1)
    ]
    for a, b in zip(pts, pts[1:]):
        add_glow_seg(scene, a, b, thickness, rgba)


def replay(env, name):
    qpos, cleans = [], []

    def capture(data, clean):
        qpos.append(data.qpos.copy())
        cleans.append(clean)

    row = episode(env, runpy.run_path(POLICIES[name])["policy"], 1000, capture)
    flip_steps = [t for t in range(1, len(cleans)) if cleans[t] > cleans[t - 1]]
    landings = [max(0, t - 62) for t in flip_steps]
    return dict(
        qpos=qpos,
        cleans=cleans,
        crash=row["crash_step"],
        crash_geom=row["crash_geom"],
        flip_steps=flip_steps,
        landings=landings,
        size=Path(POLICIES[name]).stat().st_size,
    )


def round_mask(w, h, radius):
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w - 1, h - 1), radius, fill=255)
    return mask


def draw_glass_rect(canvas, box, radius, fill_rgba, outline_rgba=None, width=2):
    x0, y0, x1, y1 = box
    patch = Image.new("RGBA", (x1 - x0 + 1, y1 - y0 + 1), (0, 0, 0, 0))
    pd = ImageDraw.Draw(patch)
    pd.rounded_rectangle(
        (0, 0, x1 - x0, y1 - y0), radius,
        fill=fill_rgba, outline=outline_rgba, width=width if outline_rgba else 0
    )
    region = canvas.crop((x0, y0, x1 + 1, y1 + 1))
    canvas.paste(Image.alpha_composite(region, patch), (x0, y0))


def build_static_backdrop():
    base = Image.new("RGBA", (1920, 1080), (10, 15, 25, 255))
    draw = ImageDraw.Draw(base)
    draw.text((40, 48), "BACKFLIP", font=load_font(44), fill=(244, 247, 255, 255), anchor="lm")
    draw.text((285, 48), "//", font=load_font(40), fill=(64, 240, 196, 255), anchor="lm")
    draw.text((332, 48), "HOPPER-v5", font=load_font(44), fill=(182, 198, 224, 255), anchor="lm")

    pills = [
        ("223 B PURE PYTHON", (64, 240, 196, 255)),
        ("ZERO NEURAL NETS", (210, 222, 242, 255)),
        ("BLIND SEED 1000", (210, 222, 242, 255)),
    ]
    px = 1880
    for text, col in reversed(pills):
        font = load_font(22)
        pw = int(draw.textlength(text, font=font) + 36)
        draw_glass_rect(base, (px - pw, 25, px, 71), 16, (22, 33, 52, 235), (52, 74, 108, 185))
        draw = ImageDraw.Draw(base)
        draw.text((px - pw / 2, 48), text, font=font, fill=col, anchor="mm")
        px -= pw + 14

    draw.text(
        (960, 1018),
        "STOCK MUJOCO HOPPER-v5 PHYSICS (terminate_when_unhealthy=False)   ·   100/100 BLIND HOLDOUT   ·   3.00 CLEAN FLIPS",
        font=load_font(22), fill=(144, 166, 198, 255), anchor="mm",
    )
    return base


def main():
    with gym.make("Hopper-v5", terminate_when_unhealthy=False) as env:
        clips = {name: replay(env, name) for name in ("r00", "r01", "golf")}

    specs = {
        "r00":  ((0.92, 0.38, 0.32), (1.00, 0.48, 0.40), (540, 412), False),
        "r01":  ((0.95, 0.68, 0.24), (1.00, 0.78, 0.35), (540, 412), True),
        "golf": ((0.16, 0.84, 0.66), (0.30, 0.98, 0.78), (1284, 848), True),
    }

    models, datas, renderers, head_trails, masks = {}, {}, {}, {}, {}
    for k, (ac, gl, (w, h), _) in specs.items():
        m = mujoco.MjModel.from_xml_string(build_visual_xml(ac, gl))
        d = mujoco.MjData(m)
        models[k], datas[k] = m, d
        r = mujoco.Renderer(m, height=h, width=w)
        mujoco.mj_forward(m, d)
        r.update_scene(d)
        r.render()  # prime OpenGL offscreen buffer for deterministic first frame
        renderers[k] = r
        masks[k] = round_mask(w, h, 24 if k == "golf" else 22)
        pts = []
        for q in clips[k]["qpos"]:
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            pts.append(d.xpos[1] + d.xmat[1].reshape(3, 3) @ np.array([0.0, 0.0, 0.20]))
        head_trails[k] = pts

    static_bg = build_static_backdrop()
    path = Path("artifacts/backflip_hl_demo.mp4")
    path.parent.mkdir(exist_ok=True)
    preview = path.with_name("backflip_hl_preview.gif")

    gif_filters = (
        "scale=704:396:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=52:stats_mode=full[p];"
        "[b][p]paletteuse=dither=none:diff_mode=rectangle"
    )

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    left_cfgs = [
        ("r00", (40, 96), "ROUND 0 · RANDOM", (255, 118, 102), (1.0, 0.44, 0.36), False),
        ("r01", (40, 532), "ROUND 1 · LOW FLIP", (255, 192, 82), (1.0, 0.76, 0.30), True),
    ]

    total_frames = DURATION_SEC * FPS
    try:
        with subprocess.Popen(
            [
                get_ffmpeg_exe(), "-loglevel", "error", "-y", "-threads", "1", "-f", "rawvideo",
                "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", str(FPS // GIF_STRIDE),
                "-i", "-", "-filter_complex", gif_filters, "-loop", "0", str(preview),
            ],
            stdin=subprocess.PIPE,
        ) as gif, imageio.get_writer(
            path, fps=FPS, codec="libx264", quality=None,
            macro_block_size=1, ffmpeg_params=["-crf", "20", "-preset", "medium", "-threads", "1"],
        ) as writer:
            for frame in range(total_frames):
                step = min(1000, round(frame * 1000 / (total_frames - 1)))
                canvas = static_bg.copy()

                # Left 3D comparison cards
                for k, (vx, vy), title, ui_col, trail_rgb, show_bar in left_cfgs:
                    m, d, r = models[k], datas[k], renderers[k]
                    clip = clips[k]
                    q = clip["qpos"][step]
                    m.light_pos[0, 0] = float(q[0]) + 0.30
                    d.qpos[:] = q
                    mujoco.mj_forward(m, d)
                    cam.lookat[:] = [float(q[0]), 0.0, 0.72]
                    cam.distance = 3.08
                    cam.elevation = -13.0
                    cam.azimuth = 76.0
                    r.update_scene(d, camera=cam)

                    if show_bar:
                        add_glow_seg(
                            r.scene,
                            np.array([float(q[0]) - 2.2, 0.65, 1.35]),
                            np.array([float(q[0]) + 2.2, 0.65, 1.35]),
                            0.0038, (*trail_rgb, 0.36),
                        )

                    tlen = 26
                    s0 = max(0, step - tlen)
                    for i in range(s0, step):
                        frac = (i - s0 + 1) / tlen
                        add_glow_seg(
                            r.scene, head_trails[k][i], head_trails[k][i + 1],
                            0.003 + 0.0085 * (frac ** 1.6),
                            (*trail_rgb, 0.06 + 0.56 * (frac ** 2)),
                        )

                    crash = clip["crash"]
                    if crash and 0 <= step - crash < 50:
                        age = (step - crash) / 50.0
                        cx = float(clip["qpos"][crash][0])
                        add_ring(
                            r.scene, cx, 0.14 + 0.50 * age,
                            0.007 * (1 - 0.5 * age), (1.0, 0.25, 0.22, 0.86 * (1 - age)),
                        )

                    vp = Image.fromarray(r.render()).convert("RGBA")
                    canvas.paste(vp, (vx, vy), masks[k])
                    draw = ImageDraw.Draw(canvas)
                    crashed = bool(crash and step >= crash)
                    border_col = (212, 74, 70, 215) if crashed else (48, 68, 102, 220)
                    draw.rounded_rectangle(
                        (vx, vy, vx + vp.width - 1, vy + vp.height - 1),
                        22, outline=border_col, width=2,
                    )

                    draw_glass_rect(canvas, (vx + 14, vy + 14, vx + 318, vy + 52), 12, (10, 16, 28, 200), (*ui_col, 95))
                    draw = ImageDraw.Draw(canvas)
                    draw.text((vx + 28, vy + 33), title, font=load_font(20), fill=(*ui_col, 255), anchor="lm")

                    crash_tag = "CRASH · LEG SCRAPE" if clip["crash_geom"] == 3 else "CRASH · TORSO HIT"
                    status_txt = crash_tag if crashed else "LIVE"
                    st_col = (255, 98, 92, 255) if crashed else (*ui_col, 255)
                    draw_glass_rect(canvas, (vx + 14, vy + vp.height - 52, vx + vp.width - 14, vy + vp.height - 14), 12, (10, 16, 28, 205))
                    draw = ImageDraw.Draw(canvas)
                    draw.text((vx + 28, vy + vp.height - 33), status_txt, font=load_font(19), fill=st_col, anchor="lm")
                    draw.text(
                        (vx + vp.width - 28, vy + vp.height - 33),
                        f"FLIPS 0  ·  {clip['size']} B",
                        font=load_font(19), fill=(185, 198, 220, 255), anchor="rm",
                    )

                # Right 3D Hero Stage (223B Golf)
                k = "golf"
                vx, vy = 596, 96
                m, d, r = models[k], datas[k], renderers[k]
                clip = clips[k]
                q = clip["qpos"][step]
                m.light_pos[0, 0] = float(q[0]) + 0.35
                d.qpos[:] = q
                mujoco.mj_forward(m, d)
                cam.lookat[:] = [float(q[0]) + 0.04, 0.0, 0.78]
                cam.distance = 3.04
                cam.elevation = -12.0
                cam.azimuth = 80.0 + 18.0 * (step / 1000.0)
                r.update_scene(d, camera=cam)

                # Shadow-free holographic 1.35 m flip clearance line
                add_glow_seg(
                    r.scene,
                    np.array([float(q[0]) - 2.6, 0.65, 1.35]),
                    np.array([float(q[0]) + 2.6, 0.65, 1.35]),
                    0.0038, (0.30, 0.98, 0.78, 0.38),
                )

                # Smooth shadow-free 3D neon backflip ribbon
                tlen = 44
                s0 = max(0, step - tlen)
                for i in range(s0, step):
                    frac = (i - s0 + 1) / tlen
                    add_glow_seg(
                        r.scene, head_trails[k][i], head_trails[k][i + 1],
                        0.003 + 0.0115 * (frac ** 1.5),
                        (0.34, 1.00, 0.82, 0.05 + 0.80 * (frac ** 2)),
                    )

                # Dual-ring 3D floor shockwave on each clean landing
                for td in clip["landings"]:
                    if 0 <= step - td < 55:
                        age = (step - td) / 55.0
                        cx = float(clip["qpos"][td][0])
                        add_ring(
                            r.scene, cx, 0.16 + 0.62 * age,
                            0.008 * (1 - 0.55 * age), (0.32, 1.00, 0.80, 0.86 * ((1 - age) ** 1.2)),
                        )
                        if age > 0.14:
                            age2 = (age - 0.14) / 0.86
                            add_ring(
                                r.scene, cx, 0.10 + 0.42 * age2,
                                0.005 * (1 - 0.5 * age2), (0.64, 1.00, 0.92, 0.58 * (1 - age2)),
                            )

                vp = Image.fromarray(r.render()).convert("RGBA")
                canvas.paste(vp, (vx, vy), masks[k])
                draw = ImageDraw.Draw(canvas)
                draw.rounded_rectangle(
                    (vx, vy, vx + vp.width - 1, vy + vp.height - 1),
                    24, outline=(56, 200, 162, 190), width=2,
                )

                # Hero top-left badge
                draw_glass_rect(canvas, (vx + 22, vy + 20, vx + 458, vy + 76), 16, (10, 16, 28, 200), (56, 200, 162, 120))
                draw = ImageDraw.Draw(canvas)
                draw.ellipse((vx + 40, vy + 40, vx + 56, vy + 56), fill=(64, 244, 196, 255))
                draw.text((vx + 70, vy + 48), "FINAL  ·  223 B PURE PYTHON", font=load_font(25), fill=(244, 248, 255, 255), anchor="lm")

                # Hero top-right flip counter with verification flash
                flips = clip["cleans"][step]
                flash = any(0 <= step - fs < 26 for fs in clip["flip_steps"])
                cnt_fill = (16, 44, 42, 220) if flash else (10, 16, 28, 205)
                cnt_border = (96, 255, 214, 235) if flash else (56, 200, 162, 135)
                draw_glass_rect(canvas, (vx + vp.width - 282, vy + 20, vx + vp.width - 22, vy + 100), 16, cnt_fill, cnt_border)
                draw = ImageDraw.Draw(canvas)
                draw.text((vx + vp.width - 260, vy + 42), "CLEAN FLIPS", font=load_font(17), fill=(154, 178, 206, 255), anchor="lm")
                draw.text((vx + vp.width - 42, vy + 62), f"{flips} / 3", font=load_font(42), fill=(86, 252, 208, 255) if flash else (72, 244, 198, 255), anchor="rm")
                for p in range(3):
                    px0 = vx + vp.width - 258 + p * 34
                    col = (86, 252, 208, 255) if p < flips else (46, 64, 92, 255)
                    draw.rounded_rectangle((px0, vy + 66, px0 + 24, vy + 78), 6, fill=col)

                # Hero bottom telemetry & timeline strip
                draw_glass_rect(canvas, (vx + 22, vy + vp.height - 66, vx + vp.width - 22, vy + vp.height - 16), 14, (10, 16, 28, 205))
                draw = ImageDraw.Draw(canvas)
                z_val = float(q[1])
                deg = max(0.0, -float(q[2]) * 180.0 / math.pi)
                t_sec = step * 0.008
                draw.text(
                    (vx + 42, vy + vp.height - 41),
                    f"ALT {z_val:4.2f} m   ·   SPIN {deg:4.0f}°   ·   1.35 m BAR   ·   0 CRASHES",
                    font=load_font(20, "mono"), fill=(208, 224, 244, 255), anchor="lm",
                )
                bx0, bx1, by = vx + vp.width - 360, vx + vp.width - 110, vy + vp.height - 41
                draw.rounded_rectangle((bx0, by - 5, bx1, by + 5), 5, fill=(36, 52, 78, 255))
                prog = bx0 + int((bx1 - bx0) * (step / 1000.0))
                draw.rounded_rectangle((bx0, by - 5, max(bx0 + 6, prog), by + 5), 5, fill=(72, 246, 200, 255))
                for fs in clip["flip_steps"]:
                    mx = bx0 + int((bx1 - bx0) * (fs / 1000.0))
                    mcol = (120, 255, 222, 255) if step >= fs else (96, 122, 156, 255)
                    draw.ellipse((mx - 4, by - 4, mx + 4, by + 4), fill=mcol)
                draw.text((vx + vp.width - 40, by), f"{t_sec:0.1f}s", font=load_font(20, "mono"), fill=(168, 188, 214, 255), anchor="rm")

                rgb = canvas.convert("RGB")
                writer.append_data(np.asarray(rgb))
                if frame % GIF_STRIDE == 0:
                    gif.stdin.write(rgb.tobytes())

        if gif.returncode or preview.stat().st_size >= 2_500_000:
            raise RuntimeError(f"Preview check failed: rc={gif.returncode}, size={preview.stat().st_size}")
    finally:
        for r in renderers.values():
            r.close()


if __name__ == "__main__":
    main()

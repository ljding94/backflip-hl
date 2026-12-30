# walker-hl

A 25-line Python controller walks 32 metres in eight seconds in Gymnasium’s `Walker2d-v5`. It finished **10/10 blind episodes** using a clock and joint and torso feedback. No neural network, external weights or GPU.

![Walker2d Heuristic Learning 3-stage evolution](artifacts/walker_hl_preview.gif)

[Watch the 1080p MP4](artifacts/walker_hl_demo.mp4) · 9 seconds · Seed 3000 was chosen before tuning. The demo slows the shortest fall and holds each last pose.

## Results

Episode return is shown as mean ± population SD. Timeouts count full 1,000-step episodes in column order (train / v1 / v2).

| Controller | Train 0–4 | Holdout v1 1000–1009 | Blind holdout v2 3000–3009 | Timeouts | Python LOC |
|---|---:|---:|---:|---:|---:|
| r00 Random | 6.07 ± 0.30 | 6.54 ± 1.04 | 6.10 ± 0.58 | 0/5 · 0/10 · 0/10 | 4 |
| r04 Early wobble | 925.67 ± 220.35 | 974.30 ± 283.95 | 894.12 ± 226.25 | 0/5 · 0/10 · 0/10 | 22 |
| r09 v1 | 2686.21 ± 149.76 | 1866.38 ± 538.86 | 2347.36 ± 338.07 | 4/5 · 3/10 · 7/10 | 20 |
| **r12 v2** | **5003.25 ± 9.70** | **5000.22 ± 17.38** | **5002.24 ± 6.29** | **5/5 · 10/10 · 10/10** | **25** |

Only seeds 0–4 were used for v2 development. The v1 split is a historical comparison. We evaluated every round on the new split after freezing r12. Ten resets give limited evidence about robustness outside this simulator.

## The controller

The legs swing half a cycle apart. Height relative to 1.2 m and vertical speed adjust all three joint commands on each step. LOC excludes blank lines and comments.

```python
import math
import numpy as np


def policy(obs, step):
    height, pitch = obs[:2]
    speed, rise, spin = obs[8:11]
    phase = 0.105 * step
    s, c = math.sin(phase), math.cos(phase)

    # Both legs respond to torso motion.
    low = 1.2 - height
    hip = 0.568 - 3.253*pitch - 0.064*spin + 0.411*speed
    hip += 0.041*low - 0.551*rise
    foot = 2.526 - 2.006*pitch - 0.358*speed + 0.087*spin
    foot += -2.978*low + 0.475*rise
    extend = -0.227*low - 0.01*rise

    def leg(i, side):
        thigh, knee, ankle = obs[2+i:5+i]
        dh, dk, da = obs[11+i:14+i]
        # Opposite phases with flexion only on the lifting knee.
        swing = side * (0.3*s + 0.289*c)
        lift = side * (0.319*s - 1.354*c)
        push = side * (-0.037*s + 1.469*c)
        return [
            hip + swing - 2*thigh - 0.065*dh,
            extend - max(lift, 0) - 2*knee - 0.045*dk,
            foot + push + 0.351*ankle - 0.015*da,
        ]

    return np.clip(leg(0, 1) + leg(3, -1), -1, 1)
```

## Reproduce on Apple silicon

With [uv](https://docs.astral.sh/uv/) installed, run from the repository root

```sh
sh reproduce.sh
```

This creates or reuses Python 3.12 in `.venv`, installs pinned packages, checks that the final snapshot matches `policy.py`, evaluates all snapshots and renders the MP4 and GIF. Pillow draws the simulated capsules headlessly using macOS Arial Bold (with cross-platform bold sans and default font fallbacks). No display or OpenGL context is needed.

See the [evolution log](docs/research/hl-evolution-log.md) for train-only commands, failure diagnostics and limitations, plus the [design principles](docs/design-principles.md) and [goals](docs/project-goals.md).

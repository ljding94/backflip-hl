# walker-hl

A 20-line Python controller walks in Gymnasium’s `Walker2d-v5` using a clock, joint feedback and torso balance. No neural networks or GPU. [Watch the 9-second demo](artifacts/walker_hl_demo.mp4) on held-out seed 1000.

## Reproduce on Apple silicon

With [uv](https://docs.astral.sh/uv/) installed, run from the repository root

```sh
sh reproduce.sh
```

This creates or reuses Python 3.12 in `.venv`, installs pinned packages, checks that the final snapshot matches `policy.py`, evaluates all snapshots and renders the MP4. Pillow draws the simulated capsules headlessly using macOS Arial Bold (with cross-platform bold sans and default font fallbacks). No display or OpenGL context is needed.

## Results

Episode return, mean ± population standard deviation. All rounds were frozen before reporting the holdout.

| Controller | Train 0–4 | Holdout 1000–1009 | Python LOC |
|---|---:|---:|---:|
| r00 Random | 6.07 ± 0.30 | 6.54 ± 1.04 | 4 |
| r01 Standing PD | 439.70 ± 456.10 | 531.55 ± 467.30 | 3 |
| r04 Early wobble | 925.67 ± 220.35 | 974.30 ± 283.95 | 22 |
| r08 Walking | 2686.21 ± 149.76 | 1866.38 ± 538.86 | 22 |
| r09 Compressed | 2686.21 ± 149.76 | 1866.38 ± 538.86 | 20 |

All ten unseen returns exceeded 1,000. Only 3/10 reached the time limit versus 4/5 in training. The demo seed lasted the full eight seconds. Scores in the video are single episodes. Short falls play in slow motion with the playback rate shown, then freeze.

## The controller

`step` starts at zero. One cycle takes about 0.47 seconds. The two legs share pitch feedback but swing half a cycle apart. LOC excludes comments and blank lines.

```python
import math
import numpy as np


def policy(obs, step):
    pitch, speed, spin = obs[1], obs[8], obs[10]
    phase = 0.107648 * step
    s, c = math.sin(phase), math.cos(phase)

    # Both legs correct the same torso motion.
    hip = 0.060525 - 2.159559*pitch - 0.053652*spin + 0.433342*speed
    foot = 0.780752 - 2.391565*pitch - 0.215317*speed + 0.074147*spin

    def leg(i, side):
        thigh, knee, ankle = obs[2+i:5+i]
        dh, dk, da = obs[11+i:14+i]
        # Opposite phases. Only the lifting knee gets a flexion pulse.
        swing = side * (0.300924*s + 1.006774*c)
        lift = side * (0.632901*s - 1.371861*c)
        push = side * (0.226947*s + 0.879852*c)
        return [
            hip + swing - 2*thigh - 0.065*dh,
            -max(lift, 0) - 2*knee - 0.045*dk,
            foot + push - 0.661352*ankle - 0.015*da,
        ]

    return np.clip(leg(0, 1) + leg(3, -1), -1, 1)
```

See the [evolution log](docs/research/hl-evolution-log.md) for train-only commands, failure diagnostics and limitations, plus the [design principles](docs/design-principles.md) and [goals](docs/project-goals.md).

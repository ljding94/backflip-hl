# Three backflips in 223 bytes

**100/100 blind episodes. Three clean landings every time.** Stock MuJoCo `Hopper-v5` with `terminate_when_unhealthy=False`. The default health check ends a run beyond ±0.2 rad, before Hopper can turn upside down. Physics, XML, gravity and actuators are unchanged.

```python
policy=lambda o,t:[(ord(c)-65)/20 for c in 'K-UDU9UU3UM?UU-D-2------/-->-N-4U--U--U3-FU-NBU?UUU>UUUEQU-1U-ELLULBA'[i:i+3]]if(k:=(t+230)//320)and(i:=(t+230)%320//5*3)<69 else[.2,.2,max(-1,min(1,-(o[1]+k*6.2831853)-o[5]/4))]
```

![MuJoCo Hopper-v5 backflip in <400 bytes](artifacts/backflip_hl_preview.gif)

[Watch in 1080p](artifacts/backflip_hl_demo.mp4) · [Episode log](trials.jsonl) · [Evolution notes](docs/research/hl-evolution-log.md)

The right 3D stage runs the lambda directly on seed **1000**, chosen before evaluation, driving a visual-only 3D robot model with the exact `Hopper-v5` kinematics. The counter waits for the landing hold. The lower-left panel shows why low rotation alone earns no credit.

## Eight-second audit

Each cell gives **successes · mean clean flips · crash-free rate**. Sizes include the trailing newline.

| Controller | Train 0–9 | Blind holdout 1000–1099 | Bytes |
|---|---|---|---:|
| Round 0 random | 0/10 · 0 · 0% | 0/100 · 0 · 0% | 124 |
| Round 1 low flip | 0/10 · 0 · 0% | 0/100 · 0 · 0% | 814 |
| Round 2 readable | 10/10 · 3 · 100% | 100/100 · 3 · 100% | 855 |
| Golf | 10/10 · 3 · 100% | 100/100 · 3 · 100% | 223 |

A flip requires a contact-free flight reaching 1.35 m, backward inversion, and foot touchdown within 0.45 rad of upright at 0.95 m or higher. Hold for 62 steps or launch cleanly into the next aerial. Any torso, thigh or shin floor contact in 1,000 steps fails the episode.

## How it works

The controller balances for 90 steps, then repeats a 23-pulse jump every 320 steps. Each character in the lambda stores one actuator command. The ankle uses torso tilt and horizontal speed to settle between flips. Only the 11-element observation and step index enter the controller.

```python
# Hip, knee and ankle torques in twentieths, held for five steps each.
PULSES = (
    (10, -20, 20), (3, 20, -8), (20, 20, -14),
    (20, 12, -2), (20, 20, -20), (3, -20, -15),
    (-20, -20, -20), (-20, -20, -20), (-18, -20, -20),
    (-3, -20, 13), (-20, -13, 20), (-20, -20, 20),
    (-20, -20, 20), (-14, -20, 5), (20, -20, 13),
    (1, 20, -2), (20, 20, 20), (-3, 20, 20),
    (20, 4, 16), (20, -20, -16), (20, -20, 4),
    (11, 11, 20), (11, 1, 0),
)


def policy(obs, step):
    # Allow the stance to settle between jumps.
    cycle, phase = divmod(step + 230, 320)
    if phase < 5 * len(PULSES) and cycle:
        return [value / 20 for value in PULSES[phase // 5]]

    # Brace the leg and damp horizontal motion through the ankle.
    tilt = obs[1] + cycle * 6.2831853
    ankle = -tilt - obs[5] / 4
    return [.2, .2, max(-1, min(1, ankle))]
```

## Reproduce

With [uv](https://docs.astral.sh/uv/) installed, run `sh reproduce.sh`. It prepares Python 3.12, installs pinned packages, checks both policies, replaces the audit log and renders both videos on CPU. Fonts can vary across systems. For a train-only run, use `.venv/bin/python eval_backflip.py --round golf` to append ten rows.

Inspired by the Hopper backflip in [Christiano et al., Deep Reinforcement Learning from Human Preferences (2017)](https://arxiv.org/abs/1706.03741) and Jiayi Weng’s [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/).

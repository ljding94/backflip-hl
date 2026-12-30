# Hopper evolution log

## Train seeds 0–9

**r00** uses step-seeded uniform random actions. All ten episodes crashed. The deterministic action stream keeps the comparison repeatable.

**r01** combines a balance rule with five-step motor pulses. I used CMA-ES offline on seed 0, stepping the stock model in groups of four MuJoCo steps per action. I first rewarded rotation and height, then scored the first landing and subsequent upright time. Optimizing rotation alone allowed very low jumps. Even a controller that came back to standing could scrape its leg on the floor. All ten r01 trials crashed.

**r02** adds preparation before the push. I searched over pulse amplitudes rounded to twentieths during simulation. Twenty-three triples cover loading, takeoff, tuck, extension and recovery in 0.92 s. The controller starts at steps 90, 410 and 730. Outside these windows it braces the hip and knee and damps tilt with ankle feedback. The stance absorbs small reset differences before the next maneuver. The schedule assumes stock timing and small reset perturbations. It has no recovery logic for missed flips or large disturbances.

**Golf** encodes each integer command from −20 to 20 as a character offset from ASCII 65. The three-character slice advances every five steps. The 223-byte lambda uses only built-ins. Before freeze I checked action equality against the readable version at every step on train seeds, both nominally and with Gaussian action noise of standard deviation 0.00001 added after comparison. Both passes achieved three flips on every seed without a crash. The search tools are unnecessary for replay. The reproduction script evaluates the saved controllers and renders the demo.

## Verification

Gym advances 0.008 s per action. A read-only MuJoCo control callback collects floor contacts across integration stages inside each action. The evaluator checks both geom orders. Contact with floor 0 by torso 1, thigh 2 or leg 3 permanently disqualifies the episode. Crash steps are one-based. Geom 4 is the foot.

The toe points right. Backward rotation decreases unwrapped rooty. For flip k, a continuous flight must reach torso z ≥ 1.35 m and cross −(2k−1)π airborne. Floor contact resets the flight record. At first touchdown the torso must be at least 0.95 m high and within 0.45 rad of −2kπ. The counter waits for 62 further upright steps (0.496 s) or the next qualifying aerial inversion. All three final flips use the hold path. Episode success also requires no crash through step 1,000.

## Blind audit

The policies were frozen at commit `d663d1a` before opening seeds 1000–1099. Seed 1000 was preselected for the montage. On that seed r01 peaked at 1.327 m and struck the floor with its leg at step 170. Golf peaked at 1.366 m and finished at −18.851 rad, standing after three turns.

Both final controllers achieved 10/10 train and 100/100 blind successes, mean 3.0 flips and 100% crash-free on both splits. Both baselines scored zero successes, zero clean flips and zero crash-free episodes on each split. The two final versions implement the same controller on the same seeds. These are paired checks of compression fidelity.

Two consecutive local runs of `sh reproduce.sh` produced matching SHA-256 digests.

```
5266653d9c22c8aae09c1c3ac371470c185f20faad421d529dfa9aaa0e4441ce  trials.jsonl
abab9fd9d603092d0139b2a2d92802c523228588eea8fffa4b9307db75777910  artifacts/backflip_hl_demo.mp4
63d0d865efee1d3ad208e5924e3fd9f37cd0432c89224e593d8119c440ad77c0  artifacts/backflip_hl_preview.gif
```

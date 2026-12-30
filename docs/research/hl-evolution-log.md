# Walker2d-v5 evolution on the M4 CPU

## Workflow

Inspect the bundled walker2d_v5.xml and reset observation. The observation omits global x. Height and pitch precede the two hip/knee/ankle triples. Velocity starts at index 8, with pitch rate at 10. Gymnasium clips velocities to ±10. Each control step lasts 8 ms.

Run the following from the repo root. During development evaluate only the new snapshot, inspect its summary and train episodes, then edit the next snapshot.

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
.venv/bin/python eval_policy.py rounds/r12
cat rounds/r12/summary.txt rounds/r12/metrics.json
```

For the frozen experiment, run these commands once all edits are complete.

```sh
.venv/bin/python eval_policy.py --report
.venv/bin/python render_demo.py
```

The evaluator updates metrics and summaries for r10 onward. Historical r00–r09 files remain unchanged. A full `--report` rewrites `trials.jsonl` for every round and split. Single-round runs append one JSON object per episode. A timeout means 1,000 steps. Height takes precedence when both health checks fail. The random baseline restarts the same RNG stream (42) on each environment reset.

## Results by snapshot

Return is the sum of unmodified Gymnasium rewards, including survival and forward progress. Spread is population SD. Distances use final minus initial x. LOC counts nonblank, noncomment lines.

| Round | LOC | Train 0–4 | Holdout 1000–1009 | Train distance (m) |
|---|---:|---:|---:|---:|
| r00 | 4 | 6.07 ± 0.30 | 6.54 ± 1.04 | -0.12 |
| r01 | 3 | 439.70 ± 456.10 | 531.55 ± 467.30 | -0.54 |
| r02 | 5 | 686.16 ± 360.38 | 631.20 ± 324.09 | -0.54 |
| r03 | 17 | 425.96 ± 453.01 | 518.75 ± 404.62 | -0.68 |
| r04 | 22 | 925.67 ± 220.35 | 974.30 ± 283.95 | 4.47 |
| r05 | 22 | 941.18 ± 553.62 | 799.50 ± 392.69 | 2.63 |
| r06 | 22 | 1051.76 ± 321.77 | 849.99 ± 323.76 | 2.51 |
| r07 | 22 | 1065.67 ± 519.59 | 1074.67 ± 603.84 | 4.38 |
| r08 | 22 | 2686.21 ± 149.76 | 1866.38 ± 538.86 | 13.52 |
| r09 | 20 | 2686.21 ± 149.76 | 1866.38 ± 538.86 | 13.52 |

## What changed

- **00–02** Random torque tipped backward in 22 steps. Proportional joint centering and rate damping let two train episodes stand to timeout. Ankle compensation for pitch and speed raised that to three, still with backward drift.
- **03** Opposing sine waves and a knee pulse left the walker moving backward on average. Survival alone rewarded standing still.
- **04–06** Added phase offsets, hip and ankle biases and shared torso feedback. A local Gaussian search perturbed 16 timing and gain parameters. Each generation retained six candidates and drew 42 mutations with shrinking scale (RNG seed 5). The proxy combined 60% mean and 40% minimum of step index plus 125 times x. Horizons grew from 300 steps on seeds 0–1 to 650 on 0–2 and 1,000 on 0–4. These snapshots sampled one continuing search. The fast start in 04 ended low on all five train seeds. Longer survival in 06 cost distance.
- **07** The first proxy read raw simulator rates. Matching Gymnasium’s clipping improved forward distance but all five still fell low. The search also rounded gains, which can change contact timing. Only full Gymnasium rollouts count in the table.
- **08** Lowered hip and knee stiffness from 4 to 2 and reduced damping at all three joints. Repeated the search with six-decimal gains rounded before scoring. Selected a candidate after the three-seed phase and checked all five train seeds, including small output perturbations. Four reached timeout. The committed snapshots reproduce evaluations and rendering. The exploratory parameter searches were temporary and are described here for context.
- **09** Inlined the gains, named the feedback terms and shared one leg function. All 15 episode records matched 08 exactly.

## V1 holdout audit

The ten unseen seeds were evaluated only after freezing the policies. The final walker covered 9.16 m on average versus 13.52 m in training. Six unseen episodes ended low and one exceeded the forward pitch limit. Only three reached timeout. Seed 1000 was specified in advance and outlasted most of the holdout. The target was mean return, and the controller still lacks reliable fall recovery. These seeds are now public and should be replaced for a future blind test.

## V2 development

Only resets 0–4 were used for search and selection. The previous review had exposed 1000–1009 and 2000–2019. We excluded both ranges from development and reserved 3000–3009 for a single frozen comparison, with 3000 preselected for the demo.

A temporary CMA-ES search (seed 42, population 24) varied 16 clock and feedback parameters from r09 plus six gains for height error and vertical speed. Each candidate ran on three rotating training resets with Gaussian torque noise (SD 0.008 before actuator limits). The proxy added the last step index to 125 times final x and subtracted five times accumulated height shortfall below 1.02 m. Selection weighted the worst rollout 60% and the mean 40%. The search used raw torso rates. Snapshot checks used Gymnasium observations and rewards throughout.

| Snapshot | Search generation (zero-based) | Train return | Train timeouts | Noisy timeouts |
|---|---:|---:|---:|---:|
| r10 | 7 | 3491.09 ± 56.53 | 5/5 | 15/15 |
| r11 | 45 | 4289.01 ± 14.44 | 5/5 | 15/15 |
| r12 | 125 | 5003.25 ± 9.70 | 5/5 | 50/50 |

- r10 introduced shared vertical feedback at the hip, knee and ankle. The clock still sets cadence.
- r11 amplified the hip response to vertical speed and increased ankle bias. Mean training distance increased from 19.95 to 26.33 m.
- r12 rounded gains to three decimals, strengthened ankle height feedback and reached 32.05 m. All three snapshots share the same 25-line structure.

For the noisy checks, each episode i starting at 5 used reset i modulo 5 and NumPy default_rng(42 + i). We added six independent Gaussian samples (SD 0.02) to each action and clipped again to ±1. Generation 120 lost three noisy episodes. The compressed generation 125 candidate averaged 4928.24 under noise and finished every check. These were selection trials on known resets. The repository reproduces the frozen evaluations and demo, while the exploratory search and perturbation checks were temporary.

## Blind v2 audit

We froze r12 and copied it to `policy.py` before the first report or render. SHA-256 was `77742a60fb2a09e09d48d180bd8865b665fb3f84ac120492f2b20c22f05b133a`. No gains changed after reporting. On the historical v1 split, r12 scored 5000.22 ± 17.38 with ten timeouts. On the blind split it scored 5002.24 ± 6.29 and covered 32.04 m on average. All ten episodes ran 1,000 steps. The same blind resets gave r09 seven timeouts and 2347.36 ± 338.07. Future tuning needs a fresh blind split.

| Seed | Return | Distance (m) |
|---:|---:|---:|
| 3000 | 5003.91 | 32.06 |
| 3001 | 5003.54 | 32.05 |
| 3002 | 5012.10 | 32.12 |
| 3003 | 5003.71 | 32.06 |
| 3004 | 4997.95 | 32.01 |
| 3005 | 4998.05 | 32.01 |
| 3006 | 5005.59 | 32.07 |
| 3007 | 4989.91 | 31.95 |
| 3008 | 4997.20 | 32.00 |
| 3009 | 5010.43 | 32.11 |

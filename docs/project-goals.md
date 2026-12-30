# Project Goals — `backflip-hl`

Status: Accepted (2026-12-29)

## Beneficiary & Outcome
- **Beneficiary:** Owner + X / GitHub readers evaluating Heuristic Learning (zero neural networks, inspired by OpenAI's 2017 RLHF Hopper backflip paper and Jiayi Weng's *Beating Neural Nets with Code*).
- **Outcome:** Ship 3 clean, honest, reproducible artifacts on Mac mini CPU (zero neural networks, zero GPU) at `https://github.com/ljding94/backflip-hl`:
  1. **Zero-import `<400`-byte pure-Python backflip lambda** (`policy_golf.py`, stretch `<= 350 bytes`) plus a clean readable companion (`policy.py`, `<45 LOC`) for unmodified MuJoCo `Hopper-v5` (`terminate_when_unhealthy=False`).
  2. **1 crisp 1080p MP4 demo + inline GitHub preview GIF** showing 3-stage evolution (`Random → Early flip/crash → Final <400B backflips`) on **pre-committed blind seed `1000`** with clean HUD (`Round · Flips · Bytes`).
  3. **1 clean, reproducible GitHub repo** (`ljding94/backflip-hl`) with 1-command CPU verification (`sh reproduce.sh`).

## Measures, Baselines & Targets
| Metric | Population / Method | Baseline | Target | Guardrail |
|---|---|---|---|---|
| Blind backflip success | `Hopper-v5` (`terminate_when_unhealthy=False`), **100 blind holdout seeds (`1000–1099`)**, never touched until freeze | Random policy (`0/100`) | **>= 95/100** (stretch `100/100`) clean aerial 360° backflip + upright landing; stretch: multiple clean chained backflips per 8s episode | Zero torso/thigh/leg floor contact; airborne past `-π`; upright landing (`|angle + 2kπ| < 0.45 rad`, `z > 0.95 m`) |
| Golf compactness | Exact byte count (`wc -c`) of `policy_golf.py` | Readable `policy.py` (`<45 LOC`) | **`< 400` bytes** (stretch `<= 350` bytes), **zero `import`s** | Pure Python built-ins only; zero NNs, zero external weights, zero env peeking |
| Demo video quality | 1080p MP4 + inline `<2.5 MB` GIF on pre-committed blind seed `1000` | None | Crisp 3-stage montage (`Round 0`, mid-round, final) with clean mobile-legible HUD | Smooth playback, accurate MuJoCo capsule geometry & live flip count |
| Reproducibility | Fresh run on Mac mini M4 CPU | None | 1-command `sh reproduce.sh` leaving `git status` clean | Zero secrets/PII, identical hashes across back-to-back runs |

# Project Goals — `walker-hl`

Status: Accepted (2026-12-29)

## Beneficiary & Outcome
- **Beneficiary:** Owner (hands-on experience building an agent-iterated learning system) + X / GitHub readers evaluating Heuristic Learning.
- **Outcome:** Ship 3 clean, honest, reproducible artifacts on Mac mini CPU (zero neural networks, zero GPU):
  1. **Short readable Python policy** (`policy.py`) that fits cleanly in an X post screenshot.
  2. **1 crisp MP4 demo video** showing 3-stage evolution (`Random → Early wobble → Final pure-Python gait`) on an **unseen holdout seed** with minimal HUD (`Round · Score · LOC`).
  3. **1 clean GitHub-ready local repo** with minimal HL harness and 1-command CPU reproduction (no remote push until owner asks).

## Measures, Baselines & Targets
| Metric | Population / Method | Baseline | Target | Guardrail |
|---|---|---|---|---|
| Unseen-seed return | `Walker2d-v5`, 10 hidden holdout seeds (`1000–1009`), never used for failure tuning | Random policy (~0–10) & simple standing/PD baseline | **>1,000** mean return | Report raw train (`0–4`) vs. unseen (`1000–1009`) side-by-side; no cherry-picking |
| Policy compactness | Non-blank, non-comment LOC of final `policy.py` | Initial working policy | **<60 LOC**, pure Python + NumPy/math only | No neural networks, no trained weights, no external model calls at inference |
| Demo video quality | MP4 rendered on unseen holdout seed (`1000`) | None | Crisp 3-stage montage (`Round 0`, mid-round, final) with clean `Round · Score · LOC` HUD | Smooth playback, readable on mobile X |
| Reproducibility | Fresh run on Mac mini M4 CPU | None | 1-command eval + video render | Local only, zero secrets/PII, no edits outside this repo |

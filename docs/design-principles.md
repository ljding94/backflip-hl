# Design Principles — `backflip-hl`

Status: Accepted (2026-12-29)

1. **Honest blind holdout over cherry-picked clips:**
   When evaluating or showcasing an evolved backflip policy, prefer **100 hidden holdout seeds (`1000–1099`)** (never inspected during policy editing) over train replays because Heuristic Learning easily overfits fixed initial states, unless we are strictly debugging environment plumbing.
   - *Check:* Every reported metric lists unseen holdout success rate & flip count alongside train (`0–9`), and the final demo video renders pre-committed blind seed `1000`.
   - *Counterexample:* Single-seed debugging during initial MuJoCo/renderer bring-up.

2. **Airborne physics verification over hackable reward proxies:**
   When judging whether a backflip succeeded, prefer **strict MuJoCo contact & kinematic checks** (unmodified `Hopper-v5` physics with `terminate_when_unhealthy=False`, zero torso/thigh/leg floor contact, airborne inversion past `-π`, full `-2π` backward rotation, and clean upright foot landing) over loose angle thresholds because floor-rolling can easily game angle alone.
   - *Check:* Each round logs `trials.jsonl` with exact flip count, peak height, minimum angle, contact violations, landing angle, and failure cause.

3. **Zero-import `<400`-byte flex + readable companion over bloated scripts:**
   Deliver **both** a jaw-dropping **zero-import `<400`-byte pure-Python lambda** (`policy_golf.py`, inspired by Jiayi Weng's 365-byte pen-spinning policy) **and** a clean, human-readable `<45 LOC` companion (`policy.py`) — zero neural networks, zero external weights, zero env peeking.
   - *Check:* `wc -c policy_golf.py < 400`, zero `import` statements in `policy_golf.py`, and both policies pass the same 100-seed blind audit.

4. **Lean 3-deliverable scope over academic ablations:**
   Keep the repo strictly focused on the **3 deliverables** (the `<400`-byte lambda + readable policy, 1 crisp 3-stage evolution MP4 + inline GitHub preview GIF, and 1 reproducible CPU-only GitHub repo `ljding94/backflip-hl`).
   - *Check:* Everything in the repo runs cleanly in 1 command (`sh reproduce.sh`) on Apple Silicon CPU with zero secrets/PII.

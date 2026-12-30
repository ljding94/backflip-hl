# Design Principles — `walker-hl`

Status: Accepted (2026-12-29)

1. **Honest holdout over cherry-picked replays:**
   When evaluating or showcasing an evolved policy, prefer **10 hidden holdout seeds** (never inspected during policy editing) over train replays because Heuristic Learning easily overfits fixed seeds, unless we are strictly debugging environment plumbing.
   - *Check:* Every reported score lists unseen holdout mean/std alongside train score, and the final demo video renders an unseen holdout seed.
   - *Counterexample:* Single-seed debugging during initial MuJoCo/renderer bring-up.

2. **Structured diagnostics over raw scalar reward:**
   When feeding evaluation results back into the HL loop, prefer **compact failure diagnostics** (survival steps, forward distance, fall reason/torso height & angle at failure, per-seed spread) over scalar reward alone because scalar reward causes blind guessing, unless summarizing a full multi-round run.
   - *Check:* Each round logs `trials.jsonl` and a concise diagnostic summary before the next policy edit.

3. **Simple, readable, screenshot-worthy code over bloated patches:**
   When choosing between a slightly higher score via spaghetti patches and a clean, compact pure-Python policy, prefer **compact, readable code (<60 lines for the final policy)** because the core deliverable is an understandable, zero-NN program worth sharing on X and GitHub, unless an intermediate exploratory round needs extra scaffolding before compression.
   - *Check:* Final `policy.py` is self-contained, readable without external weights, and compressed after working locomotion is achieved.

4. **Lean 3-deliverable scope over academic ablations:**
   When adding scripts or features, prefer only what directly serves the **3 deliverables** (short readable policy, 1 crisp MP4 evolution demo, 1 reproducible CPU-only GitHub repo) over extra multi-regime ablations or heavy dashboards, unless the owner explicitly asks for a v2 extension.
   - *Check:* Everything in the repo supports running, reproducing, or rendering the 3 deliverables cleanly on Mac mini CPU.

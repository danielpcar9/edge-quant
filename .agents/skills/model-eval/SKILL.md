---
name: model-eval
description: Validate NFL/NBA model, total, spread or signal changes with chronological walk-forward out-of-sample evaluation, MAE and CLV, before shipping. Use when changing formulas, weights, thresholds, or backtests in sports_mvp.
---

# Model Eval — ODDSLOCK

## Hard rule
Never guess new scoring/total weights. Validate chronologically, out-of-sample, against real historical data before shipping. A change that looks better in-sample and worse out-of-sample does not ship.

## Steps

1. Identify what changed: formula, weights, threshold, parser, or signal. Name the exact files and functions, e.g. `engine/fair_line.py:calculate_nfl_fair_line` / `calculate_nba_fair_line`, `engine/market_signals.py`, `validation/clv_tracker.py:compute_no_vig_closing_line`.

2. Use the real evaluation paths in this repo, do not invent new datasets:
   - Quiniela NFL: `scripts/train_quiniela_models.py` — 7 seasons 2019-2025, ~1,960 games from nflverse, strictly pre-game lagging features, walk-forward train on seasons < S, test on season S for S in 2021..2025. Output: `config/quiniela_calibration.json`. Check its `--help` before running; it downloads data.
   - Totals/spreads: `engine/fair_line.py` and `validation/clv_tracker.py` (`compute_no_vig_closing_line`, `update_clv_records`). Report CLV out-of-sample, not just hit rate.
   - Keep the cloud rule: `stats.nba.com` blocks Render IPs. ESPN fallbacks must stay working.

3. Chronological split only. No future data in training, no training on the test season, no leakage from closing lines into the prediction being evaluated.

4. Add a regression test in `tests/test_pipeline.py` for every model/parser/signal change, then run:
   ```bash
   .venv/bin/pytest -q
   ```
   It must pass 100%. If it does not, the change does not ship.

5. Report a before/after table, with sample size and seasons:

   | Metric | Before | After | Sample |
   | --- | --- | --- | --- |
   | MAE (totals) | | | n games, seasons |
   | CLV | | | n picks, seasons |
   | Hit rate / ROI (only as secondary) | | | |

   Ship only if out-of-sample MAE/CLV improves or is neutral with a clear reason (e.g. a bug fix). If it worsens, stop and report why.

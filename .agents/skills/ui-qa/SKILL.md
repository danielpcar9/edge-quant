---
name: ui-qa
description: Verify ODDSLOCK UI in Dark mode, Light mode and 360px mobile width, including Calc. MX and horizontal overflow. Use when checking layout, theme contrast, or any frontend/UI change in sports_mvp.
---

# UI QA — ODDSLOCK

## When to use
Any frontend or UI change, before saying it is ready. Never mark UI as passing on code review alone.

## Steps

1. Build first, in `frontend/`:
   ```bash
   export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
   npm run lint && npx tsc -b && VITE_STATIC_MODE=true npm run build
   ```
   If lint, typecheck or build fails, stop. Do not do visual QA on a broken build.

2. Serve the built app (`npm run preview` in `frontend/` serves on `http://localhost:4173/`) and open it in a browser (Antigravity `/browser` or headless Chrome).
   Do NOT invent a Puppeteer script: `puppeteer` / `puppeteer-core` is not in `frontend/package.json` (verified 28 Nov 2026). Use headless Chrome directly, for example:
   ```bash
   mkdir -p screenshots
   "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --screenshot=screenshots/qa-20261128-dark-360.png --window-size=360,800 --force-device-scale-factor=1 http://localhost:4173/
   ```
   Adjust the URL/port to the actual preview server.

3. Check all three states on the same screens (home/signals, signal details, Calc. MX):
   - Dark mode (default)
   - Light mode
   - Mobile 360px width, `overflowX: false`, no horizontal scrolling or clipped columns

4. ODDSLOCK-specific checks (from `AGENTS.md`):
   - Any new color/border/ring utility must have readable contrast in BOTH Dark and Light.
   - `Calc. MX`: the 5x4 EV+ matrix (-105/1.95 to -120/1.83) must fit all 4 columns cleanly at 360px, no horizontal clipping.
   - Never rename `localStorage` keys: `edge_quant_theme`, `edge_quant_tracked_picks_v1`, `edge_quant_bankroll_v1`, `edge_quant_welcome_dismissed_v2`.
   - Signal summary in `Detalles → Resumen` and the exported share PNG must stay synchronized through `frontend/src/utils/signalSummary.ts`.

## Evidence required

- Save screenshots under `screenshots/` (never commit them) with names like `qa-20261128-dark-360.png`, `qa-20261128-light-360.png`.
- Report per failure: screen, theme, width, what is wrong, file/component if known, screenshot name.
- Pass only when: build passes AND Dark AND Light AND 360px all pass with no clipping/overflow.

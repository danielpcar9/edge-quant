---
name: design-md
description: Author, validate, diff and export the root DESIGN.md of ODDSLOCK using the official Google Labs `design.md` format (YAML design tokens + design rationale prose) and the `@google/design.md` CLI (lint with WCAG contrast checks, diff, export to Tailwind v4 CSS / CSS vars / DTCG, spec). Use when creating or editing DESIGN.md, changing design tokens, or checking that UI work still matches the ODDSLOCK design system.
---

# DESIGN.md (Google Labs `design.md` spec)

`DESIGN.md` is a plain-text design system that coding agents can read: machine-readable YAML tokens (colors, typography, rounded, spacing, motion, components) plus markdown prose that explains *why*. Full format: [references/spec.md](references/spec.md) (copied verbatim from `google-labs-code/design.md`, `docs/spec.md`).

## Files in this repo

- `DESIGN.md` (repo root): machine-readable tokens for ODDSLOCK `利確`. Spec version `alpha`.
- `frontend/DESIGN_SYSTEM.md`: human/Figma-oriented living doc. Both must agree; `frontend/src/index.css` is the implementation.
- `.agents/skills/`: `gemini-frontend-design`, `extract-design-md`, `enhance-prompt`, `modern-web-guidance`, `a11y-debugging` read these files.

## Non-negotiables (ODDSLOCK)

- Palette: midnight-navy surfaces + lime accent `#C8F135` (Dark) / `#3F6212` ink (Light). Both themes documented in tokens.
- Fonts: `Barlow Condensed` (impact headlines), `Space Grotesk` (UI), `JetBrains Mono` (figures, tabular). **Never `Inter`.**
- Sections must keep the spec order: Overview, Colors, Typography, Layout, Elevation & Depth, Shapes, Motion & Micro-interactions, Voice & Content Strategy, Components, Do's and Don'ts. Each top-level token key is defined at most once.

## Workflow

Run from the repo root with `export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"`.

1. Edit `DESIGN.md` (tokens first, then the prose that justifies them).
2. Validate (schema, broken `{token.refs}`, WCAG contrast of component `backgroundColor`/`textColor` pairs):
   ```bash
   npx -y @google/design.md lint DESIGN.md
   ```
   Must report `errors: 0`.
3. Compare against a previous version to catch regressions:
   ```bash
   npx -y @google/design.md diff DESIGN.md DESIGN.prev.md
   ```
4. Export tokens when needed:
   ```bash
   npx -y @google/design.md export DESIGN.md --format css-tailwind   # Tailwind v4 @theme
   npx -y @google/design.md export DESIGN.md --format css-vars
   npx -y @google/design.md export DESIGN.md --format dtcg           # W3C design tokens
   ```
   Exports are for inspection/Figma; `frontend/src/index.css` stays the runtime source. Do not overwrite it blindly.
5. Print the spec any time with `npx -y @google/design.md spec`.

## When tokens change

Update in the same change: `frontend/src/index.css`, `frontend/DESIGN_SYSTEM.md`, `DESIGN.md`. Then run lint + the frontend gate (`npm run lint && npx tsc -b && VITE_STATIC_MODE=true npm run build`) and the Dark/Light/`360px`/`1280px` QA from `.agents/skills/ui-qa/SKILL.md`.

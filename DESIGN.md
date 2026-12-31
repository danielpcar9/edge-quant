---
version: alpha
name: ODDSLOCK 利確
description: Midnight-navy and lime design system for ODDSLOCK, a sports edge-and-CLV dashboard. Dark is the default theme, Light is fully supported.
colors:
  primary: "#C8F135"
  on-primary: "#080C18"
  secondary: "#2DD4BF"
  tertiary: "#8B5CF6"
  neutral: "#060A14"
  dark-canvas: "#060A14"
  dark-base: "#080C18"
  dark-surface: "#10192E"
  dark-surface-hover: "#162340"
  dark-inset: "#141E36"
  dark-raised: "#18233F"
  dark-text-primary: "#F8FAFC"
  dark-text-secondary: "#CBD5E1"
  dark-text-muted: "#8B9BB8"
  dark-accent: "#C8F135"
  dark-positive: "#2DD4BF"
  dark-negative: "#FB7185"
  dark-warning: "#FDE68A"
  dark-info: "#38BDF8"
  dark-sharp: "#C4B5FD"
  light-canvas: "#EDF2F8"
  light-surface: "#FFFFFF"
  light-surface-hover: "#F8FAFC"
  light-inset: "#F8FAFC"
  light-text-primary: "#0B1224"
  light-text-secondary: "#334155"
  light-text-muted: "#475569"
  light-accent-ink: "#3F6212"
  light-accent-fill: "#C8F135"
  light-positive: "#0D9488"
  light-positive-ink: "#0F766E"
  light-negative: "#E11D48"
  light-warning: "#92400E"
  light-info: "#0369A1"
  light-sharp: "#6D28D9"
typography:
  display-hero:
    fontFamily: Barlow Condensed
    fontSize: 4.5rem
    fontWeight: 800
    lineHeight: 0.92
    letterSpacing: -0.025em
  display-section:
    fontFamily: Barlow Condensed
    fontSize: 1.75rem
    fontWeight: 800
    lineHeight: 2rem
    letterSpacing: 0.015em
  heading-lg:
    fontFamily: Space Grotesk
    fontSize: 1.25rem
    fontWeight: 700
    lineHeight: 1.625rem
  heading-md:
    fontFamily: Space Grotesk
    fontSize: 0.9375rem
    fontWeight: 700
    lineHeight: 1.375rem
  body-md:
    fontFamily: Space Grotesk
    fontSize: 0.9375rem
    fontWeight: 400
    lineHeight: 1.375rem
  body-sm:
    fontFamily: Space Grotesk
    fontSize: 0.8125rem
    fontWeight: 400
    lineHeight: 1.125rem
  label-ui:
    fontFamily: Space Grotesk
    fontSize: 0.8125rem
    fontWeight: 600
    lineHeight: 1.125rem
  label-caption:
    fontFamily: Space Grotesk
    fontSize: 0.6875rem
    fontWeight: 700
    lineHeight: 1rem
    fontFeature: "\"tnum\" 1"
  label-kicker:
    fontFamily: Space Grotesk
    fontSize: 0.6875rem
    fontWeight: 600
    lineHeight: 1rem
    letterSpacing: 0.14em
    fontFeature: "\"tnum\" 1"
  mono-metric:
    fontFamily: JetBrains Mono
    fontSize: 1.25rem
    fontWeight: 700
    lineHeight: 1.625rem
    fontFeature: "\"tnum\" 1"
  mono-table:
    fontFamily: JetBrains Mono
    fontSize: 0.8125rem
    fontWeight: 700
    lineHeight: 1.125rem
    fontFeature: "\"tnum\" 1"
rounded:
  sm: 0.5rem
  md: 0.75rem
  lg: 1rem
  xl: 1.5rem
  full: 9999px
spacing:
  unit: 4px
  xs: 4px
  sm: 8px
  md: 16px
  lg: 24px
  xl: 32px
  touch-target: 44px
components:
  button-primary:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.on-primary}"
    typography: "{typography.label-ui}"
    rounded: "{rounded.full}"
    height: "{spacing.touch-target}"
    padding: "{spacing.md}"
  button-secondary:
    backgroundColor: "{colors.dark-surface}"
    textColor: "{colors.dark-text-primary}"
    typography: "{typography.label-ui}"
    rounded: "{rounded.full}"
    height: "{spacing.touch-target}"
    padding: "{spacing.md}"
  card-surface:
    backgroundColor: "{colors.dark-surface}"
    textColor: "{colors.dark-text-primary}"
    typography: "{typography.body-md}"
    rounded: "{rounded.lg}"
    padding: "{spacing.md}"
  card-inset:
    backgroundColor: "{colors.dark-inset}"
    textColor: "{colors.dark-text-secondary}"
    typography: "{typography.body-sm}"
    rounded: "{rounded.md}"
    padding: "{spacing.md}"
  text-muted-on-card:
    backgroundColor: "{colors.dark-surface}"
    textColor: "{colors.dark-text-muted}"
    typography: "{typography.body-sm}"
  card-raised:
    backgroundColor: "{colors.dark-raised}"
    textColor: "{colors.dark-text-primary}"
    typography: "{typography.body-md}"
    rounded: "{rounded.xl}"
    padding: "{spacing.md}"
  badge-pick:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.on-primary}"
    typography: "{typography.label-caption}"
    rounded: "{rounded.full}"
  badge-positive:
    backgroundColor: "{colors.dark-inset}"
    textColor: "{colors.dark-positive}"
    typography: "{typography.label-caption}"
    rounded: "{rounded.full}"
  badge-valor:
    backgroundColor: "{colors.dark-inset}"
    textColor: "{colors.dark-warning}"
    typography: "{typography.label-caption}"
    rounded: "{rounded.full}"
  badge-negative:
    backgroundColor: "{colors.dark-inset}"
    textColor: "{colors.dark-negative}"
    typography: "{typography.label-caption}"
    rounded: "{rounded.full}"
  surface-light-card:
    backgroundColor: "{colors.light-surface}"
    textColor: "{colors.light-text-primary}"
    typography: "{typography.body-md}"
    rounded: "{rounded.lg}"
    padding: "{spacing.md}"
  text-muted-on-light-card:
    backgroundColor: "{colors.light-surface}"
    textColor: "{colors.light-text-muted}"
    typography: "{typography.body-sm}"
  button-light-accent:
    backgroundColor: "{colors.light-accent-fill}"
    textColor: "{colors.on-primary}"
    typography: "{typography.label-ui}"
    rounded: "{rounded.full}"
    height: "{spacing.touch-target}"
    padding: "{spacing.md}"
  badge-pick-light:
    backgroundColor: "{colors.light-accent-fill}"
    textColor: "{colors.on-primary}"
    typography: "{typography.label-caption}"
    rounded: "{rounded.full}"
  badge-positive-light:
    backgroundColor: "{colors.light-surface}"
    textColor: "{colors.light-positive-ink}"
    typography: "{typography.label-caption}"
    rounded: "{rounded.full}"
  marker-positive-light:
    backgroundColor: "{colors.light-positive}"
    rounded: "{rounded.full}"
  page-dark:
    backgroundColor: "{colors.neutral}"
    textColor: "{colors.dark-text-primary}"
    typography: "{typography.body-md}"
  page-dark-base:
    backgroundColor: "{colors.dark-base}"
    textColor: "{colors.dark-text-secondary}"
    typography: "{typography.body-md}"
  canvas-dark:
    backgroundColor: "{colors.dark-canvas}"
    textColor: "{colors.dark-accent}"
    typography: "{typography.display-section}"
  card-surface-hover:
    backgroundColor: "{colors.dark-surface-hover}"
    textColor: "{colors.dark-text-primary}"
    typography: "{typography.body-md}"
    rounded: "{rounded.lg}"
    padding: "{spacing.md}"
  badge-info:
    backgroundColor: "{colors.dark-inset}"
    textColor: "{colors.dark-info}"
    typography: "{typography.label-caption}"
    rounded: "{rounded.full}"
  badge-sharp:
    backgroundColor: "{colors.dark-inset}"
    textColor: "{colors.dark-sharp}"
    typography: "{typography.label-caption}"
    rounded: "{rounded.full}"
  page-light:
    backgroundColor: "{colors.light-canvas}"
    textColor: "{colors.light-text-primary}"
    typography: "{typography.body-md}"
  card-light-hover:
    backgroundColor: "{colors.light-surface-hover}"
    textColor: "{colors.light-text-secondary}"
    typography: "{typography.body-md}"
    rounded: "{rounded.lg}"
    padding: "{spacing.md}"
  card-light-inset:
    backgroundColor: "{colors.light-inset}"
    textColor: "{colors.light-accent-ink}"
    typography: "{typography.body-sm}"
    rounded: "{rounded.md}"
    padding: "{spacing.md}"
  badge-negative-light:
    backgroundColor: "{colors.light-surface}"
    textColor: "{colors.light-negative}"
    typography: "{typography.label-caption}"
    rounded: "{rounded.full}"
  badge-valor-light:
    backgroundColor: "{colors.light-surface}"
    textColor: "{colors.light-warning}"
    typography: "{typography.label-caption}"
    rounded: "{rounded.full}"
  badge-info-light:
    backgroundColor: "{colors.light-surface}"
    textColor: "{colors.light-info}"
    typography: "{typography.label-caption}"
    rounded: "{rounded.full}"
  badge-sharp-light:
    backgroundColor: "{colors.light-surface}"
    textColor: "{colors.light-sharp}"
    typography: "{typography.label-caption}"
    rounded: "{rounded.full}"
---

# ODDSLOCK 利確

Machine-readable twin of `frontend/DESIGN_SYSTEM.md`. Runtime implementation lives in `frontend/src/index.css` (Tailwind CSS v4, CSS-first `@theme` plus `:root` / `:root[data-theme="light"]` tokens). When tokens change, update all three.

## Overview

ODDSLOCK is a sports analytics dashboard that surfaces lines with an edge before the market closes, with real model data and an audit trail (CLV). The personality is calm, precise and a little cinematic: a midnight-navy canvas, one electric lime accent, dense numeric tables and large condensed headlines. It should feel like a trading terminal built by people who care about type, not like a generic dark template.

Dark is the default theme; Light is a first-class theme with the same hierarchy. Brand name is **ODDSLOCK 利確** (never the legacy name).

## Colors

The palette is navy surfaces with a single lime accent. Lime is reserved for primary actions, the active nav item, the headline emphasis and positive-edge highlights.

- **Primary (#C8F135):** Lime for CTAs, focus ring and key emphasis. Text on lime is always `on-primary` (#080C18).
- **Secondary (#2DD4BF):** Teal for gains, wins and positive deltas.
- **Tertiary (#8B5CF6):** Violet for sharp-money and reverse-line-movement markers only.
- **Neutral (#060A14):** The Dark canvas. Surfaces step up through `#080C18`, `#10192E`, `#162340`; inset wells use `#141E36` and raised layers (menus, dialogs, toasts, sheets) use `#18233F`.
- **Semantic:** rose `#FB7185` loss, amber `#FDE68A` value/warning, sky `#38BDF8` first-half/info.
- **Light theme:** canvas `#EDF2F8`, white surfaces, ink `#0B1224`. Lime becomes a fill with dark text (`#C8F135` / `#080C18`) and an olive ink `#3F6212` for lime-colored text, because lime text on white fails contrast.

Every new color must be readable (WCAG AA) in both themes.

## Typography

Three families, no exceptions. **Never use Inter** (or Roboto/Arial/system as a design choice).

- **Barlow Condensed:** hero and section headlines, uppercase, heavy weight, tight tracking.
- **Space Grotesk:** all UI text, titles, buttons, body copy.
- **JetBrains Mono:** only odds, lines and percentages, with the `.num` class (tabular numerals).
- **Numbers in the UI font:** money, times, counts, labels and kickers stay in Space Grotesk with tabular numerals (`.mono-nums`). Figures that lead a block are set in Barlow Condensed: the edge on an actionable card and the Auditoría blocks (`.audit-figure`).

Five sizes only, with 11px as the floor: `text-caption` 0.6875rem, `text-small` 0.8125rem, `text-body` 0.9375rem, `text-title` 1.25rem, `text-display` 1.75rem. Tailwind's default `text-*` sizes are disabled. Two exceptions: the brand name on the landing page (72px, 96px from 640px, 88px from 1024px, 128px from 1280px) and form fields on touch devices, which stay at 16px to prevent iOS zoom.

## Layout

Mobile-first at 360px: no horizontal overflow (`scrollWidth === innerWidth`), touch targets of at least 44px, one clear column. At 1280px content centers with a 1280px max width and signal cards switch to a three-column grid through container queries. One section per screen on the landing page, equal edges, generous space between sections.

## Elevation & Depth

Depth is layered far / mid / close: ambient grid and glow behind, cards in the middle, interactive chips and numbers in front. Cards use a navy surface and a 1px alpha border (`rgb(255 255 255 / 0.13)` in Dark, `rgb(0 0 0 / 0.11)` in Light). In Dark, depth comes from lighter surfaces, not shadows: canvas `#060A14`, card `#10192E`, inset well `#141E36`, raised layer `#18233F`, each with a faint inner top highlight. In Light, cards keep a soft drop shadow. `backdrop-filter` is used only from 640px up to keep 60fps on small phones. Raised layers in Light use the white card surface plus a shadow.

## Shapes

Rounded but not bubbly: 0.5rem for chips and inputs, 0.75rem for inset wells, 1rem for cards, menus and popovers, 1.5rem for centered dialogs and for large section panels from 640px, fully rounded pills for buttons, badges and segmented controls. The market filter tray (0.75rem, active option 0.5rem) and the Top 5 follow button (0.75rem; 1rem below 640px, inside its 1rem capsule) are the exceptions to the pill. Nested cards use concentric radii: inner radius = outer radius − padding (minimum 6px).

## Motion & Micro-interactions

Subtle and fast, every visual response starts immediately and finishes under 400ms, optimistic before any cloud sync. A confirmed action (follow, save, vote, start the ladder) pulses the same button: it grows and settles in about 320ms, never swapping to another element or a "saved" label. Frequent actions (follow, save, switching tabs) pulse and wipe less each time they are repeated; rare actions (starting the ladder, sharing) keep the full pulse plus a lime ring. State icons crossfade with a short blur. Cards, the signal detail and modals enter with a mask wipe, not a plain fade. Scroll edges of tabs, the carousel and the detail drawer stretch with resistance and spring back. When a signal detail or a modal is open, everything else dims so only one element is lit. Model numbers never count or animate. All motion respects `prefers-reduced-motion` (no scale, mask or rubber band; color change only). No diagonal entrances, no image parallax, no custom cursor effects.

## UX Rules

Text before assets: team names, lines, totals and fair prices render immediately; team logos show an abbreviation badge in the team color until the image loads, never a blank gap. Undo, not confirm: unfollowing, removing a pick or ladder step, and changing a quiniela answer show a toast with "Deshacer"; confirmations are only for irreversible deletes. Tables highlight only what differs: only actionable edges get color. Buttons say what they do ("Seguir ATL +3.0", "Iniciar reto escalera"). Inputs show the expected format before any error (odds "-110", amounts with a "$" prefix and "$100" hint). Every focusable element shows a visible lime focus ring that is never clipped. Hover, disabled, placeholder and text over images keep at least 4.5:1 contrast in both themes. On mobile, wide tables keep their first column fixed.

Below 1024px, navigation is a floating dark pill centered above the bottom edge (12px gap plus safe area), never a full-width bar. It holds Partidos, Mis picks, Quiniela and Auditoría with neon line icons: a lime bolt with a ball, a cyan ticket with a check, a gold trophy, and a purple chart with a cyan magnifier. The active destination lights its icon and label in its neon color with a glowing underline; the others stay dimmed. The pill stays dark in Light mode so the neon keeps its contrast, and page content always has enough bottom space to scroll above it. From 1024px the same header becomes a left sidebar, always 232px wide with labels at every window size: a lime bar marks the current view.

## Voice & Content Strategy

Spanish, short and plain. Say what the user can do with money: "Apuesta sugerida", "Si ganas", "Cuota", "Dinero inicial". Avoid trader jargon in user-facing copy (Kelly, EV+, P&L, ROI, bankroll) unless the page is the methodology page. Show only real data; when there is none, show a dashed teaser that explains what will appear.

## Components

Tokens below back the component pairs checked by `design.md lint` (contrast): primary and secondary buttons, surface and inset cards, muted text on cards, verdict badges (Pick and Solo mercado — market-only Pick with fair-line pillar off and sharp money and/or RLM on — lime fill with dark text, Solo modelo amber, negative rose), positive badges (teal) and their Light counterparts. Buttons are 44px tall pills; main follow and start actions grow to 48px below 640px. Signals live in a single Modelo vs Mercado table; a row (or a Top 5 card) opens one detail sheet, a bottom sheet on mobile and a right side panel from 1024px. The sheet starts with a summary (verdict, book and odds, stake, kickoff, signals, follow, share), then shows the seven detail tabs in a 4 + 3 grid. Focus is trapped while it is open and returns to the opener when it closes, and the rest of the page is inert and dimmed. The same component, as a centered dialog from 640px, holds settings that are already set (bankroll, stake calculator), so they stay off the page. Summary KPIs sit in two-column inset cells (four from 1024px). Top 5 cards have no inner boxes: team logos and verdict, the pick, one line saying why, then one full-width row per fact (opening, current and model in three aligned columns; probability against what the odds need; value; last ten games; named signals). The plots are plain HTML and CSS, right always means in favor, everything positive is lime, and negatives are rose and hatched. The numbers are HTML and read first; the plots are decorative, static and described by a caption, and a money amount is never truncated: if it does not fit, the target amount wraps to its own line. Third-party patterns (shadcn/ui, Aceternity) are rewritten from scratch onto these tokens; a new dependency needs its gzip weight justified. The JS budget is 575 KiB gzip (Daniel's decisions to adopt Recharts for the official chart and the official shadcn ToggleGroup, Popover and Dropdown Menu on Radix for the match filters). Match filters keep one clear hierarchy: the market is the primary choice (tray with the sliding lime pill); league and period are quieter secondary toggles with a single signal: the active option turns bold on a neutral fill, with no tray, ring or underline. Each filter group is a single-choice toggle group whose options are buttons with aria-pressed, never tabs. From 1024px the market, period, Simple/PRO switch and date share one 64px top bar and the league group lives in the sidebar; below that, one scrolling row holds the market, a More filters popover with league and period, and the date menu. The date is a menu of the days the data has, not a calendar. Dropdown menus are typography only: condensed 1.25rem uppercase options with no fills or borders, the chosen one heavier and marked with a small accent dot, and the menu opens over its trigger. The More filters popover is a single 60px bar that wraps to two lines on narrow screens. Menus and popovers have no border: the raised surface and one soft shadow separate them. `meta.json` is preloaded with the HTML and carries a per-day Pick/Value signal index, so the Top 5 can show its empty state without waiting for the five market files and never shows "no pick" before it knows (measured: mobile LCP with real throttling 6,982 → 4,770 ms on a day without picks).

## Do's and Don'ts

- Do keep navy surfaces with one lime accent; do document both Dark and Light values.
- Do use `JetBrains Mono` (`.num`) for odds, lines and percentages, and `.mono-nums` for every other figure.
- Do verify Dark, Light, 360px and 1280px before shipping UI changes.
- Do keep localStorage keys unchanged (`edge_quant_theme`, `edge_quant_tracked_picks_v2`, `edge_quant_bankroll_v2`, `edge_quant_ladder_v1`, `edge_quant_quiniela_ballot_v1`, `edge_quant_view_mode_v1`, `edge_quant_welcome_dismissed_v2`).
- Don't use Inter, cream/orange palettes, serif plus grotesk pairings, or purple-neon glow as the main look.
- Don't use lime as text color on Light surfaces; use `#3F6212`.
- Don't add fake dashboards, placeholder numbers or decorative stock imagery.
- Don't animate diagonally, add image parallax or cursor-follow reveals.

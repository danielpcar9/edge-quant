---
version: alpha
name: ODDSLOCK 利確
description: Midnight-navy and lime design system for ODDSLOCK, a sports edge-and-CLV dashboard. Dark is the default theme, Light is fully supported.
colors:
  primary: "#C8F135"
  on-primary: "#090A0D"
  secondary: "#2DD4BF"
  tertiary: "#8B5CF6"
  neutral: "#060A14"
  dark-canvas: "#060A14"
  dark-base: "#080C18"
  dark-surface: "#10192E"
  dark-surface-hover: "#162340"
  dark-inset: "#0B1224"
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
  light-positive-tint: "#CCFBF1"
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
    lineHeight: 0.95
    letterSpacing: -0.01em
  display-section:
    fontFamily: Barlow Condensed
    fontSize: 2rem
    fontWeight: 700
    lineHeight: 1
    letterSpacing: 0em
  heading-lg:
    fontFamily: Space Grotesk
    fontSize: 1.25rem
    fontWeight: 700
    lineHeight: 1.3
  heading-md:
    fontFamily: Space Grotesk
    fontSize: 1rem
    fontWeight: 600
    lineHeight: 1.4
  body-md:
    fontFamily: Space Grotesk
    fontSize: 0.875rem
    fontWeight: 400
    lineHeight: 1.55
  body-sm:
    fontFamily: Space Grotesk
    fontSize: 0.75rem
    fontWeight: 400
    lineHeight: 1.5
  label-ui:
    fontFamily: Space Grotesk
    fontSize: 0.75rem
    fontWeight: 600
    lineHeight: 1.2
    letterSpacing: 0.01em
  mono-metric:
    fontFamily: JetBrains Mono
    fontSize: 1.5rem
    fontWeight: 700
    lineHeight: 1.1
    fontFeature: "\"tnum\" 1"
  mono-table:
    fontFamily: JetBrains Mono
    fontSize: 0.8125rem
    fontWeight: 500
    lineHeight: 1.4
    fontFeature: "\"tnum\" 1"
  mono-label:
    fontFamily: JetBrains Mono
    fontSize: 0.6875rem
    fontWeight: 600
    lineHeight: 1.2
    letterSpacing: 0.14em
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
    rounded: "{rounded.xl}"
    padding: "{spacing.lg}"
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
  badge-pick:
    backgroundColor: "{colors.dark-inset}"
    textColor: "{colors.dark-positive}"
    typography: "{typography.mono-label}"
    rounded: "{rounded.full}"
  badge-valor:
    backgroundColor: "{colors.dark-inset}"
    textColor: "{colors.dark-warning}"
    typography: "{typography.mono-label}"
    rounded: "{rounded.full}"
  badge-negative:
    backgroundColor: "{colors.dark-inset}"
    textColor: "{colors.dark-negative}"
    typography: "{typography.mono-label}"
    rounded: "{rounded.full}"
  surface-light-card:
    backgroundColor: "{colors.light-surface}"
    textColor: "{colors.light-text-primary}"
    typography: "{typography.body-md}"
    rounded: "{rounded.xl}"
    padding: "{spacing.lg}"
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
    backgroundColor: "{colors.light-positive-tint}"
    textColor: "{colors.light-positive-ink}"
    typography: "{typography.mono-label}"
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
    rounded: "{rounded.xl}"
    padding: "{spacing.lg}"
  badge-info:
    backgroundColor: "{colors.dark-inset}"
    textColor: "{colors.dark-info}"
    typography: "{typography.mono-label}"
    rounded: "{rounded.full}"
  badge-sharp:
    backgroundColor: "{colors.dark-inset}"
    textColor: "{colors.dark-sharp}"
    typography: "{typography.mono-label}"
    rounded: "{rounded.full}"
  page-light:
    backgroundColor: "{colors.light-canvas}"
    textColor: "{colors.light-text-primary}"
    typography: "{typography.body-md}"
  card-light-hover:
    backgroundColor: "{colors.light-surface-hover}"
    textColor: "{colors.light-text-secondary}"
    typography: "{typography.body-md}"
    rounded: "{rounded.xl}"
    padding: "{spacing.lg}"
  card-light-inset:
    backgroundColor: "{colors.light-inset}"
    textColor: "{colors.light-accent-ink}"
    typography: "{typography.body-sm}"
    rounded: "{rounded.md}"
    padding: "{spacing.md}"
  badge-negative-light:
    backgroundColor: "{colors.light-surface}"
    textColor: "{colors.light-negative}"
    typography: "{typography.mono-label}"
    rounded: "{rounded.full}"
  badge-valor-light:
    backgroundColor: "{colors.light-surface}"
    textColor: "{colors.light-warning}"
    typography: "{typography.mono-label}"
    rounded: "{rounded.full}"
  badge-info-light:
    backgroundColor: "{colors.light-surface}"
    textColor: "{colors.light-info}"
    typography: "{typography.mono-label}"
    rounded: "{rounded.full}"
  badge-sharp-light:
    backgroundColor: "{colors.light-surface}"
    textColor: "{colors.light-sharp}"
    typography: "{typography.mono-label}"
    rounded: "{rounded.full}"
---

# ODDSLOCK 利確

Machine-readable twin of `frontend/DESIGN_SYSTEM.md`. Runtime implementation lives in `frontend/src/index.css` (Tailwind CSS v4, CSS-first `@theme` plus `:root` / `:root[data-theme="light"]` tokens). When tokens change, update all three.

## Overview

ODDSLOCK is a sports analytics dashboard that surfaces lines with an edge before the market closes, with real model data and an audit trail (CLV). The personality is calm, precise and a little cinematic: a midnight-navy canvas, one electric lime accent, dense numeric tables and large condensed headlines. It should feel like a trading terminal built by people who care about type, not like a generic dark template.

Dark is the default theme; Light is a first-class theme with the same hierarchy. Brand name is **ODDSLOCK 利確** (never the legacy name).

## Colors

The palette is navy surfaces with a single lime accent. Lime is reserved for primary actions, the active nav item, the headline emphasis and positive-edge highlights.

- **Primary (#C8F135):** Lime for CTAs, focus ring and key emphasis. Text on lime is always `on-primary` (#090A0D).
- **Secondary (#2DD4BF):** Teal for gains, wins and positive deltas.
- **Tertiary (#8B5CF6):** Violet for sharp-money and reverse-line-movement markers only.
- **Neutral (#060A14):** The Dark canvas. Surfaces step up through `#080C18`, `#10192E`, `#162340`; inset wells use `#0B1224`.
- **Semantic:** rose `#FB7185` loss, amber `#FDE68A` value/warning, sky `#38BDF8` first-half/info.
- **Light theme:** canvas `#EDF2F8`, white surfaces, ink `#0B1224`. Lime becomes a fill with dark text (`#C8F135` / `#090A0D`) and an olive ink `#3F6212` for lime-colored text, because lime text on white fails contrast.

Every new color must be readable (WCAG AA) in both themes.

## Typography

Three families, no exceptions. **Never use Inter** (or Roboto/Arial/system as a design choice).

- **Barlow Condensed:** hero and section headlines, uppercase, heavy weight, tight tracking.
- **Space Grotesk:** all UI text, titles, buttons, body copy.
- **JetBrains Mono:** every number that people compare: odds, probabilities, edge, money, tables, kickers. Always with tabular numerals (`.mono-nums`).

Body text stays at 0.875rem or larger on mobile; inputs are 16px on mobile to prevent iOS zoom.

## Layout

Mobile-first at 360px: no horizontal overflow (`scrollWidth === innerWidth`), touch targets of at least 44px, one clear column. At 1280px content centers with a 1280px max width and signal cards switch to a three-column grid through container queries. One section per screen on the landing page, equal edges, generous space between sections.

## Elevation & Depth

Depth is layered far / mid / close: ambient grid and glow behind, cards in the middle, interactive chips and numbers in front. Cards use a navy surface, a 1px border (`rgba(148,163,184,0.15)`) and a soft shadow; inset wells sit below the card surface. `backdrop-filter` is used only from 640px up to keep 60fps on small phones. In Dark mode, raised layers (toasts, modals, drawer, popovers) get a lighter surface (`#18233F`) and an inner top highlight instead of drop shadows, which barely show on navy. Borders use alpha tokens (white alpha in Dark, black alpha in Light) so they adapt to both themes.

## Shapes

Rounded but not bubbly: 0.5rem for chips and inputs, 0.75rem for inset wells, 1.5rem for cards, fully rounded pills for buttons, badges and segmented controls. Nested cards use concentric radii: inner radius = outer radius − padding (minimum 6px).

## Motion & Micro-interactions

Subtle and fast, every visual response starts immediately and finishes under 400ms, optimistic before any cloud sync. A confirmed action (follow, save, vote, start the ladder) pulses the same button: it grows and settles in about 320ms, never swapping to another element or a "saved" label. Frequent actions (follow, save, switching tabs) pulse and wipe less each time they are repeated; rare actions (starting the ladder, sharing) keep the full pulse plus a lime ring. State icons crossfade with a short blur. Cards, the signal detail and modals enter with a mask wipe, not a plain fade. Scroll edges of tabs, the carousel and the detail drawer stretch with resistance and spring back. When a signal detail or a modal is open, everything else dims so only one element is lit. Model numbers never count or animate. All motion respects `prefers-reduced-motion` (no scale, mask or rubber band; color change only). No diagonal entrances, no image parallax, no custom cursor effects.

## UX Rules

Text before assets: team names, lines, totals and fair prices render immediately; team logos show an abbreviation badge in the team color until the image loads, never a blank gap. Undo, not confirm: unfollowing, removing a pick or ladder step, and changing a quiniela answer show a toast with "Deshacer"; confirmations are only for irreversible deletes. Tables highlight only what differs: only actionable edges get color. Buttons say what they do ("Seguir ATL +3.0", "Iniciar reto escalera"). Inputs show the expected format before any error (odds "-110", amounts with a "$" prefix and "$100" hint). Every focusable element shows a visible lime focus ring that is never clipped. Hover, disabled, placeholder and text over images keep at least 4.5:1 contrast in both themes. On mobile, wide tables keep their first column fixed.

Mobile navigation is a floating dark pill centered above the bottom edge (12px gap plus safe area), never a full-width bar. It holds Partidos, Mis picks, Quiniela and Auditoría with neon line icons: a lime bolt with a ball, a cyan ticket with a check, a gold trophy, and a purple chart with a cyan magnifier. The active destination lights its icon and label in its neon color with a glowing underline; the others stay dimmed. The pill stays dark in Light mode so the neon keeps its contrast, and page content always has enough bottom space to scroll above it.

## Voice & Content Strategy

Spanish, short and plain. Say what the user can do with money: "Apuesta sugerida", "Si ganas", "Cuota", "Dinero inicial". Avoid trader jargon in user-facing copy (Kelly, EV+, P&L, ROI, bankroll) unless the page is the methodology page. Show only real data; when there is none, show a dashed teaser that explains what will appear.

## Components

Tokens below back the component pairs checked by `design.md lint` (contrast): primary and secondary buttons, surface and inset cards, muted text on cards, verdict badges (Pick teal, Valor amber, negative rose) and their Light counterparts. Buttons are 44px tall pills. Signals live in a single Modelo vs Mercado table; a row (or a Top 5 card) opens one detail sheet, a bottom sheet on mobile and a right side panel from 1024px. The sheet starts with a summary (verdict, book and odds, stake, kickoff, signals, follow, share), then shows the seven detail tabs in a 4 + 3 grid. Focus is trapped while it is open and returns to the opener when it closes, and the rest of the page is inert and dimmed. The same component, as a centered dialog from 640px, holds settings that are already set (bankroll, stake calculator), so they stay off the page. Summary KPIs sit in two-column inset cells (four from 1024px). Top 5 cards show probability, value and line movement (opening, current, model) with the official shadcn/ui Chart on Recharts 3.8.0, tokenized for Dark and Light; the numbers are HTML and read first, the plots are decorative, static (no animation) and described by a caption, and negatives are hatched as well as colored, and a money amount is never truncated: if it does not fit, the target amount wraps to its own line. Third-party patterns (shadcn/ui, Aceternity) are rewritten from scratch onto these tokens; a new dependency needs its gzip weight justified. The JS budget is 561 KiB gzip (Daniel's decisions to adopt Recharts for the official chart and the official shadcn ToggleGroup, Popover and Dropdown Menu on Radix for the match filters). Match filters keep one clear hierarchy: the market is the primary choice (tray with the sliding lime pill); league and period are quieter secondary toggles (no tray, active option raised with an inset surface, ring and a 2px accent underline). Each filter group is a single-choice toggle group whose options are buttons with aria-pressed, never tabs. From 1024px league and period sit inline and the date sits apart on the right; below that, one scrolling row holds the market, a More filters popover with league and period, and the date menu. The date is a menu of the days the data has, not a calendar. `meta.json` is preloaded with the HTML and carries a per-day Pick/Value signal index, so the Top 5 can show its empty state without waiting for the five market files and never shows "no pick" before it knows (measured: mobile LCP with real throttling 6,982 → 4,770 ms on a day without picks).

## Do's and Don'ts

- Do keep navy surfaces with one lime accent; do document both Dark and Light values.
- Do use `JetBrains Mono` with tabular numerals for every figure.
- Do verify Dark, Light, 360px and 1280px before shipping UI changes.
- Do keep localStorage keys unchanged (`edge_quant_theme`, `edge_quant_tracked_picks_v2`, `edge_quant_bankroll_v2`, `edge_quant_ladder_v1`, `edge_quant_welcome_dismissed_v2`).
- Don't use Inter, cream/orange palettes, serif plus grotesk pairings, or purple-neon glow as the main look.
- Don't use lime as text color on Light surfaces; use `#3F6212`.
- Don't add fake dashboards, placeholder numbers or decorative stock imagery.
- Don't animate diagonally, add image parallax or cursor-follow reveals.

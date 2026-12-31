# ODDSLOCK `利確` — Design System & Figma MCP Rules

> **Living Document:** Fuente de verdad del sistema de diseño de **ODDSLOCK `利確`** (`frontend/`) para diseño UX/UI, Figma MCP (`Figma ↔ Código`) y evolución de componentes. Actualizar este archivo cada vez que cambien tokens, primitivas o patrones visuales.

---

## 1. Definición de Tokens (`Token Definitions`)

Todos los tokens viven en una sola fuente de verdad CSS en `frontend/src/index.css` (**Tailwind CSS v4** CSS-first, sin `tailwind.config.js` ni Style Dictionary).

### 1.1 Bloque `@theme` (`frontend/src/index.css`)
```css
@theme {
  --font-display: "Space Grotesk", system-ui, -apple-system, sans-serif;
  --font-condensed: "Barlow Condensed", "Space Grotesk", system-ui, -apple-system, sans-serif;
  --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, monospace;

  --color-bg-base: #080C18;
  --color-surface: #10192E;
  --color-surface-hover: #162340;
  --color-accent-lime: #C8F135;
  --color-accent-violet: #8B5CF6;
  --color-text-primary: #F8FAFC;
  --color-text-muted: #64748B;
  --color-text-secondary: #8B9BB8;
}
```

### 1.2 Tokens Semánticos Dual-Theme (`Dark` default + `Light`)
Definidos en `:root`, `:root[data-theme="light"]` y `@supports (color: light-dark(...))` en `frontend/src/index.css`:

| Categoría | Token CSS | Dark Mode (Default) | Light Mode (`[data-theme="light"]`) | Variable Figma |
| --- | --- | --- | --- | --- |
| **Canvas / Superficie** | `--bg-canvas` | `#060A14` | `#EDF2F8` | `surface/canvas` |
| | `--bg-surface` | `#10192E` | `#FFFFFF` | `surface/card` |
| | `--bg-surface-hover` | `#162340` | `#F8FAFC` | `surface/card-hover` |
| | `--card-inset` | `#141E36` | `#F8FAFC` | `surface/inset` |
| | `--surface-raised` | `#18233F` | sin definir (usa `--bg-surface`) | `surface/raised` |
| | `--seg-tray-bg` | `#0D1426` | `#E2E8F0` | `control/tray` |
| **Texto** | `--text-primary` | `#F8FAFC` | `#0B1224` | `text/primary` |
| | `--text-secondary` | `#CBD5E1` | `#334155` | `text/secondary` |
| | `--text-muted` | `#8B9BB8` | `#475569` | `text/muted` |
| **Marca** | `--accent-ink` / `--brand-check` | `#C8F135` | `#3F6212` / `#4D7C0F` | `brand/lime-ink` |
| | CTA Primary Fill | `#C8F135` (`text-[#080C18]`) | `#C8F135` + borde oliva | `brand/lime-fill` |
| **Semánticos** | `--chart-pos` (Teal / Ganancia) | `#2DD4BF` | `#0D9488` | `semantic/positive` |
| | `--chart-neg` (Rose / Pérdida) | `#FB7185` | `#E11D48` | `semantic/negative` |
| | Warning (Amber) | `#FDE68A` / `#FCD34D` | `#92400E` / `#D97706` | `semantic/warning` |
| | Info / 1H (Sky) | `#38BDF8` | `#0369A1` | `semantic/info` |
| | RLM / Sharp (Violet) | `#8B5CF6` / `#C4B5FD` | `#7C3AED` / `#6D28D9` | `semantic/sharp` |
| **Bordes** | `--surface-border` | `rgb(255 255 255 / 0.13)` | `rgb(0 0 0 / 0.11)` | `border/subtle` |
| | `--surface-border-strong` | `rgb(255 255 255 / 0.28)` | `rgb(0 0 0 / 0.24)` | `border/strong` |
| **L10 (`MiniL10Bars`)** | `--top5-chart-pick` / `--top5-chart-neg` | `#C8F135` lleno / `#FB7185` hueco | `#65A30D` lleno / `#E11D48` hueco | `data/l10-*` |
| **Nuestra lectura** | `--read-pick` (lado lima) | `#C8F135` | `#84CC16` | `chart/side-pick` |
| | `--read-other` (otro lado) | `#334155` | `#CBD5E1` | `chart/side-other` |
| | `--read-marker` (línea de mercado) | `#F8FAFC` | `#0B1224` | `chart/marker-market` |

### 1.3 Tipografía (`frontend/index.html`)
- **UI & Títulos:** `Space Grotesk` (`400–700`).
- **Titulares Hero / Impacto:** `Barlow Condensed` (`600–800`, `.hero-landing-title` en `uppercase`).
- **`JetBrains Mono` solo para cuotas, líneas y porcentajes** (`+1.5`, `-115`, `55.6%`, `+2.4 pts`) con la clase `.num`. Etiquetas, horas, conteos y montos en pesos usan `.mono-nums` = `Space Grotesk` + `tabular-nums` (columnas alineadas, sin mono). Nunca `font-mono` en texto.
- **Escala de 5 pasos (únicos tamaños permitidos, mínimo 11px):** `text-caption` 11 · `text-small` 13 · `text-body` 15 · `text-title` 20 · `text-display` 28. Los `text-xs…text-9xl` de Tailwind están desactivados (`--text-*: initial`), así que no compilan. Texto SVG dentro de un `viewBox` escalable usa `useSvgPxScale` para medir 11px reales. Excepciones: inputs a 16px en dispositivos táctiles (`pointer: coarse`) para que iOS no haga zoom, y el nombre en la portada (`.landing-hero-title`: 72 / 96 / 88 desde 1024 / 128px desde 1280), reservado solo para ese titular.
- **Área táctil:** todo control (`button`, `a[href]` fuera de texto corrido, `[role=tab|option|menuitem|switch]`, inputs, `select`, `summary`) mide ≥ 44×44 px en todas las resoluciones (`--target-size`). Íconos chicos usan `.icon-button`, cuyo `::after` centra un área de ≥ 44×44 sin cambiar el tamaño visual. No usar `min-h-[<44px]` en controles.

### 1.4 Invariantes de Tema y Persistencia
- Anti-FOUC síncrono en `frontend/index.html` + `frontend/src/utils/theme.ts`.
- **Nunca renombrar** las llaves `localStorage`: `edge_quant_theme`, `edge_quant_tracked_picks_v2`, `edge_quant_bankroll_v2`, `edge_quant_ladder_v1`, `edge_quant_welcome_dismissed_v2`, `edge_quant_view_mode_v1`.
- Todo componente nuevo debe tener contraste WCAG AA en **Dark** y **Light** mode (usar `var(--*)` o utilidades cubiertas en `:root[data-theme="light"]` de `frontend/src/index.css`).

---

## 2. Biblioteca de Componentes (`frontend/src/components/`)

22 componentes funcionales React 19 + TypeScript (custom ligero, sin UI kits pesados ni Storybook):
- **Chrome & Marca:** `BrandMark.tsx`, `ThemeToggle.tsx`, `InstallAppButton.tsx`, `AmbientGrid.tsx`, `DayFilterDropdown.tsx` (Dropdown Menu de shadcn, §6.5).
- **Señales & Visualización:** `HeroMetrics.tsx`, `TopFiveCarousel.tsx`, `ProjectionsTable.tsx`, `SignalDetailsPanel.tsx`, `LineAxis.tsx`, `ProbabilityBridge.tsx`, `MiniL10Bars.tsx`, `MoneySplitBar.tsx`, `PillarDots.tsx`, `AnimatedNumber.tsx`, `DashedTeaserCard.tsx`, `TeamLogo.tsx`, `ShareSignalButton.tsx`.
- **Detalle de señal · Nuestra lectura (`components/signal-detail/`):** `DetailHeader.tsx` (logos, hora, chips de línea y total), `ReadScoreBar.tsx` (marcador justo, % de victoria y precio justo con barra dividida), `ReadDistribution.tsx` + `MarginHistogram.tsx` (distribución exacta del modelo con marcadores Mercado / Nuestra y toggle Spread/Total), `AltLinePricer.tsx` (slider de líneas alternas, % y precio justo por lado, Seguir línea alterna) y `ProjectedBoxScore.tsx`. Todo número sale de la señal: la matemática vive en `utils/lineModel.ts` (la misma de Calc. MX, paridad ≤ 0.05 pp con el backend en NFL/NBA, ver `tests/lineModel.test.mjs`) y el total del mercado llega de la señal hermana con `hooks/useSiblingSignal.ts`. Tabs del detalle (scroll horizontal): Nuestra lectura · Jugadas de valor · Lesiones · Box score · Matchup (solo si la señal trae `home_matchup`/`away_matchup`) · Mercado · Calc. MX. Clases `.read-*` en `index.css`. `ReadScoreBar` y `ProjectedBoxScore` muestran el **marcador del modelo puro** (`moneyline.model_*_pts`, vía `projectedScore` en `utils/matchupStats.ts`, con respaldo al simulado mezclado con el mercado en exports viejos); las probabilidades de victoria siguen mezcladas con la línea (`market_weight_pct`).
- **Detalle · Matchup por unidad (`signal-detail/MatchupPanel.tsx`, `utils/matchupStats.ts`):** ataque de un equipo vs defensa rival (toggle `.read-seg`), puntaje 0–100 (`50 + media(pct_ataque − pct_defensa) / 2`, 50 = parejo), resumen por grupo, filas con valor + percentil de liga (100 = mejor, tonos `--mu-hi/--mu-mid/--mu-lo`), barra divergente desde el centro (`--mu-off-fill` / `--mu-def-fill`) y etiqueta de ventaja (`Parejo` si |gap| < 5). Clases `.mu-*` con container query: < 520 px dos líneas por fila (etiqueta + ventaja / ataque · barra · defensa), ≥ 520 px una línea. Tokens `--mu-*` definidos para Dark y Light.
- **Superficies y gráficas (propuesta rama `claude/redesign-aceternity`):** `DetailSheet.tsx` (hoja de detalle y diálogo, §6.7), `CloudNotice.tsx` (aviso único «Modo local activo», §6.7), `TopFiveCharts.tsx` (`TopFiveLineChart`, `TopFiveProbChart`, `TopFiveValueChart`; `TopFiveLineChart` reemplaza a `LineAxis` en la tarjeta del Top 5). Primitivas shadcn/ui (MIT) sobre Radix para filtros: `ui/toggle-group.tsx` (ToggleGroup single con `aria-pressed`), `ui/popover.tsx`, `ui/dropdown-menu.tsx` (§6.5); `ui/utils.ts` comparte `cn`. Las tres gráficas se dibujan con HTML y CSS (`.t5-*`, §6.7). `LineAxis.tsx` sigue disponible para otras vistas.
- **Vistas de Dominio:** `MyPicksSection.tsx`, `LadderChallengeSection.tsx`, `QuinielaSection.tsx`, `ClvAuditSection.tsx`, `ClvPickBars.tsx`, `EdgeAxis.tsx`, `FilterMenu.tsx`, `HowItWorksPage.tsx`.
- **Marcador en vivo (Mis picks):** `LivePickScore.tsx` — píldora rose «● En vivo» + reloj ESPN en español (`liveDetailEs`), marcador `MIA 94 – 113 IND` (mono solo en cifras), 1H cuando aplica y estado contra la línea en teal (va ganando) / rose (va perdiendo) / neutro, marcado «provisional»; `aria-live="polite"`. Datos de `hooks/useLiveScores.ts` (polling 30 s solo con pestaña visible y picks pendientes iniciados hace < 8 h) y lógica pura en `utils/liveScores.ts` (`matchPickToEvent`, `livePickStanding`, comparte `scorePickAgainst` con la calificación oficial). Sin datos se conserva «Esperando marcador final (automático)».

---

## 3. Stack & Build (`frontend/package.json`)

- **UI / Lenguaje:** React `19.3`, TypeScript `~7.0`, Vite `8.3`.
- **Estilos / Animación / Íconos:** Tailwind CSS `4.3` (`@tailwindcss/vite`), Framer Motion `14.14` (`<MotionConfig reducedMotion="user">`), `lucide-react` `1.77`.
- **Calidad:** `oxlint` (`npm run lint`), `tsc -b`, `VITE_STATIC_MODE=true npm run build`.
- **Hosting:** Cloudflare Workers + Assets + KV (`frontend/worker/index.ts`).

---

## 4. Assets, Logos y CDNs

- **PWA & Estáticos:** `frontend/public/` (`favicon.svg`, `manifest.webmanifest`, `sw.js`, `_headers`, `icons/`, `data/*.json`).
- **Logos deportivos oficiales (`frontend/src/utils/teamLogos.ts` + `TeamLogo.tsx`):**
  - **NBA:** `cdn.nba.com` SVG → fallback ESPN `500-dark` → ESPN `500` → badge abreviado.
  - **NFL:** `static.www.nfl.com` SVG → fallback ESPN `500-dark` → ESPN `500` → badge.
  - **NHL:** `assets.nhle.com` SVG → fallback ESPN `500-dark` → ESPN `500` → badge.
    En Light, Lightning y Maple Leafs (blancos en `_dark.svg`) usan `_light.svg` por CSS (`content: url()`), 0 B de JS. Revisados los 94 SVG oficiales (30 NBA, 32 NFL, 32 NHL) a 40 px en Dark y Light.
- **LCP / Imagen:** `width`/`height` explícitos, `decoding="async"`, nunca combinar `fetchPriority="high"` con `loading="lazy"`.

---

## 5. Sistema de Íconos

- **Primario:** `lucide-react` (imports nombrados individuales; siempre `aria-hidden="true"` cuando son decorativos).
- **Marca:** `BrandMark` (`viewBox="0 0 64 64"`, enlazado a `--brand-ring` / `--brand-check`).
- **Tamaños estándar:** `h-3.5 w-3.5` (pills/badges), `h-4 w-4` (controles/nav), `h-5 w-5` (títulos). Botones de solo-ícono usan `.icon-button` (hit-area expandida).
- **Regla Figma → Código:** mapear íconos genéricos a `lucide-react`; reservar SVG custom solo para `BrandMark` y gráficas de datos.

---

## 6. Metodología CSS, Responsividad y Accesibilidad

- **CSS Moderno:** Container Queries (`.signal-card` → grid 3 cols en `720px`), Scroll-Driven Animations (`animation-timeline: scroll()/view()`), `scroll-state` en `.top-bar`, `backdrop-filter` solo `sm:` (`>= 640px`) para mantener 60fps en `360px`.
- **Mobile-first (`360px`):** `scrollWidth === innerWidth` (`overflowX: false`), touch targets `>= 44px`, inputs `>= 16px` (`text-base sm:text-sm`) para evitar zoom automático en iOS.
- **Accesibilidad:** `prefers-reduced-motion`, `prefers-contrast: more`, `forced-colors: active`, `:focus-visible` con `2px solid var(--accent-focus)`.

---

## 6.1 Micro-interacciones (`src/utils/motionFrequency.ts`, `src/components/MorphIcon.tsx`, `src/hooks/useRubberBand.ts`, `src/components/RubberScroll.tsx`, bloque *Micro-interacciones* de `index.css`)

Solo frontend; ninguna cifra del modelo se anima (EV, ROI, CLV y unidades del modelo se muestran fijas). Todo el feedback empieza en el mismo tick y termina en < 400 ms; el estado local es optimista y el sync con Firebase llega después.

| Principio | Implementación | Dónde |
| --- | --- | --- |
| 1. Pulso de éxito | `primeSuccessPulse(action)` fija `--mi-pulse-peak` y el MISMO botón recibe `.btn-overshoot-pop` / `.mi-pulse` (`mi-success-pulse`, 320 ms). Nunca se cambia por otro elemento ni por un texto de «guardado». | Seguir (Top 5, tabla, cajón, línea alterna), Elegir escalón, Iniciar reto, voto de quiniela |
| 2. Ícono con crossfade + blur | `<MorphIcon stateKey>` superpone ambos estados (`.mi-morph`, ≤ 220 ms, blur 4 px escalado por frecuencia). | Seguir/Siguiendo, compartir, copiar, tema, tabs de Mis picks, pastilla de navegación inferior |
| 3. Rubber band | `useRubberBand(ref, {axis})` / `<RubberScroll>`: rueda/trackpad y táctil en los bordes con resistencia tipo iOS (máx. 56 px) y muelle de 420 ms; mueve hijos con `translate` (no pisa `transform` de Framer) y pone `overscroll-behavior: none` en ese eje. | Carrusel Top 5, tabs del detalle, scroll del cajón de detalle |
| 4. Reveal con máscara | `.mi-reveal` (wipe vertical), `.mi-reveal-inline` / `.mi-tab-reveal` (wipe lateral), `clipPath` de Framer en modales/cajón; fill `backwards` para que la máscara desaparezca al terminar y no recorte sombras. | Tarjetas Top 5, panel de detalle, filas de Mis picks, tarjetas de quiniela, popover de compartir, AuthModal, cajón |
| 5. Escenificar el foco | `.stage-root:has(.stage-focus)` atenúa todo `.stage-dimmable` que no contenga el foco; barras fijas usan `.stage-dimmable-chrome` (se atenúan los hijos, el fondo sigue opaco). Modales: `.stage-modal-open` + scrim. | Detalle inline (Top 5 y tabla móvil), cajón de escritorio, AuthModal |
| 6. Frecuencia de uso | `consumeMotionIntensity` (sessionStorage `oddslock_motion_freq_v1`): frecuentes 1 → 0.78ⁿ (piso 0.3), pico 1.08 → 1.025; raras (`ladder-start`, `share`) siempre 1.11 + anillo lima (`.mi-pulse-rare`). Tabs: `primeTabSwitch()` acorta `--mi-tab-dur` de 380 ms a ~170 ms. | Todas las anteriores |
| 7. Ley de Fitts | `.mi-thumb-cta` (48 px en < 640 px) y `.mi-thumb-cta-block` (48 px + ancho completo). | Seguir, Elegir escalón, Iniciar reto escalera, Seguir de línea alterna |
| 8. Ley de Hick | Se quitó el botón «Calc. MX» duplicado de la tarjeta Top 5 y del encabezado del cajón: Calc. MX vive como tab del detalle (una sola ruta). | Top 5, cajón de la tabla |

`prefers-reduced-motion: reduce`: sin escalas, máscaras, rubber band ni blur (MorphIcon solo cruza opacidad; la atenuación de foco cambia sin transición). Pruebas: `node --test frontend/tests/microInteractions.test.mjs`.

## 6.2 Reglas UX (`src/utils/notify.ts`, `src/utils/followLabel.ts`, `src/components/FieldHint.tsx`, `src/components/TeamLogo.tsx`, bloque *UX tips* de `index.css`)

Solo frontend; no cambia el modelo, los datos ni la lógica de negocio.

| Regla | Implementación | Dónde |
| --- | --- | --- |
| 1. Texto antes que assets | `TeamLogo` pinta al instante una insignia con la abreviatura y el color del equipo (`.team-logo-badge`); el `<img>` se superpone con `opacity: 0` hasta `onLoad` (`data-loaded`). Nombre, línea, total y precio justo nunca esperan una imagen. | Top 5, tabla Modelo vs Mercado, detalle, Mis picks |
| 2. Deshacer, no confirmar | Toast con «Deshacer» (`UNDO_LABEL`, `UNDO_DURATION_MS = 6000`) vía `onNotify`. Sin pop-ups para: dejar de seguir, quitar pick, quitar escalón, cerrar reto, cambiar/quitar respuesta o pregunta de quiniela, restaurar semana. La confirmación queda solo para lo irreversible. | `App.tsx`, `MyPicksSection`, `LadderChallengeSection`, `QuinielaSection` |
| 3. Resaltar solo diferencias | Las jugadas accionables van en tarjeta (`.gap-card`) con la ventaja en lima o rosa; el resto queda en renglones planos con barra neutra (`EdgeAxis tone="neutral"`). Un motivo para no apostar solo se escribe si dice algo (línea o dinero en contra, lesión). | `ProjectionsTable` |
| 4. Botones descriptivos | `followButtonLabel(signal, tracked)` → «Seguir ATL +3.0», «Siguiendo Over 48.5 1H», «Seguir ATL ML»; «Iniciar reto escalera», «Cancelar reto», «Confirmar momio», «Ver detalles», «Ver detalle →». | Top 5, tabla, cajón, Mis picks, Reto Escalera |
| 5. Formato por adelantado | `<FieldHint hint error>` bajo cada campo: momio `Formato americano: -110 o +150` (placeholder `-110`), montos con prefijo `$` (`.money-field`) y pista `En pesos: $100`; el error (`role="alert"`, `.field-error`, `.input-invalid`) aparece solo con un valor inválido. | Momio por confirmar, Reto Escalera (monto inicial, objetivo, escalón) |
| 6. Foco visible | `:where(input, select, textarea):focus-visible` con anillo `--accent-focus`; offsets internos en carrusel, tabs del detalle, tabla y diálogos para que el anillo no se recorte; el carrusel desplaza la tarjeta enfocada a la vista. | Tabs, modales, tarjeta y panel de detalle |
| 7. Contraste por estado | Hover, deshabilitado, placeholder y texto sobre imagen ≥ 4.5:1 en Dark y Light (`.top5-cta-secondary` Light → `#365314`; error `#FDA4AF` Dark / `#BE123C` Light). | Global |
| 8. Tablas en móvil | Las tablas `.flat-table` se vuelven renglones de dos o tres líneas en < 768 px, sin scroll horizontal. Box score proyectado: `.read-table-scroll` deja «Equipo» fija con fondo `--card-inset` y región desplazable enfocable. | `ProjectionsTable`, `ClvAuditSection`, `ProjectedBoxScore` |

Pruebas: `node --test frontend/tests/uxTips.test.mjs`.

## 6.3 Navegación inferior móvil: pastilla flotante neón (`src/components/NeonNavIcon.tsx`, bloque *Navegación inferior móvil* de `index.css`)

Móvil y tablet (< 1024 px); desde `lg` la navegación vive en la barra lateral (ver §6.6). Mismos destinos, nombres y orden: Partidos, Mis picks, Quiniela, Auditoría.

| Elemento | Especificación |
| --- | --- |
| Contenedor | `.neon-dock`: fijo, centrado, a `12px + safe-area` del borde inferior y 12 px de los lados. `.neon-dock-pill`: `min(100%, 420px)`, radio completo, padding 4 px, fondo opaco con degradado OKLCH `oklch(0.255 0.04 266) → oklch(0.205 0.035 266)` (Dark) / `oklch(0.31 0.04 266) → oklch(0.22 0.04 266)` (Light, sigue oscuro para conservar el neón) sobre un color sólido de respaldo, borde alpha `rgb(255 255 255 / 0.1)` / `rgb(0 0 0 / 0.2)`; en Dark la profundidad es un brillo interior (sin sombra proyectada). |
| Destinos | Rejilla de 4 columnas; cada botón ocupa 1/4 (82 × 60 px en 360 px, ≥ 44 px). Etiqueta Space Grotesk 11 px (`--text-caption`), 600; activa 700. |
| Iconos | SVG de línea 24 px, trazo 1.75, `--neon` / `--neon-2` por destino: Partidos rayo lima `#C8F135` + balón `#C7D2FE`; Mis picks boleto `#22D3EE` + palomita `#67E8F9`; Quiniela trofeo `#FBBF24`; Auditoría gráfica `#A78BFA` + lupa `#22D3EE`. |
| Activo | Icono al 100 % con glow (`drop-shadow` del color neón), etiqueta en su neón (`#C8F135`, `#67E8F9`, `#FCD34D`, `#C4B5FD`, todos ≥ 9:1) y línea de 22 × 2 px (degradado `in oklch` `--neon → --neon-2`) con glow bajo la etiqueta (indicador que no depende solo del color). |
| Inactivo | Icono al 50 % y `saturate(.55)`; etiqueta `#94A3B8` (7.6:1); hover sube a 78 % / `#CBD5E1`. |
| Foco y movimiento | `:focus-visible` anillo lima interior; transiciones de color/opacidad 180 ms solo con `prefers-reduced-motion: no-preference`; el icono cambia con `MorphIcon`. |
| Espacio reservado | Footer `pb-[calc(7rem+safe-area)]`, `scroll-padding-bottom: 6.5rem`, toasts a `6rem + safe-area`: el final de la página y los CTA quedan por encima de la pastilla. |

Figma: pendiente de replicar en `DzGyjvwTurShNV5cqfB9aT` (la sesión MCP alcanzó el límite del plan Starter).

## 6.4 Trucos CSS (`src/hooks/useEdgeFade.ts`, bloque *TRUCOS CSS* de `index.css`)

Solo frontend: no cambia modelo, datos ni lógica.

| Truco | Regla |
| --- | --- |
| Radio concéntrico | `.cc-1` (tarjeta externa: `--cc-r`/`--cc-p`, 28/16 px; 36/24 px desde 640 px; detalle `.cc-detail` 28/14 → 32/20, fila móvil `.cc-detail-row` 22/10 → 26/14). `.cc-2` y `.read-card` dentro de `.cc-1`: `max(r − p, 6px)`. `.cc-3` y `.read-tile`: `max(r₂ − p₂, 6px)`. Se usa en el detalle (Top 5, tabla, drawer) y en el Reto Escalera. |
| Bordes alpha | Tokens `--line-1..4`: Dark `rgb(255 255 255 / .09 .13 .18 .28)`, Light `rgb(0 0 0 / .08 .11 .15 .24)`. `--surface-border`, `--divider-*` y los `border-white/*` remapeados apuntan a ellos. |
| Degradados OKLCH | `linear-gradient(… in oklch, …)` solo en la pastilla neón (fondo y subrayado) y en la barra de score de *Nuestra lectura* (lado del pick). La paleta existente **no** se migra a OKLCH. |
| Peso de icono = texto | `--icon-stroke` por peso de fuente: 400 → 1.5, 500 → 1.75, 600 → 2, 700 → 2.25, 800 → 2.5; aplica a `svg.lucide` dentro de botones, tabs y enlaces, y a los iconos de la pastilla (2 / 2.25 activo). |
| Bordes difuminados | `.edge-fade` + `useEdgeFade(ref)`: `mask-image` lineal de 40 px (28 px en tabs) solo en el lado con contenido oculto (`data-fade-start` / `data-fade-end`, tolerancia 8 px). Top 5 y tabs de Detalles. Transición solo con `prefers-reduced-motion: no-preference`. |
| Blur al cambiar icono | Todo intercambio de icono pasa por `MorphIcon` (sync en la nube, pausa del fondo animado, pastilla). |
| Profundidad en Dark | Superficies más claras en vez de sombras: `--card-inset #141E36`, `--surface-raised #18233F` (`.depth-raised`: toasts, modales, drawer, popover de compartir) y brillo interior `inset 0 1px 0`. Light conserva sus sombras. |
| 100dvh | `.modal-dvh` (`max-height: calc(100dvh − 1.75rem)`, 3 rem desde 640 px) y `.sheet-dvh` (`height: 100dvh`), con `100vh` como respaldo. |
| No usar | `mix-blend-mode: multiply` (no hay fotos de producto con fondo blanco). |

## 6.5 Filtros de Partidos: shadcn/ui con jerarquía Mercado > Liga · Periodo (`App.tsx`, `DayFilterDropdown.tsx`, `ui/toggle-group.tsx`, `ui/popover.tsx`, `ui/dropdown-menu.tsx`, bloque *Filtros* de `index.css`)

Mismos filtros, estados, conteos y resultados que antes (paridad medida en 24 combinaciones mercado × liga × periodo y 2 fechas: 0 diferencias en filas, conteos y fecha). Cambia la presentación, no la función.

| Regla | Detalle |
| --- | --- |
| Componente por control | Mercado, Liga y Periodo son filtros sobre la misma vista: **ToggleGroup `type="single"`** de shadcn (`@radix-ui/react-toggle-group`), nunca Tabs. «Más filtros» despliega *controles* (Liga y Periodo): **Popover** (`@radix-ui/react-popover`). La fecha solo elige entre los días que traen los datos (Hoy, Mañana, fechas concretas) más «Todas las fechas»: **Dropdown Menu** con `RadioGroup` (`@radix-ui/react-dropdown-menu`); sin Calendar ni Date Picker. Con un solo día, chip estático. |
| Jerarquía | **Mercado es la decisión principal** y se lee primero: bandeja `.filter-tray` con pastilla lima (`--color-accent-lime`, texto `--color-bg-base`) que se desliza con `layoutId` en 240 ms (salta con reduced-motion), 15 px en móvil y 20 px desde `md`. **Liga y Periodo son secundarios** (`variant="plain"`, `.filter-seg-option`): sin bandeja ni relleno lima, 15 px, `--text-secondary`; la activa sube a `--text-primary` en negrita sobre un relleno neutro de 36 px (`--seg-fill`: `--bg-surface-hover` en Dark, `--bg-surface` en Light, `--seg-tray-bg` sobre cromo blanco y `--bg-canvas` dentro de un Popover), sin anillo ni subrayado (no depende solo del color). La bandeja de Mercado va sin borde y mide lo mismo que sus opciones (44 px, 48 px desde `md`). |
| Escritorio (≥ 1024 px) | Una fila: Mercado · filete · Periodo (`.filter-secondary-inline`); a la derecha Simple/PRO y la fecha. La liga vive en la barra lateral (§6.6). «Más filtros» no se muestra. |
| Móvil y tablet (< 1024 px) | Una sola fila con scroll (`.filter-rail` + `.edge-fade`): Mercado + «Más filtros» (Popover con Liga y Periodo) + fecha a la derecha. Nunca tres filas de pastillas. El botón resume en lima la liga o el periodo que no están por defecto («NBA · 1H»; en 360 px solo un punto) y su `aria-label` dice ambos. Esc cierra y el foco vuelve al botón. Al pasar a ≥ 1024 px el Popover se cierra. |
| Semántica | Cada grupo es `role="group"` con nombre («Seleccionar mercado/liga/periodo»); cada opción es un botón con `aria-pressed` correcto (el wrapper sustituye el `role="radio"`/`aria-checked` que Radix pone en modo single). Foco itinerante con flechas, Espacio/Enter elige, Tab salta de grupo. Foco visible: contorno de 2 px `--accent-focus` hacia dentro. Tocar la opción activa no la deselecciona (un filtro siempre tiene valor). |
| Conteos | `<span class="filter-option-count">` discreto (mono 11 px, `--text-muted`), sin Badge, junto a cada liga: partidos del mercado y día elegidos (`leagueCounts`, sin peticiones extra; oculto mientras carga). Liga en 0 en `--text-muted` peso 500 (contraste ≥ 4.5:1, sin opacidad), sigue clickeable; `aria-label` «NBA, 11 partidos». |
| Superficies flotantes | Popover y Dropdown Menu usan `.ui-floating`: `--surface-raised` (`--bg-surface` en Light), radio 16 px, sombra `--od-tooltip-shadow` y sin borde visible (vuelve con `prefers-contrast: more` y `forced-colors`); entrada `popover-enter-95` solo sin reduced-motion. |
| Dropdown Menu | Solo tipografía: opciones `.ui-menu-item` ≥ 44 px, Barlow Condensed `text-title` en mayúsculas, `--text-muted`; resaltada en `--text-primary`; elegida en 800 con punto `--accent-ink` (no solo color); foco de teclado con contorno `--accent-focus`. El día con pick dice «pick · 14». El menú de fecha se abre encima de su botón (`sideOffset` −52), por eso abre con `click` y no con `pointerdown`: si no, al soltar el mouse se elegiría la opción que queda debajo. |
| Popover «Más filtros» | Una barra de 60 px (`.filter-popover-bar`) con Liga y Periodo; a 360 px pasa a dos líneas. Los nombres de los grupos quedan en `aria-label`. |
| Tamaño | Controles ≥ 44 × 44 en todos los anchos; texto ≥ 11 px; solo Barlow Condensed, Space Grotesk y JetBrains Mono. |
| Sin saltos | `.filter-option-label::after` reserva el ancho en negrita. |
| Peso (decisión de Daniel) | Se usan los componentes oficiales aunque pasen el tope previo: ToggleGroup +8,015 B gz, Popover +20,046 B, Dropdown Menu +3,481 B (comparte popper con Popover); JS gz 539,740 → 571,326 B (527.09 → 557.94 KiB). Nuevo tope **≤ 560 KiB**, luego **≤ 561 KiB** y **≤ 563 KiB** (modo Simple/PRO, §6.5.2) (decisión de Daniel: arreglo de medición de `ChartContainer`, +178 B, sobre main en 559.86 KiB → 560.04 KiB). |

Figma: página *Partidos · Filtros* en `DzGyjvwTurShNV5cqfB9aT` (componentes *Filtro / Opción* y *Filtro / Fecha* con la variante *Tamaño* = Móvil / Escritorio, pantallas Dark/Light a 1440 y 360, y copias *antes (13 px)* de las de 1440).

## 6.5.1 Top 5 y detalle: cierre y figura-fondo (`TopFiveCarousel.tsx`, `ProjectionsTable.tsx`, bloques *Top 5* y *Escenificar el foco* de `index.css`)

| Regla | Detalle |
| --- | --- |
| Cierre | La siguiente tarjeta se asoma (88 % móvil, 64 % `sm`, 43.5 % `lg`). Con una jugada (`data-count="1"`) la tarjeta ocupa el 100 %; con dos en `lg`, `50 % − gap` (sin hueco). |
| Figura-fondo (main actual; en la rama lo reemplaza §6.7) | Con un `.stage-focus` abierto se atenúan (opacidad `--stage-dim-opacity` + `saturate(.55)`) el encabezado, filtros, dock, las otras tarjetas del Top 5 (sus hijos, porque la tarjeta anima su opacidad con view-timeline) y las celdas de las filas de la tabla (framer fija la opacidad en línea). La tarjeta (`[data-details-toggle][aria-expanded="true"]`) o fila (`data-stage-source`) que abrió el detalle sigue nítida. Si el detalle abre por debajo del 60 % de la pantalla se desplaza a la vista. Al cerrar todo vuelve a opacidad 1 sin filtro (transición 220 ms, sin transición con reduced-motion). |

## 6.5.2 Modo Simple / PRO (`App.tsx`, `SimpleView.tsx`, `utils/viewMode.ts`, `utils/cloudSync.ts`, bloque *Modo Simple / PRO* de `index.css`)

| Regla | Detalle |
| --- | --- |
| Interruptor | shadcn **ToggleGroup** `variant="plain"` dentro de `.view-mode-toggle` (0 dependencias nuevas). Desde 640 px va al inicio de la barra de filtros, fuera del carril; por debajo, en su propia fila arriba del contenido, para que Mercado + «Más filtros» + fecha sigan en una fila a 360 px. |
| Persistencia | `localStorage` `edge_quant_view_mode_v1` (`simple` / `pro`); con sesión, `users/{uid}.viewMode` (merge aparte, fuera de `stableAccountDigest`; las escrituras de la cuenta usan `mergeFields` para no borrarlo). Primera visita sin llaves `edge_quant_*` → Simple; con huella (tema, picks, banca, escalera, quiniela) → PRO. |
| Contenido Simple | Exactamente `topFiveSignals` de PRO (PICK y SOLO MODELO, sin choque de lesiones, mismo orden y filtros de liga/periodo/día), **agrupado en una tarjeta por partido** (`groupSimpleGames`); los partidos sin jugada no salen. PICK = bloque lima con etiqueta «PICK»; MAYBE = bloque ámbar «Valor justo, sin ventaja clara» y botón secundario. 2/3 solo-mercado (RLM + Sharp, pilar fair apagado; `isMarketOnlySignal`) = bloque Info/Sky «Movimiento de mercado» (`--simple-market-*`: `#38BDF8` Dark / `#0369A1` Light), nota «El dinero fuerte se movió a este lado, pero el modelo no lo confirma.», botón secundario, no cuenta como pick en el encabezado y unidades `min(¼ Kelly, stake_units de la API)`; su veredicto interno PICK no cambia (en PRO su insignia visible dice «SOLO MERCADO»). Mercado en lenguaje llano (Ganador, Hándicap, Total de puntos/goles, «· 1ª mitad»), % entero del modelo y un solo botón «Seguir · 2.07u ($207)». Sin CLV, EV, sin vig, implícito, confluencia ni simulaciones. Nota llana si el valor del modelo es negativo, si el lado gana < 50 % o si la API pide confirmar la alineación. |
| Encabezado del partido (`.simple-teams`) | Logos oficiales SVG de 40 px (`TeamLogo`; las siglas solo se ven mientras carga o si el CDN falla) + nombres; bajo 390 px los nombres bajan a `text-body`. Los 2,918 cruces posibles de NBA, NFL y NHL caben a 360, 375, 390, 412, 768 y 1280 px. |
| Barra con raya (`.need-bar`) | Barra = probabilidad del modelo (`--p`); raya = % que hay que ganar para no perder a ese momio, `(100 − empate) × prob. implícita` (`--need`), así que barra > raya equivale a EV > 0. Lo que rebasa va en el color fuerte. Siempre con el dato en texto («Gana 56 de cada 100. A −107 necesitas 52»); en las descartadas, `role="img"` con etiqueta. |
| Descartadas (`.simple-skips`) | `<details>` cerrado «SKIP · N que no valen la pena» con las demás líneas del partido (también 1ª mitad), en gris, cada una con su motivo (`simpleSkipReason`). **Nunca decir ni insinuar que rebasar la raya basta para apostar**: el 2026-12-25, 39 de 104 SKIP la rebasaban y los guards las rechazan. Una jugada válida que quedó fuera del filtro o del Top 5 se avisa aparte («Hay 1 jugada más… en la vista PRO»), nunca como descartada. |
| Aviso | Siempre visible, junto a la leyenda «La raya es lo que necesitas para no perder con ese momio.»: «Son estimaciones del modelo, no garantizan ganancias. Apuesta solo lo que puedas perder.» Estado vacío honesto: «Hoy no hay jugada. No apostar también es una decisión.» |
| Detalle | «Ver análisis completo» abre la misma `DetailSheet` + `SignalDetailsPanel` de PRO; al cerrar, foco, filtros y scroll quedan igual. |
| Peso (decisión de Daniel) | +2,731 B gz (573,479 → 576,210 B = 562.71 KiB), 0 dependencias nuevas. Tope de entonces: 563 KiB; el vigente está en §6.5.3. Rediseño por partido con raya: +474 B (586,257 → 586,731 B = 572.98 KiB), sin cambio de tope. |

## 6.5.3 Parlay Lab (`ParlayLabSection.tsx`, `utils/parlayLab.ts`, tercera pestaña de *Mis picks*)

| Regla | Implementación |
|---|---|
| Jerarquía | 1) «Parlay EV+ más probable» (Doble / Triple / 4 patas) con una sola acción lima, «Pasar a mi boleto». 2) «Ármalo tú» (partido o promoción). 3) «Tu boleto» (patas, cuota y veredicto). Dos columnas desde `lg`, una debajo. |
| Componentes | Solo clases `read-*` de `index.css` (tarjeta, tile, segmentado, rango, tabla), `elevated-card` y `FieldHint`; sin utilidades nuevas ni dependencias. |
| Color | Lima = modelo a favor o «EV+» con modelo **y** mercado; ámbar = solo uno de los dos, o aviso de promoción anulada; rosa = EV negativo. El texto siempre dice lo mismo que el color. |
| 360 px | Pestañas «Seguimiento», «Escalera», «Parlay Lab» sin ícono bajo 430 px; cifras de los tiles en `text-body` + `whitespace-nowrap` (sube a `text-title` desde `sm`). |
| Reversible | Quitar una pata, vaciar o cargar otro parlay se aplica al instante con «Deshacer». |
| Peso (decisión de Daniel) | +7,222 B gz (576,444 → 583,666 B = 569.99 KiB), 0 dependencias nuevas. Tope de entonces: 570 KiB. |
| Booster | Segmentado «Normal / Booster» en la tarjeta principal; tres preajustes en `read-btn` con `aria-pressed` y reglas editables en `<details>`. Cada pata muestra la probabilidad del mercado y el momio que hay que pedir; nunca un precio inventado de la casa. En el boleto: casilla «Aplicar booster», cuota sin boost y aviso ámbar si no cumple las reglas. El lápiz abre línea ±0.5 y cuota en una fila propia. Peso: +2,594 B gz → 586,260 B = 572.52 KiB, 0 dependencias nuevas. Nuevo tope **≤ 575 KiB** (decisión de Daniel). |

## 6.6 Barra lateral de escritorio (`App.tsx`, bloque *Barra lateral* de `index.css`)

Solo desde 1024 px (`lg`); por debajo siguen el encabezado de 56 px y el dock flotante (§6.3). Es el **mismo `<header>`** con la clase `.app-sidebar`: tema, actualizar y cuenta no se duplican. Regla: **raya lima = vista, pastilla = filtro**.

| Elemento | Especificación |
|---|---|
| Ancho | `--side-w`: siempre 232 px con nombres; no cambia con el ancho de la ventana (decisión de Daniel, 2026-12-29). `.has-sidebar` (raíz, nunca en la portada) reserva el espacio. Fondo `--side-bg`, borde derecho `--surface-border`. |
| Vista | `.main-nav-item`: icono 22 px + Space Grotesk 15 px, 44 px de alto. La actual: `--text-primary` en negrita, icono `--accent-ink`, raya de 3 × 24 px al borde (`Highlight` en forced-colors) y `aria-current="page"`. |
| De 1024 a 1279 px | El que se ajusta es el contenido: Top 5 con dos tarjetas completas; sin los rótulos «Mercado» y «Periodo»; la tabla oculta «Valor est.» (sigue en el detalle, al hacer clic en la fila). |
| Ligas | `.side-leagues`: el ToggleGroup de Liga de §6.5 en columna, solo en Partidos. Mismos estados y conteos. |
| Acciones | Abajo: Instalar app (solo si el navegador lo ofrece), tema, frescura + actualizar, y cuenta o Iniciar sesión. El menú de cuenta abre a la derecha de la barra. |
| Barra superior | Una sola, de 64 px, `lg:top-0`: Mercado, Periodo, Simple/PRO y fecha (ancho reservado para que no salte). |
| Partidos compacto | Desde 1024 px el lema queda en la portada, las cifras de auditoría van en la línea del título del Top 5, el vacío del Top 5 es una fila (`.dashed-teaser--row`) y «Modelo vs mercado» comparte fila con sus controles. |
| Ventanas bajas | < 720 px de alto: sin aire extra. < 600 px: la barra se desplaza. |
| Sin saltos | `main` mide al menos `100svh` desde `lg`: el pie no entra y sale al cargar. |

## 6.6.1 Portada (`LandingPage.tsx`, `LandingMosaic.tsx`, clases `.landing-mosaic*`)

| Elemento | Especificación |
|---|---|
| Composición | Nombre ODDSLOCK 利確 y lema a la izquierda; mosaico de 4 bloques a la derecha (la portada del sistema de diseño). Desde 1024 px el mosaico sangra arriba y hasta el borde derecho; por debajo va después de los botones, con todas las esquinas a 24 px. |
| Bloques | Lima: últimos 10 partidos de la primera jugada contra su línea. Claro (`--text-primary`, se invierte con el tema): acierto. Violeta: partidos con dinero profesional. Teal: rendimiento (`#FB7185` si es negativo). |
| Reglas | Cada bloque dice un dato real; sin dato, «—». Lima, violeta y teal no cambian con el tema y llevan tinta `--color-bg-base`. El rendimiento siempre va con su muestra («33 de 150 picks auditados»). Solo se usa en la portada. |

## 6.7 Hoja de detalle, diálogo y resúmenes (propuesta · rama `claude/redesign-aceternity`, no aplicada a main)

| Pieza | Especificación |
|---|---|
| Hoja de detalle (`DetailSheet`, `variant="side"`) | Única forma de abrir el detalle, desde la tarjeta del Top 5 o desde una fila de la tabla. En < 1024 px sale desde abajo (máx. 92 dvh, con agarradera); en ≥ 1024 px, panel lateral derecho. Un solo botón «Cerrar» (44 px), que recibe el foco al abrir. Tab queda atrapado dentro, Esc cierra (salvo que haya un popover abierto, como Compartir) y el foco vuelve al botón que la abrió. Mientras está abierta, `#root` va `inert`, el scroll de `html` se bloquea y el fondo se atenúa con `.stage-modal-open`. Título «Detalles · {lado}», subtítulo «visitante @ local». En la hoja, las 7 pestañas van en rejilla 4 + 3, sin scroll horizontal, en cualquier ancho. |
| Resumen de fila (tabla) | Arriba de las pestañas: Pick / Solo mercado (PICK con pilar de línea justa apagado y dinero pro y/o RLM activos; mismo estilo que Pick) / Solo modelo / Sin valor, 1H, casa y momio, motivo para no apostar, `PillarDots`, hora, «Seguir … · u ($)» y Compartir. Esto reemplaza al acordeón móvil y al cajón de escritorio. |
| Diálogo (`variant="dialog"`) | Mismo componente, centrado desde 640 px (`min(560px, 100% − 32px)`, máx. 85 dvh, radio 24 px) y como hoja inferior debajo de 640 px. Movimiento: `y 16 → 0` y opacidad. Se usa para ajustes que ya quedaron hechos y no deben ocupar la página: «Ajustar banca» y «¿Cuánto apostar?» en Mis picks. Su resumen (banca inicial, nivel, límites y los 2 botones) va arriba de los KPI, así «Ajustar banca» queda a 2 toques desde el dock y sin scroll. `initialFocusRef` lleva el foco al campo principal (banca) en lugar de «Cerrar». |
| Resumen en rejilla (bento) | Los KPI de Mis picks van en celdas `navy-inset`: `grid-cols-2`, `lg:grid-cols-4`. Cada celda lleva etiqueta `text-caption`, cifra `text-title`, dato secundario `text-small` y nota `text-caption`. «n=…» se dice una sola vez por bloque. |
| Auditoría: primera y última señal | `ToggleGroup variant="plain"` «Primera señal / Última al inicio» (44 px) con una frase que dice qué mide cada una. En «Última al inicio» no hay ventaja al cierre: tres celdas (Récord, Unidades, Rendimiento), tabla corta (`.flat-table--picks[data-last]`, «Línea y momio» con cuánto antes se tomó) y récord aparte. En «Primera señal», cada fila agrega «Al inicio: …» si la señal seguía activa, ya estaba en Skip o la tarjeta mostraba otro pick (con su resultado). |
| Aviso de nube (`CloudNotice`) | Aviso «Modo local activo» en Mis picks, que se puede ocultar durante la sesión (`sessionStorage` `oddslock_cloud_notice_hidden`). Quiniela lo dice en una línea al final de la boleta. No usa una clave nueva de `localStorage`. |
| Carga | Skeleton `.skeleton-line` del mismo tamaño que el contenido. Nunca se muestran ceros mientras carga. La primera pintura de Partidos (cifras del hero, Top 5 y tablero) sale en un solo commit cuando llegan el tablero y el pool de 5 mercados del Top 5 (tope de 5 s); mientras tanto, el Top 5 reserva su alto real (542 / 624 / 606 px: base, `sm` y desde 1440 px) y el tablero, `min-h-[100svh]`. Las descargas concurrentes del mismo `/data/<mercado>.json` se comparten. `meta.json` se precarga desde `index.html` (`<link rel="preload" as="fetch" crossorigin>`) y trae `signal_index` (filas `[game_id, commence_time, sport, market, P/M/S]` + `pick_value_by_day` en America/Mexico_City); si el índice dice que el día activo tiene 0 Pick/Solo modelo, el Top 5 pinta su estado vacío sin esperar los 5 mercados. Nunca se pinta «no hay pick» antes de saberlo. |
| Fuentes de respaldo | `Barlow Condensed Fallback` (Arial/Liberation Sans Bold, `size-adjust: 71%`) y `Space Grotesk Fallback` (`105%`) igualan el ancho, para que el cambio de fuente no reacomode líneas (CLS). |
| Tarjeta y gráficas del Top 5 (`TopFiveCard`, `TopFiveCharts.tsx`, `MiniL10Bars`, clases `.t5-*` y `.l10-*`) | Sin cajas internas: un dato por renglón y las gráficas en HTML/CSS, sin librería. Orden: logo + partido + veredicto (Pick y Solo mercado —PICK solo por mercado, sin pilar de línea justa— punto lleno; Solo modelo hueco), título, motivo en una línea, `TopFiveLineChart`, `TopFiveProbChart`, `TopFiveValueChart`, `MiniL10Bars`, señales con nombre, cápsula Unidades + Seguir (una SKIP compartida no la lleva). **Logos:** el equipo de la jugada en spread y ML (36 px); los dos en totales (30 px). **Motivo:** si la jugada solo la sostiene el mercado (`isMarketOnlySignal`), dice «el modelo no lo confirma». **Línea:** Abrió (cuadro), Momio actual (círculo) y Modelo / Precio justo (rombo) en una sola fila de tres columnas del mismo tamaño, siempre en ese orden; en el recorrido, la derecha siempre es a favor. En puck line la cifra es el momio, porque el hándicap ya va en el título. **Prob.:** 0 a 100 % con la raya en lo que pide el momio. **Valor:** centrado en cero, ±25 %, con punta si se sale. **L10:** acierto lleno, fallo hueco, empate gris sobre el eje; la línea se escribe en el encabezado, nunca encima de un partido. Es una sola parada de Tab: flechas, Inicio y Fin recorren los partidos. Lo positivo va en lima (`accentTone="lime"`), lo negativo lleva rayado además de rosa y en SKIP todo lo positivo va en gris. Lo visible va `aria-hidden` y un `figcaption` describe cada gráfica. Alto: 542 px a 360, 624 px con el motivo en dos líneas y 606 px desde 1440. |
| Montos de dinero | Un monto nunca se trunca. Si no cabe, el destino va en su propia línea (Reto Escalera: «$145.23» / «→ $313.85»). |
| Tooltips móviles y escritorio (`CleanTooltip.tsx`, `utils/tooltipPosition.ts`, `.od-tooltip-*`) | Adaptación del patrón «Dark clean tooltip» de Uiverse.io (`mahiatlinux/honest-emu-97`, MIT; crédito obligatorio al inicio del archivo), sin iconos sociales ni enlaces externos. Superficie elevada (`--od-tooltip-bg`: `#18233F` en Dark / `#FFFFFF` en Light, contraste ≥ 6:1 en todos los textos), tipografía `text-caption`/`text-small` (≥ 11 px), animación de subida y fade (`opacity`/`visibility`/`transform` ~0.3 s `ease` entrada, 0.18 s salida; sin movimiento con `prefers-reduced-motion`). En móvil abre con toque y cierra al tocar fuera, perder foco, hacer scroll o con `Esc` sin bloquear clics ni tapar el CTA; en escritorio abre con hover y foco (`role="tooltip"`, `aria-describedby`). `computeTooltipPosition` acota al viewport (margen 10 px, 0 overflow a 360 px) y solo voltea hacia abajo si falta aire arriba. Aplicado en `MiniL10Bars` (barras L10) y `PillarDots` (señales 3/3 con área táctil ≥ 44×44 vía `.icon-button`). |

**Regla para código de terceros.** shadcn/ui (MIT) y Aceternity se usan solo como patrón y se reescriben desde cero. No se copia código de Aceternity. Todo pasa a `var(--*)`, a la escala `text-caption/small/body/title/display` y a las 3 fuentes del sistema. Están prohibidos `dark:`, `text-xs`/`text-sm` y tokens de shadcn conviviendo con los nuestros. Cada dependencia nueva necesita su justificación con peso min+gzip. Registro de decisión: `@radix-ui/react-dialog` 1.3.4 pesa 15,339 B gz y `@radix-ui/react-tabs` 1.2.4 pesa 9,808 B gz; ambos superan el margen de +5 KB y se rechazaron. Dialog y Sheet se cubren con `DetailSheet`, y Tabs con las pestañas ARIA que ya existen. Para Dialog/Tabs el resultado fue 0 dependencias nuevas. **Decisión de Daniel (ronda Recharts):** las tarjetas del Top 5 usan el Chart oficial de shadcn con `recharts@3.8.0` en lugar de la primitiva ligera previa; el presupuesto era nuestro y sube a **bundle JS gz ≤ 540 KiB** (delta medido de Recharts: +101.86 KiB, 424.91 → 526.76 KiB). **Revertida por Daniel (rediseño de la tarjeta del Top 5):** solo esas tres gráficas usaban Recharts, así que se quitaron `recharts` y `ui/chart.tsx`; bundle medido 486,085 B = 474.69 KiB. **Decisión de Daniel (ronda filtros):** la barra de Partidos usa ToggleGroup, Popover y Dropdown Menu oficiales de shadcn sobre Radix (`@radix-ui/react-toggle-group` 1.2.4 +8,015 B gz, `@radix-ui/react-popover` 1.3.4 +20,046 B, `@radix-ui/react-dropdown-menu` 2.2.4 +3,481 B); el tope sube a **bundle JS gz ≤ 560 KiB** (hoy ≤ 561 KiB, ver §6.5) (medido 557.94 KiB).

**Pendiente para la siguiente ronda (medido, no implementado):**
- **E2:** a 360, la tabla del plan de Escalera esconde «Guardado / Colchón» detrás de un scroll horizontal (hasta 15 montos fuera de vista).
- **E3:** la configuración de Escalera siempre está abierta. Pasarla a un diálogo «Ajustar reto».
- **E4 (opcional):** las fichas de momio simulado ocupan 2 filas.
- **LCP: opción A adoptada (conteos en `meta.json`).** `meta.json` ya se escribe en cada sync, así que el índice cuesta 0 escrituras de KV extra. Medido con el mismo servidor brotli y fixture congelado (Lighthouse móvil, 5 corridas): con throttling real (`devtools`), día sin picks, mediana 6,982 → 4,770 ms (−2,212 ms, −32 %; main 3,974 ms, rama +20 %); el modo simulado (Lantern) no lo refleja (6,230 → 6,127 ms) porque en local todas las descargas terminan antes del LCP. Con picks el LCP sigue dependiendo de los datos de la tarjeta: 6,497 ms simulado (main 3,454 ms, bimodal 3.3/5.9 s). Las 5 corridas de la rama son unimodales (dispersión ≤ 250 ms). Recharts suma +736 ms al LCP simulado con picks y +298 ms sin picks.
- **Solape en el PNG de 360:** «NBA · SPREAD» se encima con «NYK @ HOU». Ya ocurre en main.

## 6.8 Pantallas planas: Auditoría, Quiniela y Modelo vs mercado

Título, renglones y líneas finas; sin tarjetas dentro de tarjetas. La barra es apoyo: la cifra siempre va escrita al lado.

| Pieza | Especificación |
|---|---|
| Base | `.flat-screen` (28 px entre bloques), `.flat-title`, `.flat-btn` (44 px, radio 12; `--primary` en lima, `aria-pressed` con borde y texto `--accent-ink`), `.flat-field`, `.flat-table`. |
| `EdgeAxis` | Barra desde el cero con la misma escala en toda la tabla. `target` marca la meta. `tone="neutral"` cuando el color no dice nada (partidos sin jugada). |
| `FilterMenu` | Filtro secundario «Etiqueta: valor» sobre `DropdownMenu`. Lo que cambia toda la pantalla va arriba, en `ToggleGroup`. |
| Auditoría | Conclusión escrita desde los datos (`auditVerdict`), nunca una frase fija; si 1 a 3 picks explican toda la ventaja, se nombran (`summarizeClvBars`). Mosaico: bloque lima con una barra por pick (`ClvPickBars`, hover, toque o flechas), acierto, rendimiento (rosa si es negativo) y muestra mínima. Puntos y puntos porcentuales nunca van en la misma gráfica. Una liga sin partidos terminados dice «Sin resultados aún», no 0 %. La guía queda plegada al final. |
| Quiniela | Una pregunta por renglón. Cada opción es un botón `.q-opt` cuya altura es la probabilidad, con una sola escala para toda la boleta. Elegida en lima con palomita; la más probable sin responder, en teal. El margen se ordena como distribución (visita 10+ … empate … local 10+). «Cambiar» abre partido, pregunta, rangos, proyección y quitar. En < 640 px se usan abreviaturas. |
| Modelo vs mercado | Primero las accionables en `.gap-card`: mercado (círculo) y modelo (rombo) sobre el mismo eje, a la derecha a favor y rayado en rosa si va en contra. Después, una tabla por liga con su unidad. Orden «Por ventaja / Por hora» y encabezados ordenables. |

## 7. Flujo Operativo Figma MCP

1. **Figma → Código (`figma-design-to-code`):** usar variables de `frontend/src/index.css`, íconos de `lucide-react`, `.mono-nums` en cifras, y validar Dark/Light/`360px`.
2. **Código → Figma (`figma-generate-library` / `figma-generate-design`):** crear primero variables `Dark` / `Light` espejando la Sección 1.2 y construir componentes con Auto-Layout y variantes (`default / hover / active / disabled`).
3. **Gate de verificación antes de commit:**
   ```bash
   export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
   cd frontend && npm run lint && npx tsc -b && VITE_STATIC_MODE=true npm run build
   ```
   + QA visual en Dark mode, Light mode y móvil `360px`.
4. **Archivo de diseño:** variables `ODDSLOCK Dark` / `ODDSLOCK Light` (una colección por tema: el plan Starter solo permite 1 modo por colección) en https://www.figma.com/design/DzGyjvwTurShNV5cqfB9aT. Si el MCP de Figma alcanza su límite de llamadas, se valida con un mockup HTML con los mismos tokens antes de codificar.

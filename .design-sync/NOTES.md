# Notas de /design-sync

La app no tiene build de librería ni Storybook. `.design-sync/build-lib.mjs` genera una en `frontend/build/ds` (ignorada por git) a partir de `.design-sync/lib/index.ts`, que solo reexporta componentes reales. Ningún archivo de `frontend/src` cambia.

## Alcance
- 41 componentes reutilizables con vista previa (`ChartContainer` salió con Recharts). Fuera por decisión de Daniel (2026-12-28): pantallas completas (Landing, Mis picks, Parlay Lab, Quiniela, Auditoría) y el inicio de sesión de Firebase.
- `componentSrcMap: null` = subpartes sin tarjeta propia (siguen en `window.Oddslock`).

## Trampas
- Si una dependencia trae CJS, Vite deja `__require("react")`: `build-lib.mjs` las reescribe a imports estáticos. Sin eso, todas las vistas salen vacías.
- Chrome: exportar `DS_CHROMIUM_PATH` con la ruta del Google Chrome instalado; no se descarga Chromium.
- `package-capture` congela el reloj: `DetailSheet` (framer-motion) sale vacío en su hoja de revisión. Calificarlo con `_screenshots/superficies__DetailSheet.png`.
- Una recompilación completa borra `_screenshots/review`. Para repetir rápido, correr `package-capture --components` en 4 procesos (~27 s contra 92 s).
- `Lienzo` (en cada vista) pinta oscuro el fondo de la página de la tarjeta; sin eso queda mitad blanca y mitad negra.
- Los cortes de Tailwind miran la ventana: `TopFiveCard` a menos de 390 px dentro de una ventana ancha desborda el botón. No pasa en la app a 360 px.
- `.neon-dock` se oculta desde 1024 px; la vista de `NeonNavIcon` fuerza `display: flex`.

## Avisos conocidos
- `[FONT_REMOTE]`: las 3 fuentes vienen de Google Fonts.
- 2 tokens referenciados sin definir (bajo el umbral).
- `[CSS_URL_REMOTE]`: logos claros de TBL y TOR desde `assets.nhle.com`.
- `[THEME_SKIPPED]` `.hero-spotlight-card`: tokens propios del componente, no un tema.

## Riesgos al volver a sincronizar
- `lib/samples.json` es una copia congelada de los `/data/*.json` públicos (2026-12-29T01:11Z; `clv` del mismo día, más tarde), sin lesiones. Los resultados de `sampleTrackedPicks` son inventados. Si cambia la forma de `ActiveSignal`, renovarla.
- `lib/index.ts`, `lib/icons.ts`, `docsMap` y `componentSrcMap` son listas a mano: un componente nuevo hay que agregarlo.
- Los logos dependen de los CDN de cada liga; si fallan sale la insignia con siglas.

## Destino de la sincronización
- Este repo no tiene destino: no hay `artifact.json`. El artefacto «ODDSLOCK 利確 (código)» se borró vacío el 2026-12-29 a pedido de Daniel. La próxima sincronización debe crear uno nuevo y grabar ahí su `artifact.json`.
- «ODDSLOCK 利確» a secas (`https://claude.ai/artifact/JWLpztvxmsuFQ5EASgiRwv`) se llenó aparte desde GitHub con 26 componentes y guía propia. Daniel decidió (2026-12-28) no reemplazarlo: no sincronizar ahí sin preguntarle.

## Estado: preparado, sin publicar (2026-12-28)
- Nunca se publicó nada. Todo quedó verificado con 42 componentes y 69 variantes, antes del rediseño de la tarjeta del Top 5: hay que volver a revisar `TopFiveCard`, `TopFiveCarousel`, `MiniL10Bars` y las tres `TopFive*Chart`. Daniel ya aprobó las vistas y que `DESIGN.md` y `DESIGN_SYSTEM.md` vayan completos.
- No se publicó por costo: el plan es de 96 archivos y 4.1 MB, y leerlos antes de enviarlos son ~2.07 M de tokens (2.2 MB `bundle.js` sin minificar, 1.2 MB React 19).
- Para abaratarlo (sin probar): `minify: true` en `build-lib.mjs` y usar el React 18 de la página en vez de incluir React 19. Repetir validación y capturas, y volver a preguntar con el número nuevo.

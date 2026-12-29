# Cómo construir con ODDSLOCK 利確

App de señales deportivas (NFL, NBA, NHL). Textos en español, cortos y llanos. La marca se escribe **ODDSLOCK 利確** (`BrandLockup`).

## Montaje y tema

- No hay provider. Carga `components/bundle.css` y `components/bundle.js`; los componentes están en `window.Oddslock`.
- Oscuro es el tema por defecto. Claro: `data-theme="light"` en `<html>` (nunca en un `div`). `ThemeToggle` lo cambia.
- Pinta tú el fondo: raíz con `background: var(--bg-canvas)` y `color: var(--text-primary)`. Sobre blanco los textos no se leen.
- Los componentes de señal reciben datos completos (`signal`). Para maquetas usa `sampleSignals` (`pick`, `maybe`, `skip`, `total`, `nhl`), `sampleBankroll`, `sampleTrackedPicks`, `sampleAuditRows`, `sampleClv`, y pasa `nowMs={sampleNowMs}`, o las horas saldrán vencidas. Son datos de ejemplo congelados: no los presentes como actuales.
- Los cortes (`sm:`, `lg:`) miran el ancho de la ventana, no el del contenedor.
- `Lienzo` en los ejemplos es solo un `div` con el fondo oscuro; no se exporta.

## Estilo

Tailwind v4 ya compilado: **solo existen las clases que están en `components/bundle.css`**. Si una no está, usa `style` con tokens.

| Para | Usa |
|---|---|
| Tamaño de texto | `text-caption` 11 · `text-small` 13 · `text-body` 15 · `text-title` 20 · `text-display` 28. `text-sm`, `text-xl`… no existen |
| Fuente | `font-display` (todo) y `style={{ fontFamily: 'var(--font-condensed)' }}` para titulares en mayúsculas. Nunca Inter |
| Cifras | `num` = mono, solo momios, líneas y porcentajes. `mono-nums` = dinero, horas y conteos |
| Superficies | `--bg-canvas` → `--bg-surface` → `--surface-raised`; hueco: `--card-inset` |
| Texto | `--text-primary`, `--text-secondary`, `--text-muted` |
| Bordes | `--surface-border`, `--surface-border-strong`, `--line-1`…`--line-4` |
| Acento | `--color-accent-lime` de relleno con texto `--color-bg-base`; `--accent-ink` para texto lima (en claro pasa a oliva) |
| Ganancia / pérdida | `--chart-pos` / `--chart-neg` |

Lima solo para la acción principal, lo activo y la ventaja. Violeta solo para dinero profesional. Radios: 16 px tarjeta (24 px solo en paneles grandes desde 640 px y diálogos centrados), 12 px hueco, píldora en botones. Todo control mide 44 px o más; un ícono chico lleva `icon-button`.

## Piezas compuestas

- Filtros: `ToggleGroup` + `ToggleGroupItem` (`variant="tray"` principal, `"plain"` secundario). No uses pestañas para filtrar.
- `Popover` + `PopoverTrigger` + `PopoverContent`; `DropdownMenu` + `DropdownMenuTrigger` + `DropdownMenuContent` + `DropdownMenuRadioGroup` + `DropdownMenuRadioItem`.
- Detalle o ajustes: `DetailSheet` (`variant="side"` o `"dialog"`), no otro modal.
- Gráficas: usa las que ya hay (`TopFive*Chart`, `MiniL10Bars`, `CumulativeClvChart`, `BankrollEquityChart`); no hay librería de gráficas. Íconos: `Oddslock.Icons` (lucide).
- Vacío: `DashedTeaserCard`; nunca cifras inventadas.

## Dónde mirar

`components/<Nombre>/README.md` (ejemplos), `components/index.d.ts` (props), `tokens.css`, y `guidelines/` para las reglas completas. Si las guías se contradicen sobre cifras, vale la tabla de arriba.

## Ejemplo

```jsx
const { ReadScoreBar, sampleSignals } = window.Oddslock;
const s = sampleSignals.pick;

<main style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', minHeight: '100vh', padding: 16 }}>
  <h1 className="text-display font-bold uppercase" style={{ fontFamily: 'var(--font-condensed)' }}>Warriors <span className="num">+8.5</span></h1>
  <div className="grid gap-3" style={{ maxWidth: 560 }}>
    <ReadScoreBar signal={s} awayAbbr="GSW" homeAbbr="PHX" limeKey="away" />
    <p className="text-small" style={{ color: 'var(--text-muted)' }}>Apuesta sugerida: <b className="mono-nums">$68.50</b></p>
  </div>
</main>
```

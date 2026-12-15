import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, '..');

let viteServer;
let tp;

before(async () => {
  viteServer = await createServer({
    root: frontendRoot,
    configFile: false,
    logLevel: 'silent',
    server: { middlewareMode: true, hmr: false },
    appType: 'custom',
  });
  tp = await viteServer.ssrLoadModule('/src/utils/tooltipPosition.ts');
});

after(async () => {
  await viteServer?.close();
});

describe('computeTooltipPosition (360px edge clamping & vertical placement)', () => {
  it('centra sobre el trigger cuando hay espacio suficiente arriba', () => {
    const pos = tp.computeTooltipPosition(
      { left: 160, top: 220, bottom: 264, width: 40 },
      { width: 196, height: 68 },
      { width: 360, height: 800 }
    );
    assert.equal(pos.placement, 'top');
    assert.equal(pos.left, 82);
    assert.equal(pos.anchorY, 210);
    assert.ok(pos.left >= 10 && pos.left + 196 <= 350);
  });

  it('se desplaza hacia adentro en el borde izquierdo a 360px sin salirse de pantalla', () => {
    const pos = tp.computeTooltipPosition(
      { left: 12, top: 240, bottom: 280, width: 22 },
      { width: 196, height: 68 },
      { width: 360, height: 800 }
    );
    assert.equal(pos.placement, 'top');
    assert.equal(pos.left, 10);
    assert.ok(pos.left + 196 <= 350);
  });

  it('se desplaza hacia adentro en el borde derecho a 360px sin overflow horizontal', () => {
    const pos = tp.computeTooltipPosition(
      { left: 324, top: 240, bottom: 280, width: 24 },
      { width: 196, height: 68 },
      { width: 360, height: 800 }
    );
    assert.equal(pos.placement, 'top');
    assert.equal(pos.left, 154);
    assert.equal(pos.left + 196, 350);
  });

  it('cambia debajo del trigger solo cuando falta espacio arriba', () => {
    const pos = tp.computeTooltipPosition(
      { left: 150, top: 48, bottom: 86, width: 44 },
      { width: 196, height: 68 },
      { width: 360, height: 800 }
    );
    assert.equal(pos.placement, 'bottom');
    assert.equal(pos.anchorY, 96);
  });

  it('acota maxWidth al viewport de 360px con margen bilateral', () => {
    const pos = tp.computeTooltipPosition(
      { left: 10, top: 300, bottom: 344, width: 44 },
      { width: 420, height: 60 },
      { width: 360, height: 800 },
      { preferredMaxWidth: 400, margin: 10 }
    );
    assert.equal(pos.maxWidth, 340);
    assert.equal(pos.left, 10);
  });
});

describe('CleanTooltip design-system & attribution contract', () => {
  const componentSrc = fs.readFileSync(
    path.join(frontendRoot, 'src/components/CleanTooltip.tsx'),
    'utf8'
  );
  const cssSrc = fs.readFileSync(path.join(frontendRoot, 'src/index.css'), 'utf8');

  it('incluye el crédito MIT obligatorio de Uiverse al inicio del archivo', () => {
    const firstLines = componentSrc.split('\n').slice(0, 3).join('\n');
    assert.match(firstLines, /From Uiverse\.io by mahiatlinux - https:\/\/uiverse\.io\/mahiatlinux\/honest-emu-97/);
    assert.match(firstLines, /MIT License, Copyright \(c\) PriyanshuGupta28 \(Priyanshu Gupta\), mahiatlinux \(Maheswar Kumar\)/);
  });

  it('no copia clases genéricas ni enlaces sociales del ejemplo', () => {
    assert.doesNotMatch(componentSrc, /spotify|pinterest|dribbble|telegram/i);
    assert.doesNotMatch(cssSrc, /\.example-1\b/);
    assert.doesNotMatch(cssSrc, /(^|\s)\.tooltip\b/);
    assert.match(cssSrc, /\.od-tooltip-surface/);
  });

  it('no usa dark: ni text-xs/text-sm y respeta prefers-reduced-motion y ARIA', () => {
    assert.doesNotMatch(componentSrc, /\bdark:/);
    assert.doesNotMatch(componentSrc, /\btext-(xs|sm)\b/);
    assert.match(componentSrc, /role="tooltip"/);
    assert.match(componentSrc, /aria-describedby/);
    assert.match(cssSrc, /--od-tooltip-bg/);
    assert.match(cssSrc, /prefers-reduced-motion:\s*no-preference[\s\S]*\.od-tooltip-surface/);
    assert.match(cssSrc, /prefers-reduced-motion:\s*reduce[\s\S]*\.od-tooltip-surface/);
  });
});

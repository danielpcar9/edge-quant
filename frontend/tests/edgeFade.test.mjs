import assert from 'node:assert/strict';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const frontendRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
let viteServer;
let mod;

before(async () => {
  viteServer = await createServer({
    root: frontendRoot,
    configFile: false,
    logLevel: 'silent',
    server: { middlewareMode: true, hmr: false },
    appType: 'custom',
  });
  mod = await viteServer.ssrLoadModule('/src/hooks/useEdgeFade.ts');
});

after(async () => {
  await viteServer?.close();
});

describe('edgeFadeState', () => {
  it('no desvanece si el contenido cabe', () => {
    assert.deepEqual(mod.edgeFadeState(0, 360, 360), { start: false, end: false });
    assert.deepEqual(mod.edgeFadeState(0, 360, 365), { start: false, end: false });
  });
  it('al inicio solo desvanece el final, ignorando unos px de snap', () => {
    assert.deepEqual(mod.edgeFadeState(0, 360, 1000), { start: false, end: true });
    assert.deepEqual(mod.edgeFadeState(4, 1224, 2701), { start: false, end: true });
  });
  it('en medio desvanece ambos lados', () => {
    assert.deepEqual(mod.edgeFadeState(300, 360, 1000), { start: true, end: true });
  });
  it('al final solo desvanece el inicio', () => {
    assert.deepEqual(mod.edgeFadeState(640, 360, 1000), { start: true, end: false });
  });
  it('soporta scrollLeft negativo (RTL)', () => {
    assert.deepEqual(mod.edgeFadeState(-300, 360, 1000), { start: true, end: true });
  });
});

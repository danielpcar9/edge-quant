import assert from 'node:assert/strict';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, '..');

let viteServer;
let mf;
let rb;

before(async () => {
  viteServer = await createServer({
    root: frontendRoot,
    configFile: false,
    logLevel: 'silent',
    server: { middlewareMode: true, hmr: false },
    appType: 'custom',
  });
  mf = await viteServer.ssrLoadModule('/src/utils/motionFrequency.ts');
  rb = await viteServer.ssrLoadModule('/src/hooks/useRubberBand.ts');
});

after(async () => {
  await viteServer?.close();
});

describe('motionFrequency (principio 6: frecuencia de uso)', () => {
  it('acciones frecuentes animan menos con cada uso y nunca bajan del piso', () => {
    mf.__resetMotionFrequencyForTests();
    const seq = Array.from({ length: 12 }, () => mf.consumeMotionIntensity('follow'));
    assert.equal(seq[0], 1);
    for (let i = 1; i < seq.length; i++) assert.ok(seq[i] <= seq[i - 1]);
    assert.ok(seq.at(-1) >= 0.3);
    const peaks = seq.map((k) => mf.pulsePeakFor('follow', k));
    assert.ok(Math.abs(peaks[0] - 1.08) < 1e-9);
    assert.ok(peaks.at(-1) >= 1.025 && peaks.at(-1) < peaks[0]);
  });

  it('acciones raras (iniciar reto, compartir) conservan el pulso completo', () => {
    mf.__resetMotionFrequencyForTests();
    for (let i = 0; i < 5; i++) {
      assert.equal(mf.consumeMotionIntensity('ladder-start'), 1);
      assert.equal(mf.consumeMotionIntensity('share'), 1);
    }
    assert.ok(mf.pulsePeakFor('share', 1) > mf.pulsePeakFor('follow', 1));
  });

  it('el conteo es independiente por acción y las duraciones escaladas siguen < 400 ms', () => {
    mf.__resetMotionFrequencyForTests();
    for (let i = 0; i < 6; i++) mf.consumeMotionIntensity('tab');
    assert.equal(mf.consumeMotionIntensity('vote'), 1);
    assert.ok(mf.scaledDuration(0.38, 1) * 1000 < 400);
    assert.ok(mf.scaledDuration(0.38, 0.3) < mf.scaledDuration(0.38, 1));
  });
});

describe('rubberBandDistance (principio 3: resistencia)', () => {
  it('crece de forma sublineal, conserva el signo y se satura en max', () => {
    const d1 = rb.rubberBandDistance(20, 360, 56);
    const d2 = rb.rubberBandDistance(40, 360, 56);
    assert.ok(d1 > 0 && d2 > d1 && d2 < 2 * d1);
    assert.ok(rb.rubberBandDistance(-40, 360, 56) < 0);
    assert.ok(rb.rubberBandDistance(10_000, 360, 56) <= 56);
    assert.equal(rb.rubberBandDistance(0, 360, 56), 0);
  });
});

import assert from 'node:assert/strict';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, '..');

let viteServer;
let fl;
let notify;

before(async () => {
  viteServer = await createServer({
    root: frontendRoot,
    configFile: false,
    logLevel: 'silent',
    server: { middlewareMode: true, hmr: false },
    appType: 'custom',
  });
  fl = await viteServer.ssrLoadModule('/src/utils/followLabel.ts');
  notify = await viteServer.ssrLoadModule('/src/utils/notify.ts');
});

after(async () => {
  await viteServer?.close();
});

const base = {
  sport: 'NFL',
  home_team: 'Atlanta Falcons',
  away_team: 'Carolina Panthers',
  recommended_team: 'Atlanta Falcons',
  side_key: 'home',
  side_market_line: 3,
  market: 'spreads',
};

describe('followLabel: texto descriptivo en botones Seguir', () => {
  it('spread muestra equipo y línea con signo', () => {
    assert.equal(fl.followTargetLabel(base), 'ATL +3.0');
    assert.equal(fl.followButtonLabel(base, false), 'Seguir ATL +3.0');
    assert.equal(fl.followButtonLabel(base, true), 'Siguiendo ATL +3.0');
  });

  it('spread negativo y 1H', () => {
    assert.equal(fl.followTargetLabel({ ...base, side_market_line: -2.5, market: 'spreads_1h' }), 'ATL -2.5 1H');
  });

  it('moneyline usa ML', () => {
    assert.equal(fl.followTargetLabel({ ...base, market: 'moneyline' }), 'ATL ML');
  });

  it('totales muestran Over/Under y la línea', () => {
    assert.equal(fl.followTargetLabel({ ...base, market: 'totals', side_key: 'over', side_market_line: 48.5 }), 'Over 48.5');
    assert.equal(fl.followTargetLabel({ ...base, market: 'totals_1h', side_key: 'under', side_market_line: 24 }), 'Under 24.0 1H');
  });

  it('equipo sin branding cae al apodo abreviado', () => {
    const label = fl.followTargetLabel({ ...base, sport: 'XYZ', recommended_team: 'Springfield Isotopes' });
    assert.match(label, /^[A-Z]{3} \+3\.0$/);
  });
});

describe('notify: Undo en lugar de confirmación', () => {
  it('usa la etiqueta Deshacer y una ventana suficiente', () => {
    assert.equal(notify.UNDO_LABEL, 'Deshacer');
    assert.ok(notify.UNDO_DURATION_MS >= 5000);
  });
});

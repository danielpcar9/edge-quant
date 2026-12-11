// Capturas temporales de QA para los filtros de Partidos (rama -qa, no fusionar).
import { chromium } from 'playwright';
import fs from 'node:fs';
const out = process.argv[2];
const targets = [['antes', 'http://localhost:4174/#senales'], ['despues', 'http://localhost:4173/#senales']];
fs.mkdirSync(out, { recursive: true });
const browser = await chromium.launch();
const report = [];
for (const [label, url] of targets) {
  for (const theme of ['dark', 'light']) {
    for (const width of [360, 1440]) {
      const ctx = await browser.newContext({ viewport: { width, height: 760 }, deviceScaleFactor: 2, timezoneId: 'America/Mexico_City', locale: 'es-MX', reducedMotion: 'reduce' });
      await ctx.addInitScript((t) => { try { localStorage.setItem('edge_quant_theme', t); localStorage.setItem('edge_quant_welcome_dismissed_v2', '1'); } catch {} }, theme);
      const page = await ctx.newPage();
      await page.goto(url, { waitUntil: 'networkidle' });
      await page.waitForTimeout(1200);
      const name = `${label}-${theme}-${width}`;
      await page.screenshot({ path: `${out}/${name}.png` });
      await page.screenshot({ path: `${out}/${name}-barra.png`, clip: { x: 0, y: 0, width, height: 190 } });
      const info = await page.evaluate(() => {
        const rail = document.querySelector('.filter-rail');
        const opts = [...document.querySelectorAll('[aria-label="Seleccionar mercado"] button, [aria-label="Seleccionar liga"] button')];
        return {
          overflowX: document.documentElement.scrollWidth > window.innerWidth,
          options: opts.map((b) => `${b.textContent.trim()}${b.getAttribute('aria-pressed') === 'true' ? '*' : ''}`),
          minTarget: opts.length ? Math.min(...opts.map((b) => Math.min(b.getBoundingClientRect().width, b.getBoundingClientRect().height))) : null,
          rail: rail ? { client: rail.clientWidth, scroll: rail.scrollWidth } : null,
        };
      });
      report.push({ name, ...info });
      if (label === 'despues' && width === 360) {
        await page.evaluate(() => { const r = document.querySelector('.filter-rail'); if (r) r.scrollLeft = r.scrollWidth; });
        await page.waitForTimeout(300);
        await page.locator('[data-filter-league="NBA"]').click();
        await page.waitForTimeout(400);
        await page.screenshot({ path: `${out}/${name}-deslizado-nba-barra.png`, clip: { x: 0, y: 0, width, height: 190 } });
        report.push({ name: `${name}-nba`, filtered: await page.evaluate(() => document.querySelector('[data-filter-league="NBA"]')?.getAttribute('aria-pressed')) });
      }
      await ctx.close();
    }
  }
}
fs.writeFileSync(`${out}/report.json`, JSON.stringify(report, null, 2));
await browser.close();

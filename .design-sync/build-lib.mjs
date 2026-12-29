// buildCmd de /design-sync: genera frontend/build/ds (gitignored) = librería ESM + CSS + tipos.
// Uso, desde la raíz: node .design-sync/build-lib.mjs   (antes: cd frontend && npm ci)
import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const fe = join(root, 'frontend');
const out = join(fe, 'build/ds');
const req = createRequire(join(fe, 'package.json'));
const load = async (n) => import(pathToFileURL(req.resolve(n)).href);
process.chdir(fe);
rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });

const { build } = await load('vite');
const { default: react } = await load('@vitejs/plugin-react');
const { default: tailwindcss } = await load('@tailwindcss/vite');
const common = { root: fe, configFile: false, publicDir: false, logLevel: 'warn' };

// JS: React queda externo; lo demás va dentro.
await build({
  ...common,
  plugins: [react()],
  define: { 'process.env.NODE_ENV': '"production"' },
  build: {
    outDir: out, emptyOutDir: false, minify: false, cssCodeSplit: false,
    lib: { entry: join(root, '.design-sync/lib/index.ts'), formats: ['es'], fileName: () => 'index.js' },
    rollupOptions: { external: [/^react($|\/)/, /^react-dom($|\/)/], output: { codeSplitting: false } },
  },
});

// Las dependencias CommonJS (recharts) dejan __require("react"): se cambia por imports estáticos.
{
  const file = join(out, 'index.js');
  const js = readFileSync(file, 'utf8');
  const mods = [...new Set([...js.matchAll(/__require\("([^"]+)"\)/g)].map((m) => m[1]))];
  const bad = mods.filter((m) => !/^react(-dom)?($|\/)/.test(m));
  if (bad.length) throw new Error(`require sin resolver: ${bad.join(', ')}`);
  writeFileSync(file, mods.map((m, i) => `import * as __ext${i} from "${m}";\n`).join('')
    + js.replace(/__require\("([^"]+)"\)/g, (_, m) => `__ext${mods.indexOf(m)}`));
}

// CSS: el mismo index.css + Tailwind que usa la app; las fuentes se cargan como en index.html.
await build({
  ...common,
  plugins: [tailwindcss()],
  build: {
    outDir: join(out, 'css'), emptyOutDir: true, minify: false,
    rollupOptions: { input: join(fe, 'src/index.css'), output: { assetFileNames: 'style.css' } },
  },
});
const fonts = /href="(https:\/\/fonts\.googleapis\.com\/css2[^"]+)"/.exec(readFileSync(join(fe, 'index.html'), 'utf8'))?.[1];
if (!fonts) throw new Error('index.html ya no enlaza Google Fonts: revisa cómo se sirven las fuentes');
writeFileSync(join(out, 'style.css'), `@import url("${fonts.replaceAll('&amp;', '&')}");\n${readFileSync(join(out, 'css/style.css'), 'utf8')}`);

// Tipos
writeFileSync(join(out, 'tsconfig.json'), JSON.stringify({
  extends: '../../tsconfig.app.json',
  compilerOptions: {
    noEmit: false, declaration: true, emitDeclarationOnly: true, allowImportingTsExtensions: false,
    resolveJsonModule: true, rootDir: root, outDir: './types', tsBuildInfoFile: './.tsbuildinfo',
    types: [],
  },
  include: [],
  files: ['../../../.design-sync/lib/index.ts'],
}, null, 2));
execFileSync(process.execPath, [join(fe, 'node_modules/typescript/bin/tsc'), '-p', join(out, 'tsconfig.json')], { stdio: 'inherit' });
writeFileSync(join(out, 'types/index.d.ts'), "export * from './.design-sync/lib/index';\n");
writeFileSync(join(out, 'package.json'), JSON.stringify({
  name: 'oddslock-ui', version: '0.1.0', private: true, type: 'module',
  module: 'index.js', main: 'index.js', types: 'types/index.d.ts',
  peerDependencies: { react: '^19', 'react-dom': '^19' },
}, null, 2));
console.log(`ok ${out}`);

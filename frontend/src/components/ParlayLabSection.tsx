import { useEffect, useId, useMemo, useState } from 'react';
import { AlertTriangle, Layers, Minus, Pencil, Plus, Ticket, Trash2 } from 'lucide-react';
import type { ActiveSignal } from '../types';
import { UNDO_DURATION_MS, UNDO_LABEL, type Notify } from '../utils/notify';
import { isMarketOnlyPick } from '../utils/signalSummary';
import {
  AUTO_HORIZON_H,
  AUTO_SIZES,
  PARLAY_MAX_LEGS,
  PARLAY_MIN_LEGS,
  boostDec,
  boosterIssue,
  buildBoosterLegs,
  decimalToAmericanMin,
  evaluateParlay,
  isBettable,
  isLineLocked,
  legConflict,
  legEv,
  lineRange,
  marketLegProb,
  modelLegProb,
  parseDecimalOdds,
  parseProbPct,
  rankAutoLegs,
  unboostDec,
  type BoosterRule,
  type ModelLegDraft,
  type ParlayLegDraft,
  type ParlayVerdict,
  type PricedLeg,
  type SideKey,
} from '../utils/parlayLab';
import { formatMxn, getBettingLevel, getBettingLevelMeta, roundMoney, type BankrollConfig } from '../utils/trackedPicks';
import { formatGameSchedule } from '../utils/timeFormat';
import { FieldHint } from './FieldHint';
import { pct, sideLineLabel, signedOdds, teamAbbr } from './signal-detail/readFormat';

interface ParlayLabSectionProps {
  signals: ActiveSignal[];
  signalsLoading: boolean;
  bankroll: BankrollConfig;
  bankrollMxn: number;
  nowMs: number;
  onNotify?: Notify;
}

const MARKET_LABEL: Record<ActiveSignal['market'], string> = {
  spreads: 'Hándicap',
  totals: 'Total',
  moneyline: 'Ganador',
  spreads_1h: 'Hándicap · 1ª mitad',
  totals_1h: 'Total · 1ª mitad',
};
const MARKET_ORDER = Object.keys(MARKET_LABEL) as ActiveSignal['market'][];

const VERDICT: Record<ParlayVerdict, { title: string; text: string; box: string; tone: string }> = {
  ev_plus: {
    title: 'EV+',
    text: 'Sale a favor con el modelo y también con el mercado sin comisión.',
    box: 'border-[#C8F135]/55 bg-[#C8F135]/12',
    tone: 'read-lime',
  },
  model_only: {
    title: 'EV+ solo según el modelo',
    text: 'El mercado no lo confirma: depende de que el modelo tenga razón en todas las patas.',
    box: 'border-amber-300/45 bg-amber-400/12',
    tone: 'text-amber-200',
  },
  market_only: {
    title: 'EV+ solo según el mercado',
    text: 'El modelo no lo confirma.',
    box: 'border-amber-300/45 bg-amber-400/12',
    tone: 'text-amber-200',
  },
  negative: {
    title: 'EV negativo',
    text: 'La cuota no paga lo suficiente para el riesgo.',
    box: 'border-rose-400/45 bg-rose-500/14',
    tone: 'text-rose-300',
  },
};

const FIELD =
  'mt-1 min-h-[44px] w-full rounded-xl border border-white/[0.14] bg-[#090A0D]/85 px-3 py-2 text-body text-[#F3F4F6]';
const LABEL = 'block text-small font-medium read-ts';

const signedPct = (v: number): string => `${v < 0 ? '−' : '+'}${Math.abs(v * 100).toFixed(1)}%`;
const evTone = (v: number): string => (v > 0 ? 'read-lime' : 'text-rose-300');
const oddsText = (dec: number): string => `${signedOdds(decimalToAmericanMin(dec))} (${dec.toFixed(2)})`;
const matchup = (s: ActiveSignal): string => `${teamAbbr(s, s.away_team)} @ ${teamAbbr(s, s.home_team)}`;

interface BoosterDraft {
  name: string;
  pct: string;
  legs: string;
  odds: string;
  max: string;
  league: 'NFL' | 'NBA' | 'NFL y NBA';
}
const BOOSTERS: BoosterDraft[] = [
  { name: 'NFL +80%', pct: '80', legs: '10', odds: '-333', max: '50', league: 'NFL' },
  { name: 'NFL +20%', pct: '20', legs: '4', odds: '-167', max: '', league: 'NFL' },
  { name: 'NBA +20%', pct: '20', legs: '4', odds: '-167', max: '', league: 'NBA' },
];
const LEAGUES: Record<BoosterDraft['league'], BoosterRule['sports']> = {
  NFL: ['NFL'],
  NBA: ['NBA'],
  'NFL y NBA': ['NFL', 'NBA'],
};

function parseBooster(d: BoosterDraft): BoosterRule | null {
  const minDec = parseDecimalOdds(d.odds);
  const [pctNum, minLegs, max] = [Number(d.pct), Number(d.legs), Number(d.max)];
  if (!(pctNum > 0 && pctNum <= 500) || minDec === null || !(max >= 0)) return null;
  if (!Number.isInteger(minLegs) || minLegs < PARLAY_MIN_LEGS || minLegs > PARLAY_MAX_LEGS) return null;
  return { pct: pctNum, minLegs, minDec, maxStake: max || null, sports: LEAGUES[d.league] };
}

// El boleto en curso vive solo en esta sesión (sin localStorage ni Firestore).
let draftCache: { legs: ParlayLegDraft[]; ticket: string; booster: BoosterDraft; boosted: boolean } = {
  legs: [],
  ticket: '',
  booster: BOOSTERS[0],
  boosted: false,
};
let nextId = 0;
const newId = (): string => `leg-${(nextId += 1)}`;

export function ParlayLabSection({
  signals,
  signalsLoading,
  bankroll,
  bankrollMxn,
  nowMs,
  onNotify,
}: ParlayLabSectionProps) {
  const uid = useId();
  const [legs, setLegs] = useState<ParlayLegDraft[]>(draftCache.legs);
  const [ticket, setTicket] = useState(draftCache.ticket);
  const [booster, setBooster] = useState(draftCache.booster);
  const [boosted, setBoosted] = useState(draftCache.boosted);
  const [editing, setEditing] = useState<string | null>(null);
  useEffect(() => {
    draftCache = { legs, ticket, booster, boosted };
  }, [legs, ticket, booster, boosted]);
  const rule = useMemo(() => parseBooster(booster), [booster]);

  const open = useMemo(
    () =>
      signals
        .filter((s) => isBettable(s, nowMs))
        .sort((a, b) => a.commence_time.localeCompare(b.commence_time) || a.game_id.localeCompare(b.game_id)),
    [signals, nowMs]
  );
  const games = useMemo(() => [...new Map(open.map((s) => [s.game_id, s])).values()], [open]);
  const autoPool = useMemo(() => rankAutoLegs(open, nowMs), [open, nowMs]);
  const [builder, setBuilder] = useState<'auto' | 'booster'>('auto');
  const [size, setSize] = useState<number>(2);
  const auto = autoPool.slice(0, size);
  const autoDec = auto.reduce((acc, l) => acc * l.dec, 1);
  const autoResult = auto.length === size ? evaluateParlay(auto, autoDec) : null;

  // Constructor de la pata
  const [mode, setMode] = useState<'model' | 'promo'>('model');
  const [gameSel, setGameSel] = useState('');
  const [marketSel, setMarketSel] = useState<ActiveSignal['market']>('spreads');
  const [sideSel, setSideSel] = useState<SideKey | null>(null);
  const [lineSel, setLineSel] = useState<number | null>(null);
  const [legOdds, setLegOdds] = useState('');
  const [promo, setPromo] = useState({ label: '', odds: '', prob: '' });

  const gameId = games.some((g) => g.game_id === gameSel) ? gameSel : (games[0]?.game_id ?? '');
  const gameMarkets = MARKET_ORDER.filter((m) => open.some((s) => s.game_id === gameId && s.market === m));
  const market = gameMarkets.includes(marketSel) ? marketSel : gameMarkets[0];
  const signal = open.find((s) => s.game_id === gameId && s.market === market);
  const side = signal && (signal.sides.find((s) => s.key === sideSel) ?? signal.sides.find((s) => s.key === signal.side_key));
  const line = side ? (lineSel ?? side.market_line) : 0;
  const conflict = signal ? legConflict(legs, signal) : null;
  const legOddsBad = legOdds.trim() !== '' && parseDecimalOdds(legOdds) === null;
  const preview =
    signal && side ? { model: modelLegProb(signal, side, line), market: marketLegProb(signal, side, line) } : null;

  /** Undo, no confirm: quitar o vaciar se aplica al instante y se puede deshacer. */
  const replaceLegs = (next: ParlayLegDraft[], nextTicket: string, message: string, nextBoosted = boosted) => {
    const prev = { legs, ticket, boosted };
    setLegs(next);
    setBoosted(nextBoosted);
    setTicket(nextTicket);
    onNotify?.({
      message,
      actionLabel: UNDO_LABEL,
      durationMs: UNDO_DURATION_MS,
      onAction: () => {
        setLegs(prev.legs);
        setBoosted(prev.boosted);
        setTicket(prev.ticket);
      },
    });
  };

  const resetLine = () => {
    setSideSel(null);
    setLineSel(null);
    setLegOdds('');
  };

  const addLeg = () => {
    if (!signal || !side || conflict || legOddsBad || !preview?.market) return;
    setLegs((prev) => [
      ...prev,
      { kind: 'model', id: newId(), gameId, market: signal.market, sideKey: side.key, line, oddsRaw: legOdds },
    ]);
    resetLine();
    onNotify?.({ message: `Pata agregada: ${legLabel(signal, side, line)}` });
  };

  const promoDec = parseDecimalOdds(promo.odds);
  const promoProb = parseProbPct(promo.prob);
  const addPromo = () => {
    if (promoDec === null || promoProb === null) return;
    setLegs((prev) => [
      ...prev,
      { kind: 'promo', id: newId(), label: promo.label.trim() || 'Pata promocional', oddsRaw: promo.odds, probRaw: promo.prob },
    ]);
    setPromo({ label: '', odds: '', prob: '' });
    onNotify?.({ message: 'Pata promocional agregada' });
  };

  const rows = legs.map((leg) => {
    if (leg.kind === 'promo') {
      const p = (parseProbPct(leg.probRaw) ?? 0) / 100;
      const prob = { win: p, loss: 1 - p, push: 0 };
      const priced: PricedLeg = { id: leg.id, promo: true, model: prob, market: prob, dec: parseDecimalOdds(leg.oddsRaw) };
      return { leg, priced, signal: null, side: null };
    }
    const s = open.find((x) => x.game_id === leg.gameId && x.market === leg.market) ?? null;
    const sd = s?.sides.find((x) => x.key === leg.sideKey) ?? null;
    const l = s && sd && isLineLocked(s) ? sd.market_line : leg.line;
    const mk = s && sd ? marketLegProb(s, sd, l) : null;
    const priced: PricedLeg | null =
      s && sd && mk
        ? { id: leg.id, promo: false, model: modelLegProb(s, sd, l), market: mk, dec: parseDecimalOdds(leg.oddsRaw) }
        : null;
    return { leg: { ...leg, line: l } as ModelLegDraft, priced, signal: s, side: sd };
  });
  const missing = rows.filter((r) => r.priced === null).length;
  const pricedLegs = rows.flatMap((r) => (r.priced ? [r.priced] : []));

  const ticketDec = parseDecimalOdds(ticket);
  const ticketBad = ticket.trim() !== '' && ticketDec === null;
  const level = getBettingLevelMeta(getBettingLevel(bankroll));
  const issue = !boosted
    ? null
    : rule
      ? boosterIssue(
          rows.map((r) => ({ sport: r.signal?.sport ?? null, dec: parseDecimalOdds(r.leg.oddsRaw) })),
          rule
        )
      : 'Corrige las reglas del booster.';
  const boost = boosted && !issue ? rule : null;
  const result = missing === 0 ? evaluateParlay(pricedLegs, ticketDec, level.kellyFactor, boost) : null;
  const verdict = result?.verdict ? VERDICT[result.verdict] : null;
  const stake = result ? roundMoney(Math.min(bankrollMxn * result.stakeFraction, boost?.maxStake ?? Infinity)) : 0;
  const skipCount = rows.filter((r) => r.signal && r.side && !isPickSide(r.signal, r.side.key)).length;

  const patchLeg = (id: string, patch: Partial<Pick<ModelLegDraft, 'line' | 'oddsRaw'>>) =>
    setLegs((prev) => prev.map((l) => (l.id === id && l.kind === 'model' ? { ...l, ...patch } : l)));
  const showTicket = () => document.getElementById(`${uid}-ticket`)?.scrollIntoView({ block: 'start' });

  return (
    <div className="space-y-4">
      <section className="elevated-card rounded-2xl p-4 sm:rounded-3xl sm:p-6" aria-labelledby={`${uid}-title`}>
        <p className="mono-nums text-small font-semibold tracking-[0.14em] text-[#9CA3AF] uppercase">Mis picks</p>
        <h2
          id={`${uid}-title`}
          className="font-display-condensed mt-1 flex items-center gap-2 text-display font-extrabold text-[#F8FAFC]"
        >
          <Layers className="h-5 w-5 text-[#C8F135]" aria-hidden="true" />
          <span>Parlay Lab</span>
        </h2>
        <p className="mt-1 max-w-2xl text-small read-ts">
          El parlay con más probabilidad de ganar, armado solo con jugadas EV+ de la app.
        </p>

        {signalsLoading && games.length === 0 ? (
          <div className="mt-4" role="status" aria-label="Cargando partidos">
            <div className="skeleton-line h-24 w-full" />
          </div>
        ) : (
          <>
          {/* Armador automático: jugadas EV+ más probables, de dobles a 4 patas */}
          <section className="read-card mt-4 space-y-3" aria-labelledby={`${uid}-auto`}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 id={`${uid}-auto`} className="text-title font-bold read-tp">
                {builder === 'auto' ? 'Parlay EV+ más probable' : 'Parlay para tu booster'}
              </h3>
              <div className="read-seg" role="group" aria-label="Tipo de parlay">
                <button type="button" className="read-seg-btn" aria-pressed={builder === 'auto'} onClick={() => setBuilder('auto')}>
                  Normal
                </button>
                <button
                  type="button"
                  className="read-seg-btn"
                  aria-pressed={builder === 'booster'}
                  onClick={() => setBuilder('booster')}
                >
                  Booster
                </button>
              </div>
            </div>
            {builder === 'booster' ? (
              <BoosterBuilder
                signals={open}
                nowMs={nowMs}
                draft={booster}
                rule={rule}
                onChange={setBooster}
                onUse={(next) => {
                  replaceLegs(next, '', `Boleto con booster ${booster.name}`, true);
                  showTicket();
                }}
              />
            ) : (
              <>
            <div className="read-seg" role="group" aria-label="Número de patas">
              {AUTO_SIZES.map((n) => (
                <button
                  key={n}
                  type="button"
                  className="read-seg-btn"
                  aria-pressed={size === n}
                  onClick={() => setSize(n)}
                >
                  {n === 2 ? 'Doble' : n === 3 ? 'Triple' : `${n} patas`}
                </button>
              ))}
            </div>
            {!autoResult ? (
              <p role="status" className="text-small read-ts">
                {autoPool.length === 0
                  ? `No hay jugadas EV+ en las próximas ${AUTO_HORIZON_H} horas. No apostar también es una decisión.`
                  : `Solo hay ${autoPool.length} ${autoPool.length === 1 ? 'jugada' : 'jugadas'} EV+ en partidos distintos en las próximas ${AUTO_HORIZON_H} horas. No agregamos patas malas para completar.`}
              </p>
            ) : (
              <>
                <ol className="grid gap-2 lg:grid-cols-2">
                  {auto.map(({ signal: s, model, dec, id }) => {
                    const sd = s.sides.find((x) => x.key === s.side_key);
                    return (
                      <li key={id} className="read-tile flex items-center justify-between gap-3 px-3 py-2">
                        <div className="min-w-0">
                          <p className="num text-small font-bold read-tp">
                            {sd ? legLabel(s, sd, sd.market_line) : s.recommended_side}{' '}
                            <span className="read-tm">{signedOdds(s.side_odds)}</span>
                          </p>
                          <p className="text-caption read-tm">
                            {matchup(s)} · {formatGameSchedule(s.commence_time, nowMs).dateLabel}
                          </p>
                        </div>
                        <p className="num shrink-0 text-right text-small font-bold read-tp">
                          {pct(model.win * 100)}
                          <span className="block text-caption read-lime">EV {signedPct(legEv(model, dec))}</span>
                        </p>
                      </li>
                    );
                  })}
                </ol>
                <div className="grid grid-cols-3 gap-2">
                  <Tile label="Ganas" value={pct(autoResult.model.win * 100)} lime />
                  <Tile label="Paga ≈" value={signedOdds((autoDec - 1) * 100)} />
                  <Tile label="EV" value={signedPct(autoResult.model.ev ?? 0)} lime />
                </div>
                <p className="text-small read-ts">
                  Tu casa debe pagar{' '}
                  <strong className="num read-tp">{signedOdds(decimalToAmericanMin(autoResult.model.fairDec))}</strong> o más
                  para que sea EV+ con el modelo. Con el mercado sin comisión solo lo es desde{' '}
                  <strong className="num read-tp">{signedOdds(decimalToAmericanMin(autoResult.market.fairDec))}</strong>.
                </p>
                <button
                  type="button"
                  className="read-btn read-btn-primary w-full"
                  onClick={() => {
                    replaceLegs(
                      auto.map(({ signal: s }) => ({
                        kind: 'model',
                        id: newId(),
                        gameId: s.game_id,
                        market: s.market,
                        sideKey: s.side_key,
                        line: s.side_market_line,
                        oddsRaw: String(s.side_odds),
                      })),
                      `+${Math.round((autoDec - 1) * 100)}`,
                      `Parlay de ${size} patas en tu boleto`,
                      false
                    );
                    showTicket();
                  }}
                >
                  <Ticket className="h-4 w-4" aria-hidden="true" />
                  Pasar a mi boleto
                </button>
              </>
            )}
              </>
            )}
          </section>
          <div className="mt-4 grid items-start gap-4 lg:grid-cols-2">
            {/* Agregar patas a mano */}
            <section className="read-card min-w-0 space-y-3" aria-labelledby={`${uid}-add`}>
              <h3 id={`${uid}-add`} className="read-eyebrow">
                Ármalo tú
              </h3>
              <div className="read-seg" role="group" aria-label="Tipo de pata">
                <button type="button" className="read-seg-btn" aria-pressed={mode === 'model'} onClick={() => setMode('model')}>
                  Partido
                </button>
                <button type="button" className="read-seg-btn" aria-pressed={mode === 'promo'} onClick={() => setMode('promo')}>
                  Promoción
                </button>
              </div>

              {mode === 'promo' ? (
                <>
                  <div>
                    <label htmlFor={`${uid}-plabel`} className={LABEL}>
                      Jugada
                    </label>
                    <input
                      id={`${uid}-plabel`}
                      type="text"
                      maxLength={60}
                      className={FIELD}
                      placeholder="J. Love 0.5+ yardas de pase"
                      value={promo.label}
                      onChange={(e) => setPromo({ ...promo, label: e.target.value })}
                    />
                  </div>
                  <div className="grid grid-cols-2 gap-2.5">
                    <div>
                      <label htmlFor={`${uid}-podds`} className={LABEL}>
                        Cuota
                      </label>
                      <input
                        id={`${uid}-podds`}
                        type="text"
                        className={`${FIELD} num`}
                        placeholder="-333"
                        aria-describedby={`${uid}-podds-h`}
                        value={promo.odds}
                        onChange={(e) => setPromo({ ...promo, odds: e.target.value })}
                      />
                      <FieldHint
                        id={`${uid}-podds-h`}
                        hint="-333 o 1.30"
                        error={promo.odds.trim() && promoDec === null ? 'Escríbela como -333 o 1.30' : null}
                      />
                    </div>
                    <div>
                      <label htmlFor={`${uid}-pprob`} className={LABEL}>
                        Tu probabilidad
                      </label>
                      <input
                        id={`${uid}-pprob`}
                        type="text"
                        inputMode="decimal"
                        className={`${FIELD} num`}
                        placeholder="99"
                        aria-describedby={`${uid}-pprob-h`}
                        value={promo.prob}
                        onChange={(e) => setPromo({ ...promo, prob: e.target.value })}
                      />
                      <FieldHint
                        id={`${uid}-pprob-h`}
                        hint="En %, menos de 100"
                        error={promo.prob.trim() && promoProb === null ? 'Escribe un número entre 0 y 100' : null}
                      />
                    </div>
                  </div>
                  <p className="text-caption read-tm">
                    Aquí no hay modelo: el resultado depende de tu probabilidad. Se toma como independiente de las demás patas.
                  </p>
                  <button
                    type="button"
                    className="read-btn read-btn-primary w-full disabled:opacity-50"
                    disabled={promoDec === null || promoProb === null}
                    onClick={addPromo}
                  >
                    <Plus className="h-4 w-4" aria-hidden="true" />
                    Agregar promoción
                  </button>
                </>
              ) : !signal || !side ? (
                <p className="text-small read-ts">No hay partidos por jugar con línea en este momento.</p>
              ) : (
                <>
                  <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                    <div className="min-w-0">
                      <label htmlFor={`${uid}-game`} className={LABEL}>
                        Partido
                      </label>
                      <select
                        id={`${uid}-game`}
                        className={FIELD}
                        value={gameId}
                        onChange={(e) => {
                          setGameSel(e.target.value);
                          resetLine();
                        }}
                      >
                        {games.map((g) => (
                          <option key={g.game_id} value={g.game_id}>
                            {g.sport} · {matchup(g)} · {formatGameSchedule(g.commence_time, nowMs).dateLabel}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="min-w-0">
                      <label htmlFor={`${uid}-market`} className={LABEL}>
                        Mercado
                      </label>
                      <select
                        id={`${uid}-market`}
                        className={FIELD}
                        value={market}
                        onChange={(e) => {
                          setMarketSel(e.target.value as ActiveSignal['market']);
                          resetLine();
                        }}
                      >
                        {gameMarkets.map((m) => (
                          <option key={m} value={m}>
                            {MARKET_LABEL[m]}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>
                  <div className="grid grid-cols-2 gap-2" role="group" aria-label="Lado">
                    {signal.sides.map((s) => (
                      <button
                        key={s.key}
                        type="button"
                        className="read-btn"
                        aria-pressed={s.key === side.key}
                        onClick={() => {
                          setSideSel(s.key);
                          setLineSel(null);
                        }}
                      >
                        {legLabel(signal, s, s.market_line)}
                      </button>
                    ))}
                  </div>
                  {!isLineLocked(signal) && (
                    <div>
                      <label htmlFor={`${uid}-line`} className="flex items-center justify-between gap-2 text-small read-ts">
                        <span>Tu línea</span>
                        <output htmlFor={`${uid}-line`} className="num text-title font-bold read-lime">
                          {legLabel(signal, side, line)}
                        </output>
                      </label>
                      <LineSlider
                        id={`${uid}-line`}
                        value={line}
                        center={side.market_line}
                        span={lineRange(signal)}
                        floor={side.key === 'over' || side.key === 'under' ? 0.5 : -Infinity}
                        onChange={setLineSel}
                      />
                    </div>
                  )}
                  <div className="grid grid-cols-2 gap-2" aria-live="polite">
                    <Tile label="Modelo" value={probText(preview?.model)} lime />
                    <Tile label="Solo mercado" value={probText(preview?.market)} />
                  </div>
                  <div>
                    <label htmlFor={`${uid}-lodds`} className={LABEL}>
                      Cuota de esta pata (opcional)
                    </label>
                    <input
                      id={`${uid}-lodds`}
                      type="text"
                      className={`${FIELD} num`}
                      placeholder="-450"
                      aria-describedby={`${uid}-lodds-h`}
                      value={legOdds}
                      onChange={(e) => setLegOdds(e.target.value)}
                    />
                    <FieldHint
                      id={`${uid}-lodds-h`}
                      hint="Si tu casa la muestra, verás si esta pata suma o resta."
                      error={legOddsBad ? 'Escríbela como -450 o 1.22' : null}
                    />
                  </div>
                  {(conflict || !preview?.market) && (
                    <p role="status" className="text-small text-amber-200">
                      {conflict ?? 'Falta el precio de un lado: sin él no se puede calcular el mercado sin comisión.'}
                    </p>
                  )}
                  <button
                    type="button"
                    className="read-btn read-btn-primary w-full disabled:opacity-50"
                    disabled={Boolean(conflict) || legOddsBad || !preview?.market}
                    onClick={addLeg}
                  >
                    <Plus className="h-4 w-4" aria-hidden="true" />
                    Agregar pata
                  </button>
                </>
              )}
            </section>

            {/* Boleto */}
            <section className="read-card min-w-0 space-y-3" aria-labelledby={`${uid}-ticket`}>
              <div className="flex items-center justify-between gap-2">
                <h3 id={`${uid}-ticket`} className="read-eyebrow">
                  Tu boleto{legs.length > 0 ? ` · ${legs.length} ${legs.length === 1 ? 'pata' : 'patas'}` : ''}
                </h3>
                {legs.length > 0 && (
                  <button
                    type="button"
                    className="read-link -my-2.5 min-h-[44px] px-2 text-small"
                    onClick={() => replaceLegs([], '', 'Boleto vacío', false)}
                  >
                    Vaciar
                  </button>
                )}
              </div>
              {legs.length === 0 ? (
                <p className="text-small read-ts">Agrega al menos {PARLAY_MIN_LEGS} patas para ver el resultado.</p>
              ) : (
                <ul className="space-y-2">
                  {rows.map(({ leg, priced, signal: s, side: sd }) => {
                    const title = leg.kind === 'promo' ? leg.label : s && sd ? legLabel(s, sd, leg.line) : 'Pata sin línea';
                    return (
                      <li key={leg.id} className="read-tile flex flex-wrap items-start gap-2 py-2 pr-1 pl-3">
                        <div className="min-w-0 flex-1">
                          <p className="num flex flex-wrap items-center gap-x-2 text-small font-bold read-tp">
                            {title}
                            {s && sd && (
                              <span
                                className={`rounded-full border px-2 text-caption ${
                                  isPickSide(s, sd.key) ? 'border-[#C8F135]/45 text-[#C8F135]' : 'border-white/[0.14] read-tm'
                                }`}
                              >
                                {isPickSide(s, sd.key)
                                  ? s.verdict === 'MAYBE'
                                    ? 'Solo modelo'
                                    : isMarketOnlyPick(s)
                                      ? 'Solo mercado'
                                      : 'Pick'
                                  : 'Sin valor'}
                              </span>
                            )}
                          </p>
                          <p className="text-caption read-tm">
                            {leg.kind === 'promo'
                              ? `Promoción · ${leg.oddsRaw} · tu estimación`
                              : s
                                ? `${matchup(s)} · ${MARKET_LABEL[s.market]} · ${formatGameSchedule(s.commence_time, nowMs).dateLabel}`
                                : 'El partido ya empezó o perdió su línea: quítala.'}
                          </p>
                          {priced && (
                            <p className="num mt-0.5 text-caption read-ts">
                              {priced.promo ? (
                                pct(priced.model.win * 100)
                              ) : (
                                <>
                                  Modelo {pct(priced.model.win * 100)} · Mercado {pct(priced.market.win * 100)}
                                </>
                              )}
                              {priced.dec !== null && (
                                <strong className={evTone(legEv(priced.model, priced.dec))}>
                                  {' '}
                                  · {legEv(priced.model, priced.dec) > 0 ? 'suma' : 'resta'}{' '}
                                  {signedPct(legEv(priced.model, priced.dec))}
                                </strong>
                              )}
                            </p>
                          )}
                        </div>
                        {s && sd && (
                          <button
                            type="button"
                            className="-mr-2 inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-full read-tm hover:text-[#F3F4F6]"
                            aria-label={`Editar ${title}`}
                            aria-expanded={editing === leg.id}
                            onClick={() => setEditing(editing === leg.id ? null : leg.id)}
                          >
                            <Pencil className="h-4 w-4" aria-hidden="true" />
                          </button>
                        )}
                        <button
                          type="button"
                          className="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-full read-tm hover:text-rose-300"
                          aria-label={`Quitar ${title}`}
                          onClick={() => replaceLegs(legs.filter((x) => x.id !== leg.id), ticket, `Quitaste ${title}`)}
                        >
                          <Trash2 className="h-4 w-4" aria-hidden="true" />
                        </button>
                        {editing === leg.id && leg.kind === 'model' && s && sd && (
                          <div className="flex basis-full items-end gap-2 pr-2 pb-1">
                            {!isLineLocked(s) &&
                              [-0.5, 0.5].map((d) => (
                                <button
                                  key={d}
                                  type="button"
                                  className="read-btn w-11 shrink-0"
                                  aria-label={d < 0 ? 'Bajar media línea' : 'Subir media línea'}
                                  onClick={() => patchLeg(leg.id, { line: clampLine(s, sd, leg.line + d) })}
                                >
                                  {d < 0 ? (
                                    <Minus className="h-4 w-4" aria-hidden="true" />
                                  ) : (
                                    <Plus className="h-4 w-4" aria-hidden="true" />
                                  )}
                                </button>
                              ))}
                            <label className="min-w-0 flex-1 text-caption read-tm">
                              Cuota
                              <input
                                type="text"
                                className={`${FIELD} num`}
                                placeholder="-333"
                                value={leg.oddsRaw}
                                onChange={(e) => patchLeg(leg.id, { oddsRaw: e.target.value })}
                              />
                            </label>
                          </div>
                        )}
                      </li>
                    );
                  })}
                </ul>
              )}
              {skipCount > 0 && (
                <p className="text-caption read-tm">
                  «Sin valor» es el veredicto de la app en la línea principal de ese lado ({skipCount} de {legs.length}).
                </p>
              )}

              {legs.length > 0 && (
                <label className="flex min-h-[44px] items-center gap-2.5 text-small read-tp">
                  <input
                    type="checkbox"
                    className="h-5 w-5 accent-[#C8F135]"
                    checked={boosted}
                    onChange={(e) => setBoosted(e.target.checked)}
                  />
                  Aplicar booster {booster.name}
                </label>
              )}
              {issue && (
                <p role="status" className="text-small text-amber-200">
                  {issue} El cálculo va sin boost.
                </p>
              )}
              <div>
                <label htmlFor={`${uid}-odds`} className={LABEL}>
                  {boosted ? 'Cuota total sin el boost' : 'Cuota total del boleto'}
                </label>
                <input
                  id={`${uid}-odds`}
                  type="text"
                  className={`${FIELD} num`}
                  placeholder="+348"
                  aria-describedby={`${uid}-odds-h`}
                  aria-invalid={ticketBad || undefined}
                  value={ticket}
                  onChange={(e) => setTicket(e.target.value)}
                />
                <FieldHint
                  id={`${uid}-odds-h`}
                  hint="La que muestra tu casa: +348 o 4.48"
                  error={ticketBad ? 'Escríbela como +348 o 4.48' : null}
                />
              </div>

              <div className="space-y-3" aria-live="polite">
                {missing > 0 && (
                  <p className="text-small text-amber-200">Quita la pata sin línea para calcular el boleto.</p>
                )}
                {result && (
                  <>
                    {boost && ticketDec !== null && (
                      <p className="text-small read-ts">
                        Con el boost paga{' '}
                        <strong className="num read-lime">{signedOdds((boostDec(ticketDec, boost.pct) - 1) * 100)}</strong>. Revisa
                        que cada pata pague <span className="num">{booster.odds}</span> o mejor.
                      </p>
                    )}
                    {verdict && (
                      <div className={`rounded-xl border px-3.5 py-3 ${verdict.box}`}>
                        <p className={`text-title font-bold ${verdict.tone}`}>{verdict.title}</p>
                        <p className="mt-0.5 text-small read-tp">{verdict.text}</p>
                      </div>
                    )}
                    <table className="read-table w-full">
                      <thead>
                        <tr>
                          <th scope="col">
                            <span className="sr-only">Dato</span>
                          </th>
                          <th scope="col">Modelo</th>
                          <th scope="col">Mercado</th>
                        </tr>
                      </thead>
                      <tbody className="num">
                        <tr>
                          <th scope="row">Ganas todo</th>
                          <td>{pct(result.model.win * 100)}</td>
                          <td>{pct(result.market.win * 100)}</td>
                        </tr>
                        <tr>
                          <th scope="row">Cuota justa</th>
                          <td>{signedOdds(decimalToAmericanMin(result.model.fairDec))}</td>
                          <td>{signedOdds(decimalToAmericanMin(result.market.fairDec))}</td>
                        </tr>
                        {result.model.ev !== null && result.market.ev !== null && (
                          <tr>
                            <th scope="row">EV</th>
                            <td className={`font-bold ${evTone(result.model.ev)}`}>{signedPct(result.model.ev)}</td>
                            <td className={`font-bold ${evTone(result.market.ev)}`}>{signedPct(result.market.ev)}</td>
                          </tr>
                        )}
                      </tbody>
                    </table>
                    <p className="text-small read-ts">
                      Acepta solo si {boost ? 'sin el boost ' : ''}paga{' '}
                      <strong className="num read-tp">
                        {oddsText(boost ? unboostDec(result.minDec, boost.pct) : result.minDec)}
                      </strong>{' '}
                      o más.
                      {result.verdict === 'ev_plus' && (
                        <>
                          {' '}
                          Monto sugerido: <strong className="num read-lime">{formatMxn(stake)}</strong>{' '}
                          ({((stake / Math.max(1, bankrollMxn)) * 100).toFixed(2)}% de tu banca).
                        </>
                      )}
                    </p>
                    <p className="text-small read-ts">
                      Lo normal es perder{' '}
                      <strong className="num read-tp">
                        {Math.round((1 - Math.min(result.model.win, result.market.win)) * 100)} de cada 100
                      </strong>{' '}
                      boletos como este.
                    </p>
                    {result.withoutPromo && (
                      <div className="flex items-start gap-2 rounded-xl border border-amber-300/45 bg-amber-400/12 px-3.5 py-2.5 text-small text-amber-200">
                        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                        <p>
                          Si tu casa anula la promoción, queda en{' '}
                          <strong className="num">{signedOdds((result.withoutPromo.dec - 1) * 100)}</strong> con EV{' '}
                          <strong className="num">{signedPct(result.withoutPromo.modelEv)}</strong> (modelo) y{' '}
                          <strong className="num">{signedPct(result.withoutPromo.marketEv)}</strong> (mercado). Revisa sus reglas.
                        </p>
                      </div>
                    )}
                  </>
                )}
              </div>
            </section>
          </div>
          </>
        )}
        <p className="mt-3 text-caption read-tm">
          Son estimaciones, no garantizan ganancias. Las líneas alternas extienden el modelo lejos de la línea principal y
          no están validadas ahí. El boleto se borra al cerrar la app.
        </p>
      </section>

    </div>
  );
}

const isPickSide = (s: ActiveSignal, key: SideKey): boolean => s.verdict !== 'SKIP' && s.side_key === key;

function legLabel(signal: ActiveSignal, side: ActiveSignal['sides'][number], line: number): string {
  const suffix = signal.market.endsWith('_1h') ? ' 1H' : '';
  if (signal.market === 'moneyline') return `${teamAbbr(signal, side.team)} gana`;
  return `${sideLineLabel(signal, side, line)}${suffix}`;
}

const clampLine = (s: ActiveSignal, side: ActiveSignal['sides'][number], line: number): number => {
  const span = lineRange(s);
  const floor = side.key === 'over' || side.key === 'under' ? 0.5 : -Infinity;
  return Math.max(floor, side.market_line - span, Math.min(side.market_line + span, line));
};

const probText = (p: { win: number } | null | undefined): string => (p ? pct(p.win * 100) : '—');

function Tile({ label, value, lime = false }: { label: string; value: string; lime?: boolean }) {
  return (
    <div className="read-tile min-w-0 px-2.5 py-2">
      <p className="text-caption read-tm">{label}</p>
      <p className={`num text-body font-bold whitespace-nowrap sm:text-title ${lime ? 'read-lime' : 'read-tp'}`}>{value}</p>
    </div>
  );
}

interface BoosterBuilderProps {
  signals: ActiveSignal[];
  nowMs: number;
  draft: BoosterDraft;
  rule: BoosterRule | null;
  onChange: (d: BoosterDraft) => void;
  onUse: (legs: ParlayLegDraft[]) => void;
}

const BOOSTER_FIELDS = [
  ['pct', 'Boost %'],
  ['legs', 'Patas mínimas'],
  ['odds', 'Momio mínimo'],
  ['max', 'Máximo (MXN)'],
] as const;

function BoosterBuilder({ signals, nowMs, draft, rule, onChange, onUse }: BoosterBuilderProps) {
  const built = useMemo(() => (rule ? buildBoosterLegs(signals, nowMs, rule) : null), [signals, nowMs, rule]);
  const edit = (patch: Partial<BoosterDraft>) => {
    const next = { ...draft, ...patch };
    onChange({ ...next, name: `${next.league} +${next.pct}%` });
  };
  const win = (key: 'model' | 'market') => built?.legs.reduce((acc, l) => acc * l[key].win, 1) ?? 0;
  return (
    <>
      <div className="grid grid-cols-3 gap-2" role="group" aria-label="Booster">
        {BOOSTERS.map((b) => (
          <button key={b.name} type="button" className="read-btn num" aria-pressed={draft.name === b.name} onClick={() => onChange(b)}>
            {b.name}
          </button>
        ))}
      </div>
      <details>
        <summary className="read-link flex min-h-[44px] cursor-pointer items-center text-small">
          {draft.legs} patas de {draft.odds} o mejor · cambiar reglas
        </summary>
        <div className="grid grid-cols-2 gap-2.5 pb-1 lg:grid-cols-5">
          {BOOSTER_FIELDS.map(([key, label]) => (
            <label key={key} className={LABEL}>
              {label}
              <input
                type="text"
                className={`${FIELD} num`}
                placeholder={key === 'max' ? 'Sin tope' : undefined}
                value={draft[key]}
                onChange={(e) => edit({ [key]: e.target.value })}
              />
            </label>
          ))}
          <label className={LABEL}>
            Liga
            <select
              className={FIELD}
              value={draft.league}
              onChange={(e) => edit({ league: e.target.value as BoosterDraft['league'] })}
            >
              {Object.keys(LEAGUES).map((l) => (
                <option key={l}>{l}</option>
              ))}
            </select>
          </label>
        </div>
      </details>
      {!rule || !built ? (
        <p role="status" className="text-small text-amber-200">
          Revisa las reglas: de {PARLAY_MIN_LEGS} a {PARLAY_MAX_LEGS} patas y un momio como -333.
        </p>
      ) : built.legs.length === 0 ? (
        <p role="status" className="text-small read-ts">
          Solo hay {built.games} partidos de {draft.league} con línea útil en las próximas {AUTO_HORIZON_H} horas y el booster
          pide {rule.minLegs}.
        </p>
      ) : (
        <>
          <ol className="grid gap-2 lg:grid-cols-2">
            {built.legs.map((l) => (
              <li key={l.id} className="read-tile flex items-center justify-between gap-3 px-3 py-2">
                <div className="min-w-0">
                  <p className="num text-small font-bold read-tp">{legLabel(l.signal, l.side, l.line)}</p>
                  <p className="text-caption read-tm">
                    {matchup(l.signal)} · {formatGameSchedule(l.signal.commence_time, nowMs).dateLabel}
                  </p>
                </div>
                <p className="num shrink-0 text-right text-small font-bold read-tp">
                  {pct(l.market.win * 100)}
                  <span className="block text-caption read-lime">pide {signedOdds(decimalToAmericanMin(l.askDec))}</span>
                </p>
              </li>
            ))}
          </ol>
          <div className="grid grid-cols-3 gap-2">
            <Tile label="Ganas" value={pct(Math.min(win('model'), win('market')) * 100)} lime />
            <Tile label="Mín. sin boost" value={signedOdds(decimalToAmericanMin(built.rawMinDec))} />
            <Tile label="Con boost" value={signedOdds((boostDec(built.rawMinDec, rule.pct) - 1) * 100)} />
          </div>
          <p className="text-small read-ts">
            Es EV+ si tu casa cobra menos de <strong className="num read-tp">{pct(built.maxMargin * 100)}</strong> de comisión por
            pata. Busca cada línea; si no llega a <span className="num">{draft.odds}</span>, muévela en tu boleto.
          </p>
          <button
            type="button"
            className="read-btn read-btn-primary w-full"
            onClick={() =>
              onUse(
                built.legs.map((l) => ({
                  kind: 'model',
                  id: newId(),
                  gameId: l.signal.game_id,
                  market: l.signal.market,
                  sideKey: l.side.key,
                  line: l.line,
                  oddsRaw: '',
                }))
              )
            }
          >
            <Ticket className="h-4 w-4" aria-hidden="true" />
            Pasar a mi boleto
          </button>
        </>
      )}
    </>
  );
}

interface LineSliderProps {
  id: string;
  value: number;
  center: number;
  span: number;
  floor: number;
  onChange: (v: number) => void;
}

function LineSlider({ id, value, center, span, floor, onChange }: LineSliderProps) {
  const min = Math.max(floor, center - span);
  const max = center + span;
  const step = (d: number) => onChange(Math.min(max, Math.max(min, value + d)));
  return (
    <div className="flex items-center gap-2">
      <button type="button" className="read-btn w-11 shrink-0" aria-label="Bajar media línea" onClick={() => step(-0.5)}>
        <Minus className="h-4 w-4" aria-hidden="true" />
      </button>
      <input
        id={id}
        type="range"
        className="read-range min-w-0"
        min={min}
        max={max}
        step={0.5}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        style={{ ['--fill' as string]: `${((value - min) / (max - min)) * 100}%` }}
      />
      <button type="button" className="read-btn w-11 shrink-0" aria-label="Subir media línea" onClick={() => step(0.5)}>
        <Plus className="h-4 w-4" aria-hidden="true" />
      </button>
    </div>
  );
}

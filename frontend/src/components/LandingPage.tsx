import { useMemo, useState } from 'react';
import {
  ArrowRight,
  BookmarkCheck,
  Calculator,
  Flame,
  Lock,
  Radar,
  ShieldCheck,
  TrendingUp,
} from 'lucide-react';
import type { ActiveSignal, ClvValidationResponse } from '../types';
import {
  formatCondensedPickHeadline,
  getEdgeUnit,
  getSignalAxisValues,
} from '../utils/signalSummary';
import { formatGameSchedule } from '../utils/timeFormat';
import { pickStorageId } from '../utils/trackedPicks';
import { BrandLockup } from './BrandMark';
import { LandingMosaic } from './LandingMosaic';
import { LineAxis } from './LineAxis';
import { MiniL10Bars } from './MiniL10Bars';
import { PillarDots } from './PillarDots';
import { TeamLogo } from './TeamLogo';
import { ThemeToggle } from './ThemeToggle';

interface LandingPageProps {
  signals: ActiveSignal[];
  clv: ClvValidationResponse | null;
  nowMs: number;
  onOpenSignUp: () => void;
  onOpenLogin: () => void;
  onExploreGuest: () => void;
}

const FOUR_PILLARS = [
  {
    id: 'encuentralo',
    tag: 'ENCUÉNTRALO',
    icon: Radar,
    items: [
      {
        title: 'Top 5 multi-mercado',
        desc: 'Moneyline, Spreads, Over/Under y 1H en NFL, NBA y NHL ordenados por cuántas señales coinciden.',
      },
      {
        title: 'Dinero profesional y movimiento de línea',
        desc: 'Detectamos cuándo los profesionales apuestan distinto al público, antes de que cierre la línea.',
      },
      {
        title: 'Pizarra Modelo vs Mercado',
        desc: 'Compara el número justo del modelo frente a cada momio con colores según la ventaja.',
      },
    ],
  },
  {
    id: 'validalo',
    tag: 'VALÍDALO',
    icon: ShieldCheck,
    items: [
      {
        title: 'Modelo estadístico propio',
        desc: 'Proyecciones que toman en cuenta lesiones confirmadas, descanso, portero titular y ritmo de juego.',
      },
      {
        title: 'Puente de Probabilidad',
        desc: 'Visualiza tu probabilidad real frente a lo que paga el momio, en segundos.',
      },
      {
        title: 'Auditoría pública al cierre',
        desc: 'Historial transparente de aciertos, rendimiento y cuántas veces le ganamos al cierre, sin maquillar.',
      },
    ],
  },
  {
    id: 'calculalo',
    tag: 'CALCÚLALO',
    icon: Calculator,
    items: [
      {
        title: 'Calc. MX para casas locales',
        desc: 'Ajusta línea y momio de Novibet, Playdoit o Draftea para ver hasta qué momio todavía conviene.',
      },
      {
        title: 'Monto sugerido automático',
        desc: 'Te dice cuánto apostar en MXN según tu banca, con límites para cuidar tu dinero.',
      },
      {
        title: 'Tabla de momios con valor',
        desc: 'Sabe exactamente hasta qué línea conviene entrar y cuándo pasar.',
      },
    ],
  },
  {
    id: 'rastreao',
    tag: 'RASTRÉALO',
    icon: Flame,
    items: [
      {
        title: 'Mis picks sincronizados en la nube',
        desc: 'Sigue picks en 1 clic; los resultados se califican solos y ves cómo crece tu banca.',
      },
      {
        title: 'Reto Escalera con Bóveda',
        desc: 'Motor de supervivencia por escalones que aparta ganancias y protege el objetivo final.',
      },
      {
        title: 'Quiniela NFL semanal',
        desc: 'Boleta completa con probabilidades reales de margen, totales y empates.',
      },
    ],
  },
] as const;

export function LandingPage({
  signals,
  clv,
  nowMs,
  onOpenSignUp,
  onOpenLogin,
  onExploreGuest,
}: LandingPageProps) {
  const [selectedDemoId, setSelectedDemoId] = useState<string | null>(null);

  const showcaseSignals = useMemo(() => {
    const positiveActionable = signals
      .filter((s) => !s.injury_shock && s.ev_pct > 0 && (s.verdict === 'PICK' || s.verdict === 'MAYBE'))
      .sort((a, b) => {
        if (a.verdict !== b.verdict) return a.verdict === 'PICK' ? -1 : 1;
        if (a.confluence_score !== b.confluence_score) return b.confluence_score - a.confluence_score;
        return b.ev_pct - a.ev_pct;
      });
    const positiveAny = signals
      .filter((s) => !s.injury_shock && s.ev_pct > 0)
      .sort((a, b) => b.ev_pct - a.ev_pct);

    const seen = new Set<string>();
    const combined: ActiveSignal[] = [];
    for (const s of [...positiveActionable, ...positiveAny, ...signals]) {
      const id = pickStorageId(s);
      if (seen.has(id)) continue;
      seen.add(id);
      combined.push(s);
      if (combined.length >= 5) break;
    }
    return combined;
  }, [signals]);

  const activeDemoSignal = useMemo(() => {
    if (showcaseSignals.length === 0) return null;
    if (selectedDemoId) {
      const found = showcaseSignals.find((s) => pickStorageId(s) === selectedDemoId);
      if (found) return found;
    }
    return showcaseSignals[0];
  }, [showcaseSignals, selectedDemoId]);

  return (
    <div className="relative min-h-dvh overflow-x-clip text-[#F8FAFC]">
      {/* Sticky Minimalist Landing Nav */}
      <header className="sticky top-0 z-40 border-b border-white/[0.08] bg-[#080C18]/92 pt-[env(safe-area-inset-top,0px)] backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-2 px-3 sm:gap-3 sm:px-8">
          <div className="shrink-0">
            <BrandLockup />
          </div>

          <div className="flex shrink-0 items-center gap-1.5 sm:gap-2.5">
            <ThemeToggle />
            <button
              type="button"
              onClick={onOpenLogin}
              className="inline-flex min-h-[44px] shrink-0 items-center justify-center rounded-xl border border-white/[0.16] bg-white/[0.04] px-2.5 text-small font-bold whitespace-nowrap text-[#F8FAFC] transition-colors hover:border-[#C8F135]/55 hover:text-[#C8F135] sm:px-4"
            >
              <span className="sm:hidden">Entrar</span>
              <span className="hidden sm:inline">Iniciar sesión</span>
            </button>
            <button
              type="button"
              onClick={onOpenSignUp}
              className="btn-overshoot cta-close-shadow inline-flex min-h-[44px] shrink-0 items-center justify-center rounded-xl bg-[#C8F135] px-2.5 text-small font-extrabold tracking-wide whitespace-nowrap text-[#080C18] uppercase transition-opacity hover:opacity-90 sm:px-4"
            >
              <span className="sm:hidden">Empezar</span>
              <span className="hidden sm:inline">Crear cuenta gratis</span>
            </button>
          </div>
        </div>
      </header>

      <main id="main-content" tabIndex={-1} className="mx-auto max-w-7xl px-4 pb-20 sm:px-8">
        {/* SECTION 1: PORTADA (marca a la izquierda, mosaico con datos reales a la derecha) */}
        <section
          aria-label="Presentación ODDSLOCK"
          className="landing-hero grid grid-cols-1 gap-10 pt-10 pb-12 lg:grid-cols-12 lg:gap-12 lg:pt-0 lg:pb-16"
        >
          <div className="flex flex-col justify-end gap-6 lg:col-span-5 lg:pt-16 xl:col-span-6">
            <div>
              <h1 className="font-display-condensed landing-hero-title leading-[0.95] font-extrabold text-[#F8FAFC]">
                ODDSLOCK <span lang="ja" className="block">利確</span>
              </h1>
              <p className="mt-5 text-title font-semibold text-[#F8FAFC]">
                Líneas con ventaja antes de que cierre el mercado.
              </p>
              <p className="mt-2 max-w-[54ch] text-body leading-relaxed text-[#8B9BB8]">
                Modelo estadístico propio, bajas confirmadas y dinero profesional de NFL, NBA y NHL en un solo
                tablero. Cada pick se audita contra el cierre real del mercado.
              </p>
            </div>

            <div>
              <div className="flex flex-wrap items-center gap-3">
                <button
                  type="button"
                  onClick={onOpenSignUp}
                  className="btn-overshoot cta-close-shadow inline-flex min-h-[48px] items-center justify-center gap-2 rounded-xl bg-[#C8F135] px-6 text-body font-extrabold tracking-wide text-[#080C18] uppercase transition-opacity hover:opacity-90"
                >
                  <span>Crear cuenta gratis</span>
                  <ArrowRight className="h-4 w-4" aria-hidden="true" />
                </button>
                <button
                  type="button"
                  onClick={onExploreGuest}
                  className="inline-flex min-h-[48px] items-center justify-center rounded-xl border border-white/[0.16] bg-white/[0.04] px-5 text-body font-bold text-[#F8FAFC] transition-colors hover:border-[#C8F135]/50 hover:text-[#C8F135]"
                >
                  Explorar sin cuenta
                </button>
              </div>
              <p className="mono-nums mt-3 text-caption text-[#8B9BB8]">Gratis · Sin tarjeta · Se guarda en la nube</p>
            </div>
          </div>

          <div className="lg:col-span-7 xl:col-span-6">
            <LandingMosaic signals={showcaseSignals} pool={signals} clv={clv} nowMs={nowMs} />
          </div>
        </section>

        {/* SECTION 2: INTERACTIVE LIVE TRYOUT ("PRUÉBALO EN LOS PARTIDOS ACTIVOS") */}
        {activeDemoSignal && (
          <section
            aria-label="Prueba interactiva con partidos reales"
            className="mt-4 space-y-5 border-t border-white/[0.08] pt-12 sm:mt-8 sm:pt-16"
          >
            <div className="max-w-2xl">
              <p className="mono-nums text-small font-bold tracking-[0.14em] text-[#C8F135] uppercase">
                Demo en vivo con datos reales
              </p>
              <h2 className="font-display-condensed mt-1.5 text-display font-extrabold text-[#F8FAFC]">
                PRUÉBALO EN LOS PARTIDOS ACTIVOS
              </h2>
              <p className="mt-2 text-body text-[#8B9BB8]">
                Toca cualquier jugada real de la lista para ver su eje de línea, tendencia L10 y cuántas señales
                coinciden, antes de crear tu cuenta.
              </p>
            </div>

            <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
              {/* Clickable Matchup Selector List */}
              <div className="elevated-card divide-y divide-white/[0.08] overflow-hidden rounded-2xl lg:col-span-5">
                {showcaseSignals.map((sig) => {
                  const id = pickStorageId(sig);
                  const isSelected = pickStorageId(activeDemoSignal) === id;
                  const sched = formatGameSchedule(sig.commence_time, nowMs);
                  return (
                    <button
                      key={id}
                      type="button"
                      onClick={() => setSelectedDemoId(id)}
                      aria-pressed={isSelected}
                      className={`flex w-full items-center justify-between gap-3 px-4 py-3.5 text-left transition-colors ${
                        isSelected
                          ? 'bg-[#C8F135]/[0.09] shadow-[inset_3px_0_0_0_#C8F135]'
                          : 'hover:bg-white/[0.04]'
                      }`}
                    >
                      <div className="min-w-0">
                        <p className="truncate text-body font-bold text-[#F8FAFC]">
                          {sig.away_team} @ {sig.home_team}
                        </p>
                        <p className="mono-nums mt-0.5 truncate text-small font-bold text-[#C8F135]">
                          {sig.recommended_side}
                        </p>
                        <p className="mono-nums mt-0.5 text-caption text-[#8B9BB8]">
                          {sig.sport} · {sched.fullLabel}
                        </p>
                      </div>
                      <div className="mono-nums shrink-0 text-right">
                        <span className="block text-body font-extrabold text-[#F8FAFC]">
                          {sig.cover_prob_pct.toFixed(1)}%
                        </span>
                        <span className="block text-caption text-teal-300">
                          Valor {sig.ev_pct >= 0 ? `+${sig.ev_pct.toFixed(1)}%` : `${sig.ev_pct.toFixed(1)}%`}
                        </span>
                      </div>
                    </button>
                  );
                })}
              </div>

              {/* Live Preview Card */}
              <div className="elevated-card flex flex-col justify-between gap-4 rounded-2xl p-5 ring-1 ring-[#C8F135]/25 lg:col-span-7 sm:p-6">
                {(() => {
                  const headline = formatCondensedPickHeadline(activeDemoSignal);
                  const axis = getSignalAxisValues(activeDemoSignal);
                  const unit = getEdgeUnit(activeDemoSignal);
                  const sched = formatGameSchedule(activeDemoSignal.commence_time, nowMs);
                  const isPick = activeDemoSignal.verdict === 'PICK';

                  return (
                    <>
                      <div>
                        <div className="flex flex-wrap items-start justify-between gap-3">
                          <div className="flex items-center gap-3">
                            <TeamLogo
                              sport={activeDemoSignal.sport}
                              team={activeDemoSignal.recommended_team}
                              size={42}
                            />
                            <div>
                              <p className="mono-nums text-small text-[#8B9BB8]">
                                {activeDemoSignal.away_team} @ {activeDemoSignal.home_team} ·{' '}
                                {sched.fullLabel}
                              </p>
                              <h3 className="font-display-condensed mt-0.5 text-display font-extrabold">
                                <span className={isPick ? 'text-[#C8F135]' : 'text-teal-300'}>
                                  {headline.accent}
                                </span>{' '}
                                <span className="text-[#F8FAFC]">{headline.suffix}</span>
                              </h3>
                            </div>
                          </div>

                          <PillarDots
                            pillars={activeDemoSignal.confluence_pillars}
                            score={activeDemoSignal.confluence_score}
                          />
                        </div>

                        <div className="navy-inset mt-4 space-y-3 rounded-2xl p-3.5 sm:p-4">
                          <LineAxis
                            compact
                            accentTone={isPick ? 'lime' : 'teal'}
                            openingLine={axis.openingVal}
                            currentLine={axis.currentVal}
                            modelLine={axis.modelVal}
                            edgePts={activeDemoSignal.stat_edge}
                            edgeUnit={unit}
                            currentIsNoVig={axis.currentIsNoVig}
                            bookmaker={activeDemoSignal.bookmaker}
                            market={activeDemoSignal.market}
                            sideLabel={activeDemoSignal.recommended_side}
                            handicapLine={
                              activeDemoSignal.sport === 'NHL' && activeDemoSignal.market === 'spreads'
                                ? activeDemoSignal.side_market_line
                                : null
                            }
                            openingOdds={activeDemoSignal.side_opening_odds ?? null}
                            currentOdds={activeDemoSignal.side_odds}
                          />
                          <div className="border-t border-white/[0.08] pt-3">
                            <MiniL10Bars signal={activeDemoSignal} />
                          </div>
                        </div>
                      </div>

                      {/* Member Unlock Teaser Box (Mikey Metrics pattern) */}
                      <div className="flex flex-col gap-3 rounded-2xl border border-dashed border-[#C8F135]/35 bg-[#C8F135]/[0.05] p-4 sm:flex-row sm:items-center sm:justify-between">
                        <div className="flex items-start gap-2.5 text-small leading-relaxed text-[#CBD5E1]">
                          <Lock className="mt-0.5 h-4 w-4 shrink-0 text-[#C8F135]" aria-hidden="true" />
                          <p>
                            <strong className="text-[#F8FAFC]">Con tu cuenta gratis desbloqueas:</strong>{' '}
                            seguimiento en 1 clic sincronizado entre dispositivos, Calc. MX para Novibet y
                            Playdoit, gráfica de tu banca y Reto Escalera.
                          </p>
                        </div>
                        <button
                          type="button"
                          onClick={onOpenSignUp}
                          className="btn-overshoot cta-close-shadow inline-flex min-h-[44px] shrink-0 items-center justify-center gap-1.5 rounded-xl bg-[#C8F135] px-4 text-small font-extrabold tracking-wide text-[#080C18] uppercase"
                        >
                          <span>Crear cuenta gratis</span>
                          <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                        </button>
                      </div>
                    </>
                  );
                })()}
              </div>
            </div>
          </section>
        )}

        {/* SECTION 3: 4 PILLARS ("ENCUÉNTRALO · VALÍDALO · CALCÚLALO · RASTRÉALO") */}
        <section
          aria-label="Flujo completo de ODDSLOCK"
          className="mt-14 space-y-6 border-t border-white/[0.08] pt-12 sm:mt-20 sm:pt-16"
        >
          <div className="max-w-2xl">
            <h2 className="font-display-condensed text-display font-extrabold text-[#F8FAFC]">
              ENCUÉNTRALO. VALÍDALO.{' '}
              <span className="text-[#C8F135]">CALCÚLALO. RASTRÉALO.</span>
            </h2>
            <p className="mt-2 text-body text-[#8B9BB8]">
              Todo lo que pasa entre «¿qué partidos hay hoy?» y «ese ticket se cobró», en un solo lugar.
            </p>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
            {FOUR_PILLARS.map((pillar) => {
              const Icon = pillar.icon;
              return (
                <article
                  key={pillar.id}
                  className="elevated-card elevated-card-lift relative flex flex-col rounded-2xl p-5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="font-display-condensed text-display font-extrabold text-[#C8F135]">
                      {pillar.tag}
                    </h3>
                    <span className="inline-flex h-9 w-9 items-center justify-center rounded-xl border border-[#C8F135]/30 bg-[#C8F135]/10 text-[#C8F135]">
                      <Icon className="h-4 w-4" aria-hidden="true" />
                    </span>
                  </div>

                  <ul className="mt-4 space-y-3.5">
                    {pillar.items.map((item) => (
                      <li key={item.title} className="space-y-0.5">
                        <p className="text-small font-bold text-[#F8FAFC]">{item.title}</p>
                        <p className="text-small leading-relaxed text-[#8B9BB8]">{item.desc}</p>
                      </li>
                    ))}
                  </ul>
                </article>
              );
            })}
          </div>
        </section>

        {/* SECTION 4: PEAK-END CONVERSION CTA */}
        <section
          aria-label="Comienza gratis"
          className="elevated-card relative mt-14 overflow-hidden rounded-3xl p-6 ring-1 ring-[#C8F135]/30 sm:mt-20 sm:p-10"
        >
          <div className="relative z-10 flex flex-col items-start justify-between gap-6 lg:flex-row lg:items-center">
            <div className="max-w-xl space-y-2">
              <div className="mono-nums inline-flex items-center gap-1.5 text-small font-bold text-teal-300">
                <TrendingUp className="h-4 w-4" aria-hidden="true" />
                <span>TU PROGRESO SIEMPRE CONTIGO</span>
              </div>
              <h2 className="font-display-condensed text-display font-extrabold text-[#F8FAFC]">
                GUARDA TU BANKROLL Y PICKS EN LA NUBE.{' '}
                <span className="text-[#C8F135]">100% GRATIS.</span>
              </h2>
              <p className="text-body text-[#CBD5E1]">
                Inicia sesión con Google o correo en 10 segundos. Si ya tenías picks guardados en este
                navegador, se migran automáticamente a tu cuenta sin perder un solo registro.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={onOpenSignUp}
                className="btn-overshoot cta-close-shadow inline-flex min-h-[48px] items-center justify-center gap-2 rounded-xl bg-[#C8F135] px-6 text-body font-extrabold tracking-wide text-[#080C18] uppercase"
              >
                <BookmarkCheck className="h-4 w-4" aria-hidden="true" />
                <span>Crear cuenta gratis</span>
              </button>
              <button
                type="button"
                onClick={onExploreGuest}
                className="inline-flex min-h-[48px] items-center justify-center rounded-xl border border-white/[0.16] bg-white/[0.04] px-5 text-body font-semibold text-[#CBD5E1] transition-colors hover:border-[#C8F135]/50 hover:text-[#C8F135]"
              >
                Explorar sin cuenta →
              </button>
            </div>
          </div>
        </section>
      </main>

      <footer className="border-t border-white/[0.08] py-6 text-center text-small text-[#8B9BB8]">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 sm:px-8">
          <p className="mono-nums">
            ODDSLOCK 利確 · Análisis NFL, NBA y NHL con auditoría pública
          </p>
          <p>Herramienta informativa y estadística · Juega con responsabilidad (+18).</p>
        </div>
      </footer>
    </div>
  );
}

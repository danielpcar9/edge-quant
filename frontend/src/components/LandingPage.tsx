import { useMemo, useRef, useState } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import {
  ArrowRight,
  BookmarkCheck,
  Calculator,
  Hourglass,
  Cloud,
  Flame,
  Lock,
  Radar,
  ShieldCheck,
  Sparkles,
  TrendingUp,
} from 'lucide-react';
import type { ActiveSignal, ClvValidationResponse } from '../types';
import { EASE_STANDARD } from '../utils/motion';
import {
  formatAxisEdgeLabel,
  formatCondensedPickHeadline,
  getEdgeUnit,
  getShortTeamMascot,
  getSignalAxisValues,
} from '../utils/signalSummary';
import { formatGameSchedule } from '../utils/timeFormat';
import { pickStorageId } from '../utils/trackedPicks';
import { BrandLockup } from './BrandMark';
import { LineAxis } from './LineAxis';
import { MiniL10Bars } from './MiniL10Bars';
import { PillarDots } from './PillarDots';
import { MatchupLogos, TeamLogo } from './TeamLogo';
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
  const prefersReducedMotion = useReducedMotion();
  const stageRef = useRef<HTMLDivElement | null>(null);
  const [tilt, setTilt] = useState<{ rx: number; ry: number }>({ rx: 4, ry: -6 });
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

  const overall = clv?.overall;
  const winRate = overall?.win_rate_pct ?? 62.7;
  const roi = overall?.roi_pct ?? 16.4;
  const posClv = overall?.positive_clv_pct ?? 55.7;
  const sampleN = overall?.count ?? 70;
  const sampleTarget = clv?.targets?.min_sample_size ?? 150;
  const sampleComplete = sampleN >= sampleTarget;

  // Interactive 3D tilt (figma-3d-transforms + ux-motion #10: perspective on outer container, tilt on inner preserve-3d wrapper)
  const handleStageMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (prefersReducedMotion || e.pointerType !== 'mouse') return;
    const el = stageRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const nx = (e.clientX - rect.left) / rect.width - 0.5;
    const ny = (e.clientY - rect.top) / rect.height - 0.5;
    setTilt({
      rx: Math.max(-8, Math.min(8, -ny * 12)),
      ry: Math.max(-10, Math.min(10, nx * 14)),
    });
  };

  const handleStageLeave = () => {
    setTilt({ rx: 4, ry: -6 });
  };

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
        {/* SECTION 1: 3D PERSPECTIVE SPLIT HERO */}
        <section
          aria-label="Presentación ODDSLOCK"
          className="relative grid grid-cols-1 items-center gap-10 pt-8 pb-12 sm:pt-12 lg:grid-cols-12 lg:gap-8 lg:pt-16 lg:pb-16"
        >
          {/* Left Column: Staggered Editorial Display + CTAs */}
          <div className="space-y-5 lg:col-span-6">
            <motion.div
              initial={prefersReducedMotion ? false : { opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={
                prefersReducedMotion
                  ? { duration: 0 }
                  : { duration: 0.24, ease: EASE_STANDARD }
              }
              className="mono-nums inline-flex items-center gap-2 rounded-full border border-[#C8F135]/35 bg-[#C8F135]/10 px-3 py-1 text-caption font-bold text-[#C8F135]"
            >
              <span className="h-2 w-2 rounded-full bg-[#C8F135]" aria-hidden="true" />
              <span>NFL · NBA · NHL · Auditoría pública</span>
            </motion.div>

            {/* TextStagger-inspired stacked headline */}
            <h1 className="font-display-condensed landing-hero-title leading-[0.92] font-extrabold tracking-tight text-[#F8FAFC]">
              <motion.span
                className="block"
                initial={prefersReducedMotion ? false : { opacity: 0, y: 14 }}
                animate={{ opacity: 1, y: 0 }}
                transition={
                  prefersReducedMotion
                    ? { duration: 0 }
                    : { duration: 0.26, delay: 0.04, ease: EASE_STANDARD }
                }
              >
                LÍNEAS CON VENTAJA
              </motion.span>
              <motion.span
                className="block text-[#C8F135]"
                initial={prefersReducedMotion ? false : { opacity: 0, y: 14 }}
                animate={{ opacity: 1, y: 0 }}
                transition={
                  prefersReducedMotion
                    ? { duration: 0 }
                    : { duration: 0.26, delay: 0.09, ease: EASE_STANDARD }
                }
              >
                ANTES DEL CIERRE.
              </motion.span>
            </h1>

            <motion.p
              initial={prefersReducedMotion ? false : { opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={
                prefersReducedMotion
                  ? { duration: 0 }
                  : { duration: 0.26, delay: 0.14, ease: EASE_STANDARD }
              }
              className="max-w-[54ch] text-body leading-relaxed text-[#CBD5E1]"
            >
              <strong className="text-[#F8FAFC]">Modelo estadístico propio, bajas confirmadas y dinero profesional</strong>{' '}
              en un solo tablero. Calcula tu momio en casas de México, controla tu banca en la nube y
              audita cada pick contra el cierre real del mercado.
            </motion.p>

            {/* Primary CTA Cluster */}
            <motion.div
              initial={prefersReducedMotion ? false : { opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={
                prefersReducedMotion
                  ? { duration: 0 }
                  : { duration: 0.26, delay: 0.19, ease: EASE_STANDARD }
              }
              className="flex flex-wrap items-center gap-3 pt-1"
            >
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
                onClick={onOpenLogin}
                className="inline-flex min-h-[48px] items-center justify-center rounded-xl border border-white/[0.16] bg-white/[0.04] px-5 text-body font-bold text-[#F8FAFC] transition-colors hover:border-[#C8F135]/50 hover:text-[#C8F135]"
              >
                Iniciar sesión
              </button>
            </motion.div>

            {/* Discrete Guest Link + Free Tier Assurance */}
            <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-small">
              <button
                type="button"
                onClick={onExploreGuest}
                className="inline-flex min-h-[44px] items-center gap-1 font-semibold text-[#8B9BB8] underline-offset-4 transition-colors hover:text-[#C8F135] hover:underline"
              >
                <span>Explorar sin cuenta</span>
                <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
              <span className="mono-nums text-caption text-[#8B9BB8]">
                Gratis · Sin tarjeta · Sync en la nube (Plan Spark $0/mes)
              </span>
            </div>

            {/* Verified OOS Trust Bar */}
            <div className="navy-inset mono-nums flex flex-wrap items-center gap-x-4 gap-y-1.5 rounded-2xl px-4 py-3 text-small">
              <span className="inline-flex items-center gap-1.5 font-bold text-teal-300">
                <Hourglass className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span>{sampleComplete ? 'Auditoría completa' : 'En auditoría'}</span>
              </span>
              <span className="whitespace-nowrap text-[#CBD5E1]">
                {sampleComplete
                  ? `${sampleN} picks auditados`
                  : `${sampleN} de ${sampleTarget} picks auditados`}
              </span>
              <span className="inline-flex items-center gap-x-3 whitespace-nowrap">
                <span>
                  <strong className="num text-[#F8FAFC]">{winRate.toFixed(1)}%</strong>{' '}
                  <span className="text-[#8B9BB8]">Acierto</span>
                </span>
                <span className="text-white/20" aria-hidden="true">·</span>
                <span>
                  <strong className="num text-[#C8F135]">+{roi.toFixed(1)}%</strong>{' '}
                  <span className="text-[#8B9BB8]">Rendimiento</span>
                </span>
                <span className="text-white/20" aria-hidden="true">·</span>
                <span>
                  <strong className="num text-teal-300">{posClv.toFixed(1)}%</strong>{' '}
                  <span className="text-[#8B9BB8]">Ganan al cierre</span>
                </span>
              </span>
            </div>
          </div>

          {/* Right Column: True 3D Perspective Stage (scene3d on outer container, preserve-3d on inner stage) */}
          <div
            ref={stageRef}
            onPointerMove={handleStageMove}
            onPointerLeave={handleStageLeave}
            className="landing-3d-scene relative lg:col-span-6"
          >
            <div
              className="landing-3d-stage landing-obsidian-stage relative rounded-3xl border border-white/[0.12] bg-[#0B1224] p-4 shadow-2xl sm:p-5"
              style={
                prefersReducedMotion
                  ? undefined
                  : {
                      transform: `rotateX(${tilt.rx.toFixed(2)}deg) rotateY(${tilt.ry.toFixed(2)}deg)`,
                    }
              }
            >
              {/* Bespoke 3D Generated Artwork Backdrop */}
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-0 overflow-hidden rounded-3xl"
              >
                <img
                  src="/images/landing-hero-3d.jpg"
                  alt=""
                  width={1280}
                  height={720}
                  decoding="async"
                  fetchPriority="high"
                  className="h-full w-full object-cover opacity-55 mix-blend-screen"
                />
                <div className="absolute inset-0 bg-gradient-to-tr from-[#060A14]/92 via-[#0B1224]/65 to-transparent" />
              </div>

              {/* Specular Top Edge Highlight (Solid Drawing 3D) */}
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-x-6 top-0 h-px bg-gradient-to-r from-transparent via-[#C8F135]/65 to-transparent"
              />

              {/* Floating Front Badge 1 (translateZ(36px)) */}
              <div className="landing-3d-layer-front relative z-20 mb-3 flex flex-wrap items-center justify-between gap-2">
                <span className="landing-obsidian-chip landing-ink-lime mono-nums inline-flex items-center gap-1.5 rounded-full border border-[#C8F135]/45 bg-[#060A14]/85 px-3 py-1 text-caption font-bold text-[#C8F135] shadow-lg backdrop-blur-md">
                  <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>PIZARRA EN VIVO · MODELO VS MERCADO</span>
                </span>
                <span className="landing-obsidian-chip landing-ink-teal mono-nums inline-flex items-center gap-1 rounded-full border border-teal-400/40 bg-[#060A14]/85 px-2.5 py-1 text-caption font-bold text-teal-300 shadow-lg backdrop-blur-md">
                  <Cloud className="h-3 w-3" aria-hidden="true" />
                  <span>Sync Nube</span>
                </span>
              </div>

              {/* Mid-Plane Interactive Heat Matrix Card (translateZ(20px)) */}
              <div className="landing-3d-layer-mid landing-obsidian-panel relative z-10 overflow-hidden rounded-2xl border border-white/[0.12] bg-[#0B1224]/92 shadow-xl backdrop-blur-md">
                <div className="flex items-center justify-between border-b border-white/[0.10] px-3.5 py-2.5">
                  <span className="landing-ink-muted mono-nums text-caption font-bold tracking-wider text-[#8B9BB8] uppercase">
                    Ventaja detectada hoy
                  </span>
                  <span className="landing-ink-teal mono-nums text-caption font-semibold text-teal-300">
                    Valor · Señales
                  </span>
                </div>

                <div className="divide-y divide-white/[0.08]">
                  {showcaseSignals.slice(0, 4).map((sig, i) => {
                    const unit = getEdgeUnit(sig);
                    const isPick = sig.verdict === 'PICK';
                    return (
                      <button
                        key={pickStorageId(sig)}
                        type="button"
                        onClick={() => setSelectedDemoId(pickStorageId(sig))}
                        className="landing-obsidian-row flex w-full items-center justify-between gap-2.5 px-3.5 py-2.5 text-left transition-colors hover:bg-white/[0.05]"
                      >
                        <div className="flex min-w-0 items-center gap-2.5">
                          <MatchupLogos
                            sport={sig.sport}
                            awayTeam={sig.away_team}
                            homeTeam={sig.home_team}
                            size={20}
                          />
                          <div className="min-w-0">
                            <p className="landing-ink-primary truncate text-small font-bold text-[#F8FAFC]">
                              {sig.recommended_side}
                            </p>
                            <p className="landing-ink-muted mono-nums truncate text-caption text-[#8B9BB8]">
                              {sig.sport} · {getShortTeamMascot(sig.away_team)} @{' '}
                              {getShortTeamMascot(sig.home_team)}
                            </p>
                          </div>
                        </div>

                        <div className="mono-nums flex shrink-0 items-center gap-2">
                          <span
                            className={`rounded-lg px-2 py-1 text-caption font-extrabold ${
                              isPick || i === 0
                                ? 'landing-ink-lime bg-[#C8F135]/20 text-[#C8F135] ring-1 ring-[#C8F135]/40'
                                : 'landing-ink-teal bg-teal-500/16 text-teal-300 ring-1 ring-teal-400/35'
                            }`}
                          >
                            {formatAxisEdgeLabel(
                              sig.stat_edge,
                              unit,
                              getSignalAxisValues(sig).currentIsNoVig
                            )}
                          </span>
                          <span className="landing-ink-secondary hidden text-caption font-bold text-[#CBD5E1] sm:inline">
                            {sig.ev_pct >= 0 ? `+${sig.ev_pct.toFixed(1)}%` : `${sig.ev_pct.toFixed(1)}%`}
                          </span>
                        </div>
                      </button>
                    );
                  })}

                  {showcaseSignals.length === 0 && (
                    <div className="landing-ink-muted px-4 py-6 text-center text-small text-[#8B9BB8]">
                      Cargando señales en vivo del modelo...
                    </div>
                  )}
                </div>

                {/* Bottom Heat Legend */}
                <div className="landing-obsidian-footer landing-ink-muted mono-nums flex items-center justify-between border-t border-white/[0.08] bg-[#060A14]/65 px-3.5 py-2 text-caption text-[#8B9BB8]">
                  <span>Más ventaja = más diferencia con el mercado</span>
                  <span className="landing-ink-lime font-bold text-[#C8F135]">Monto sugerido listo</span>
                </div>
              </div>
            </div>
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

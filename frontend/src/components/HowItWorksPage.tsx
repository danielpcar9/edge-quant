import { ArrowRight, BarChart3, ShieldAlert } from 'lucide-react';
import type { ClvValidationResponse } from '../types';
import { ProbabilityBridge } from './ProbabilityBridge';

interface HowItWorksPageProps {
  clv: ClvValidationResponse | null;
  onOpenAudit: () => void;
  onOpenSignals: () => void;
}

const STEPS = [
  {
    num: '01',
    title: 'Línea justa',
    body: 'Calculamos el spread, el total y la probabilidad justa de cada partido con qué tan bien juega cada equipo (según la calidad de sus rivales), su ritmo, el descanso y los partidos en días seguidos, las lesiones, los porteros en NHL y el clima en NFL.',
  },
  {
    num: '02',
    title: 'Mezcla con el mercado y probabilidad real',
    body: 'Mezclamos nuestra proyección con la línea del mercado (65% mercado y 35% modelo en NFL y NBA; 60% / 40% en NHL), porque el mercado también sabe mucho. Con eso calculamos la probabilidad real de que tu apuesta gane.',
  },
  {
    num: '03',
    title: 'Ventaja contra el momio y 3 señales',
    body: 'Comparamos la probabilidad del modelo contra la que necesitas para no perder dinero con ese momio. Luego revisamos si el dinero profesional y el movimiento de la línea están de acuerdo, y clasificamos en PICK, SOLO MODELO o SKIP.',
  },
  {
    num: '04',
    title: 'Monto sugerido con límite de riesgo',
    body: 'Cada apuesta sugerida usa solo una parte pequeña de tu banca: como máximo 2.5% en PICK y 1.0% en SOLO MODELO. Así aguantas las rachas malas normales sin poner en riesgo tu dinero.',
  },
];

/**
 * Dedicated "¿Cómo funciona?" methodology page with step-by-step explanation,
 * verified worked numerical example, live audit snapshot, and explicit non-guarantee disclaimer.
 */
export function HowItWorksPage({
  clv,
  onOpenAudit,
  onOpenSignals,
}: HowItWorksPageProps) {
  const overall = clv?.overall;

  return (
    <section
      aria-labelledby="how-it-works-heading"
      className="mt-4 space-y-5 sm:mt-6 sm:space-y-6"
    >
      {/* Hero intro */}
      <header className="elevated-card rounded-2xl p-4 sm:rounded-3xl sm:p-6">
        <p className="mono-nums text-caption font-semibold tracking-[0.14em] text-[#C8F135] uppercase">
          Metodología ODDSLOCK 利確
        </p>
        <h2
          id="how-it-works-heading"
          className="font-display-condensed mt-1 text-display font-extrabold text-[#F8FAFC]"
        >
          CÓMO FUNCIONA EL MODELO
        </h2>
        <p className="mt-2 max-w-3xl text-body leading-relaxed text-[#CBD5E1]">
          Primero calculamos el número justo del partido; después medimos cuánto paga el mercado por ese mismo
          resultado. Solo apostamos cuando la diferencia de probabilidad supera el costo real del momio.
        </p>
        <div className="mt-4 flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={onOpenSignals}
            className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full bg-[#C8F135] px-4 py-2 text-small font-bold text-[#080C18] transition-opacity hover:opacity-90"
          >
            <span>Ver tablero de hoy</span>
            <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={onOpenAudit}
            className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-white/[0.16] bg-white/[0.04] px-4 py-2 text-small font-semibold text-[#F8FAFC] transition-colors hover:border-[#C8F135]/50 hover:text-[#C8F135]"
          >
            <BarChart3 className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Ir a la auditoría</span>
          </button>
        </div>
      </header>

      {/* 4 Numbered Process Steps */}
      <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2">
        {STEPS.map((step) => (
          <article key={step.num} className="elevated-card rounded-2xl p-4 sm:p-5">
            <div className="flex items-baseline gap-2.5">
              <span className="font-display-condensed text-display font-extrabold text-[#C8F135]">
                {step.num}
              </span>
              <h3 className="text-body font-bold text-[#F8FAFC]">{step.title}</h3>
            </div>
            <p className="mt-2 text-small leading-relaxed text-[#CBD5E1]">
              {step.body}
            </p>
          </article>
        ))}
      </div>

      {/* Concrete Worked Numerical Example */}
      <section
        aria-labelledby="worked-example-heading"
        className="elevated-card rounded-2xl p-4 sm:rounded-3xl sm:p-6"
      >
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.08] pb-3.5">
          <div>
            <p className="mono-nums text-caption font-semibold tracking-[0.12em] text-[#8B9BB8] uppercase">
              Ejemplo numérico real (NBA Spread)
            </p>
            <h3
              id="worked-example-heading"
              className="font-display-condensed mt-0.5 text-display font-extrabold text-[#F8FAFC]"
            >
              MISMO PARTIDO, DISTINTO PRECIO: POR QUÉ IMPORTA EL MOMIO
            </h3>
          </div>
          <span className="mono-nums rounded-full border border-[#C8F135]/45 bg-[#C8F135]/14 px-2.5 py-1 text-caption font-bold text-[#C8F135]">
            Banca ejemplo: $1,000 MXN
          </span>
        </div>

        {/* Step-by-step numbers verified against engine/probability.py */}
        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-3">
          <div className="navy-inset rounded-xl p-3">
            <p className="mono-nums text-caption font-semibold text-[#8B9BB8] uppercase">
              1 · Línea justa vs mercado
            </p>
            <p className="mono-nums mt-1 text-body font-bold text-[#F8FAFC]">
              Modelo −9.5 vs −4.5
            </p>
            <p className="mt-1 text-small leading-snug text-[#CBD5E1]">
              El modelo ve <strong>+5.0 puntos</strong> de diferencia contra el hándicap actual.
            </p>
          </div>

          <div className="navy-inset rounded-xl p-3">
            <p className="mono-nums text-caption font-semibold text-[#8B9BB8] uppercase">
              2 · Mezcla con el mercado (65%)
            </p>
            <p className="mono-nums mt-1 text-body font-bold text-[#F8FAFC]">
              Línea mezclada −6.25
            </p>
            <p className="mt-1 text-small leading-snug text-[#CBD5E1]">
              <code className="mono-nums">0.65×(−4.5) + 0.35×(−9.5)</code> = <strong>+1.75 pts</strong> reales sobre −4.5, para no confiarnos de más.
            </p>
          </div>

          <div className="navy-inset rounded-xl p-3">
            <p className="mono-nums text-caption font-semibold text-[#8B9BB8] uppercase">
              3 · Probabilidad de cubrir
            </p>
            <p className="mono-nums mt-1 text-body font-bold text-[#C8F135]">
              55.4% prob. real
            </p>
            <p className="mt-1 text-small leading-snug text-[#CBD5E1]">
              Simulando el partido muchas veces, el equipo cubre −4.5 en <strong>55.4%</strong> de los casos.
            </p>
          </div>
        </div>

        {/* Case A vs Case B comparison */}
        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2">
          <div className="rounded-2xl border border-[#C8F135]/40 bg-[#C8F135]/[0.07] p-4">
            <div className="flex items-center justify-between gap-2">
              <span className="mono-nums text-small font-bold text-[#F8FAFC]">
                Caso A · Momio −110 (1.91)
              </span>
              <span className="shrink-0 whitespace-nowrap rounded-full bg-[#C8F135] px-2 py-0.5 text-caption font-bold text-[#080C18]">
                PICK · Apostar
              </span>
            </div>
            <dl className="mono-nums mt-3 grid grid-cols-2 gap-2 text-small">
              <div>
                <dt className="text-[#8B9BB8]">Lo que pide el momio</dt>
                <dd className="font-bold text-[#F8FAFC]">52.4%</dd>
              </div>
              <div>
                <dt className="text-[#8B9BB8]">Ventaja (55.4 − 52.4)</dt>
                <dd className="font-bold text-[#C8F135]">+3.0%</dd>
              </div>
              <div>
                <dt className="text-[#8B9BB8]">Valor esperado</dt>
                <dd className="font-bold text-[#C8F135]">+5.8%</dd>
              </div>
              <div>
                <dt className="text-[#8B9BB8]">Monto sugerido (máx. 2.5%)</dt>
                <dd className="font-bold text-[#C8F135]">1.58% ($16 MXN)</dd>
              </div>
            </dl>
          </div>

          <div className="rounded-2xl border border-rose-400/35 bg-rose-500/[0.07] p-4">
            <div className="flex items-center justify-between gap-2">
              <span className="mono-nums text-small font-bold text-[#F8FAFC]">
                Caso B · Momio −125 (1.80)
              </span>
              <span className="shrink-0 whitespace-nowrap rounded-full border border-rose-400/45 bg-rose-500/15 px-2 py-0.5 text-caption font-bold text-rose-200">
                SKIP · Pasar
              </span>
            </div>
            <dl className="mono-nums mt-3 grid grid-cols-2 gap-2 text-small">
              <div>
                <dt className="text-[#8B9BB8]">Lo que pide el momio</dt>
                <dd className="font-bold text-[#F8FAFC]">55.6%</dd>
              </div>
              <div>
                <dt className="text-[#8B9BB8]">Ventaja (55.4 − 55.6)</dt>
                <dd className="font-bold text-rose-300">−0.2%</dd>
              </div>
              <div>
                <dt className="text-[#8B9BB8]">Valor esperado</dt>
                <dd className="font-bold text-rose-300">−0.3%</dd>
              </div>
              <div>
                <dt className="text-[#8B9BB8]">Monto sugerido</dt>
                <dd className="font-bold text-rose-300">0.00% ($0 MXN)</dd>
              </div>
            </dl>
          </div>
        </div>

        {/* Embedded ProbabilityBridge teaching visualization */}
        <div className="navy-inset mt-4 rounded-2xl p-3.5 sm:p-4">
          <ProbabilityBridge
            modelProbPct={55.4}
            impliedProbPct={52.4}
            pushProbPct={0}
            sideOdds={-110}
            sideLabel="Ejemplo NBA −4.5"
            bookLabel="Momio −110"
            title="Así se lee el Puente de Probabilidad (Caso A)"
          />
        </div>
      </section>

      {/* Live Audit Summary */}
      <div className="elevated-card flex flex-wrap items-center justify-between gap-4 rounded-2xl p-4 sm:p-5">
        <div className="space-y-1">
          <h3 className="text-body font-bold text-[#F8FAFC]">
            Auditoría pública al cierre
          </h3>
          <p className="text-small leading-relaxed text-[#CBD5E1]">
            {overall && overall.count > 0 ? (
              <>
                Registro actual de señales cerradas:{' '}
                <strong className="mono-nums text-teal-300">
                  {overall.positive_clv_pct.toFixed(1)}% le ganó al cierre
                </strong>{' '}
                · Acierto{' '}
                <strong className="num text-[#F8FAFC]">
                  {overall.win_rate_pct.toFixed(1)}%
                </strong>{' '}
                · <strong className="mono-nums text-[#F8FAFC]">{overall.count}</strong> picks.
                Ganar al cierre de manera constante es la mejor señal de ventaja real, incluso antes de que
                los resultados se emparejen.
              </>
            ) : (
              'La primera señal de cada partido se registra antes del inicio y se compara contra el precio de cierre del mercado.'
            )}
          </p>
        </div>

        <button
          type="button"
          onClick={onOpenAudit}
          className="inline-flex min-h-[44px] shrink-0 items-center gap-1.5 rounded-full border border-white/[0.16] bg-white/[0.04] px-4 py-2 text-small font-semibold text-[#C8F135] transition-colors hover:border-[#C8F135]/50"
        >
          <span>Explorar auditoría completa</span>
          <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
        </button>
      </div>

      {/* Explicit Non-Guarantee & Responsible Play Disclaimer */}
      <aside
        role="note"
        aria-label="Aviso importante y descargo de no garantía"
        className="rounded-2xl border border-amber-300/40 bg-amber-400/12 p-4 sm:p-5"
      >
        <div className="flex items-start gap-3">
          <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-amber-200" aria-hidden="true" />
          <div className="space-y-1.5 text-small leading-relaxed text-[#CBD5E1]">
            <h3 className="text-body font-bold text-[#F8FAFC]">
              Descargo de no garantía y juego responsable (+18)
            </h3>
            <p>
              <strong>ODDSLOCK 利確 no garantiza ganancias ni resultados positivos.</strong> Todas las
              proyecciones, probabilidades y montos sugeridos son herramientas de carácter
              estrictamente informativo y educativo.
            </p>
            <p>
              Las apuestas deportivas conllevan riesgo financiero y rachas de mala suerte inevitables: incluso una ventaja real
              del 55% atraviesa rachas negativas de semanas. Ganarle al cierre o el rendimiento pasado no
              aseguran resultados futuros. Nunca apuestes dinero necesario para gastos esenciales y respeta
              siempre los límites de tu banca.
            </p>
          </div>
        </div>
      </aside>
    </section>
  );
}

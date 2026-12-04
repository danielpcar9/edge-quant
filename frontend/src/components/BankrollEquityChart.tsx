import { useSvgPxScale } from '../hooks/useSvgPxScale';
import { useMemo, useState } from 'react';
import { TrendingDown, TrendingUp } from 'lucide-react';
import {
  calculatePickMxn,
  formatMxn,
  formatSignedMxn,
  roundMoney,
  type BankrollConfig,
  type BankrollSummary,
  type TrackedPick,
} from '../utils/trackedPicks';

interface BankrollEquityChartProps {
  picks: TrackedPick[];
  bankroll: BankrollConfig;
  summary: BankrollSummary;
}

interface EquityPoint {
  idx: number;
  label: string;
  subLabel: string;
  equityMxn: number;
  deltaMxn: number;
  result: 'start' | 'win' | 'loss' | 'push';
}

export function BankrollEquityChart({
  picks,
  bankroll,
  summary,
}: BankrollEquityChartProps) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  const { points, peakMxn, maxDrawdownPct } = useMemo(() => {
    const startBank = Math.max(0, summary.initialBankrollMxn);
    const settled = picks
      .filter((p) => (p.result ?? 'pending') !== 'pending')
      .slice()
      .sort((a, b) => {
        const ta = new Date(a.commence_time || a.added_at).getTime();
        const tb = new Date(b.commence_time || b.added_at).getTime();
        return (Number.isFinite(ta) ? ta : 0) - (Number.isFinite(tb) ? tb : 0);
      });

    const pts: EquityPoint[] = [
      {
        idx: 0,
        label: 'Inicio',
        subLabel: 'Dinero inicial',
        equityMxn: roundMoney(startBank),
        deltaMxn: 0,
        result: 'start',
      },
    ];

    let running = startBank;
    let peak = startBank;
    let maxDd = 0;

    for (let i = 0; i < settled.length; i += 1) {
      const p = settled[i];
      const calc = calculatePickMxn(p, bankroll, startBank);
      running = Math.max(0, roundMoney(running + calc.settledProfitMxn));
      if (running > peak) peak = running;
      if (peak > 0) {
        const dd = ((peak - running) / peak) * 100;
        if (dd > maxDd) maxDd = dd;
      }
      pts.push({
        idx: i + 1,
        label: p.recommended_side,
        subLabel: `${p.sport} · Pick #${i + 1}`,
        equityMxn: running,
        deltaMxn: calc.settledProfitMxn,
        result: (p.result ?? 'push') as 'win' | 'loss' | 'push',
      });
    }

    return {
      points: pts,
      peakMxn: roundMoney(peak),
      maxDrawdownPct: Math.round(maxDd * 10) / 10,
    };
  }, [picks, bankroll, summary.initialBankrollMxn]);

  const hasSettled = points.length > 1;
  const netDeltaMxn = roundMoney(summary.currentBankrollMxn - summary.initialBankrollMxn);
  const netDeltaPct =
    summary.initialBankrollMxn > 0
      ? Math.round((netDeltaMxn / summary.initialBankrollMxn) * 1000) / 10
      : 0;

  // SVG layout coordinates (wide proportional viewBox for crisp desktop typography)
  const W = 780;
  const H = 175;
  const [pxScale, measureSvg] = useSvgPxScale(W);
  const padL = 74;
  const padR = 20;
  const padT = 18;
  const padB = 28;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const chartData = useMemo(() => {
    const vals = points.map((pt) => pt.equityMxn);
    if (!hasSettled && summary.pendingPotentialProfitMxn > 0) {
      vals.push(roundMoney(summary.currentBankrollMxn + summary.pendingPotentialProfitMxn));
    }
    const rawMin = Math.min(...vals, summary.initialBankrollMxn);
    const rawMax = Math.max(...vals, summary.initialBankrollMxn);
    const span = Math.max(summary.initialBankrollMxn * 0.12 || 100, rawMax - rawMin);
    const minVal = Math.max(0, rawMin - span * 0.18);
    const maxVal = rawMax + span * 0.18;
    const totalRange = Math.max(1, maxVal - minVal);

    const toX = (i: number, count: number) =>
      count <= 1 ? padL : padL + (i / (count - 1)) * plotW;
    const toY = (v: number) => padT + plotH - ((v - minVal) / totalRange) * plotH;

    const coords = points.map((pt, i) => ({
      ...pt,
      x: toX(i, points.length),
      y: toY(pt.equityMxn),
    }));

    const linePath = coords
      .map((c, i) => `${i === 0 ? 'M' : 'L'} ${c.x.toFixed(1)} ${c.y.toFixed(1)}`)
      .join(' ');
    const last = coords[coords.length - 1];
    const first = coords[0];
    const areaPath =
      coords.length > 1
        ? `${linePath} L ${last.x.toFixed(1)} ${(padT + plotH).toFixed(1)} L ${first.x.toFixed(1)} ${(padT + plotH).toFixed(1)} Z`
        : '';

    const baseLineY = toY(summary.initialBankrollMxn);
    const yTicks = [maxVal, (maxVal + minVal) / 2, minVal].map((v) => ({
      val: roundMoney(v),
      y: toY(v),
    }));

    return { coords, linePath, areaPath, baseLineY, yTicks };
  }, [
    points,
    hasSettled,
    summary.initialBankrollMxn,
    summary.currentBankrollMxn,
    summary.pendingPotentialProfitMxn,
    plotW,
    plotH,
  ]);

  const activePoint =
    hoveredIdx !== null && chartData.coords[hoveredIdx]
      ? chartData.coords[hoveredIdx]
      : chartData.coords[chartData.coords.length - 1];

  const isPositiveCurve = netDeltaMxn >= 0;
  const strokeVar = isPositiveCurve ? 'var(--accent-ink)' : 'var(--chart-neg)';

  return (
    <div className="navy-inset mt-4 rounded-2xl p-3.5 sm:p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <p className="mono-nums text-caption font-semibold tracking-[0.14em] text-[#8B9BB8] uppercase">
            Cómo crece tu dinero
          </p>
          <div className="mt-0.5 flex flex-wrap items-center gap-2">
            <span className="mono-nums text-body font-bold text-[#F8FAFC]">
              {formatMxn(summary.currentBankrollMxn)}
            </span>
            {hasSettled ? (
              <span
                className={`mono-nums inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-caption font-bold ${
                  netDeltaMxn > 0
                    ? 'border-teal-400/45 bg-teal-500/14 text-teal-300'
                    : netDeltaMxn < 0
                      ? 'border-rose-400/45 bg-rose-500/14 text-rose-300'
                      : 'border-white/[0.14] bg-white/[0.04] text-[#CBD5E1]'
                }`}
              >
                {netDeltaMxn >= 0 ? (
                  <TrendingUp className="h-3 w-3" aria-hidden="true" />
                ) : (
                  <TrendingDown className="h-3 w-3" aria-hidden="true" />
                )}
                <span>
                  {formatSignedMxn(netDeltaMxn)} ({netDeltaPct >= 0 ? '+' : ''}
                  {netDeltaPct.toFixed(1)}%)
                </span>
              </span>
            ) : (
              <span className="mono-nums rounded-full border border-white/[0.12] bg-white/[0.04] px-2 py-0.5 text-caption font-medium text-[#8B9BB8]">
                Base inicial
              </span>
            )}
          </div>
        </div>

        <div className="mono-nums flex flex-wrap items-center gap-2 text-caption text-[#8B9BB8]">
          {hasSettled ? (
            <>
              <span>
                Pico <strong className="text-[#F8FAFC]">{formatMxn(peakMxn)}</strong>
              </span>
              <span className="text-white/20" aria-hidden="true">
                ·
              </span>
              <span>
                Mayor baja{' '}
                <strong className={maxDrawdownPct > 15 ? 'text-rose-300' : 'text-[#CBD5E1]'}>
                  −{maxDrawdownPct.toFixed(1)}%
                </strong>
              </span>
            </>
          ) : summary.pendingPotentialProfitMxn > 0 ? (
            <span>
              En juego: potencial{' '}
              <strong className="text-teal-300">
                +{formatMxn(summary.pendingPotentialProfitMxn)}
              </strong>
            </span>
          ) : (
            <span>Se actualiza al cerrar cada pick</span>
          )}
        </div>
      </div>

      {hasSettled ? (
        <div className="mt-3">
          <div className="relative">
            <svg
              ref={measureSvg}
              viewBox={`0 0 ${W} ${H}`}
              role="img"
              aria-label={`Evolución del bankroll desde ${formatMxn(summary.initialBankrollMxn)} hasta ${formatMxn(summary.currentBankrollMxn)} en ${points.length - 1} picks cerrados`}
              className="h-auto w-full overflow-visible"
            >
              <defs>
                <linearGradient id="bankrollEqFill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor={strokeVar} stopOpacity="0.26" />
                  <stop offset="100%" stopColor={strokeVar} stopOpacity="0.0" />
                </linearGradient>
              </defs>

              {/* Horizontal gridlines + Y labels */}
              {chartData.yTicks.map((t, i) => (
                <g key={i}>
                  <line
                    x1={padL}
                    x2={W - padR}
                    y1={t.y}
                    y2={t.y}
                    stroke="var(--surface-border)"
                    strokeWidth="1"
                  />
                  <text
                    x={padL - 8}
                    y={t.y + 3.5}
                    textAnchor="end"
                    fill="var(--chart-label)"
                    fontSize={11 * pxScale}
                    className="mono-nums"
                  >
                    {formatMxn(t.val)}
                  </text>
                </g>
              ))}

              {/* Initial bankroll dashed baseline */}
              <line
                x1={padL}
                x2={W - padR}
                y1={chartData.baseLineY}
                y2={chartData.baseLineY}
                stroke="var(--chart-label)"
                strokeOpacity="0.45"
                strokeDasharray="4 4"
                strokeWidth="1"
              />

              {/* Area & Curve */}
              {chartData.areaPath && (
                <path d={chartData.areaPath} fill="url(#bankrollEqFill)" />
              )}
              <path
                d={chartData.linePath}
                fill="none"
                stroke={strokeVar}
                strokeWidth="2.5"
                strokeLinecap="round"
                strokeLinejoin="round"
              />

              {/* Interactive points */}
              {chartData.coords.map((pt, i) => {
                const isLast = i === chartData.coords.length - 1;
                const isActive = activePoint?.idx === pt.idx;
                const dotFill =
                  pt.result === 'win'
                    ? 'var(--chart-pos)'
                    : pt.result === 'loss'
                      ? 'var(--chart-neg)'
                      : 'var(--accent-ink)';
                return (
                  <g key={pt.idx}>
                    <circle
                      cx={pt.x}
                      cy={pt.y}
                      r={isActive || isLast ? 5 : 3.5}
                      fill={dotFill}
                      stroke="var(--chart-dot-stroke)"
                      strokeWidth="2"
                      className="cursor-pointer transition-all"
                      onMouseEnter={() => setHoveredIdx(i)}
                      onMouseLeave={() => setHoveredIdx(null)}
                    />
                    <circle
                      cx={pt.x}
                      cy={pt.y}
                      r={12}
                      fill="transparent"
                      className="cursor-pointer"
                      onMouseEnter={() => setHoveredIdx(i)}
                      onMouseLeave={() => setHoveredIdx(null)}
                    />
                  </g>
                );
              })}

              {/* X-axis milestone labels */}
              <text
                x={padL}
                y={H - 6}
                textAnchor="start"
                fill="var(--chart-label)"
                fontSize={11 * pxScale}
                className="mono-nums"
              >
                Inicio
              </text>
              {points.length > 3 && (
                <text
                  x={padL + plotW / 2}
                  y={H - 6}
                  textAnchor="middle"
                  fill="var(--chart-label)"
                  fontSize={11 * pxScale}
                  className="mono-nums"
                >
                  Pick #{Math.ceil((points.length - 1) / 2)}
                </text>
              )}
              <text
                x={W - padR}
                y={H - 6}
                textAnchor="end"
                fill="var(--chart-label)"
                fontSize={11 * pxScale}
                className="mono-nums"
              >
                Pick #{points.length - 1} (Hoy)
              </text>
            </svg>
          </div>

          {/* Active point detail caption */}
          {activePoint && (
            <div className="mono-nums mt-1.5 flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.08] pt-2 text-caption text-[#8B9BB8]">
              <span className="truncate">
                <strong className="text-[#F8FAFC]">{activePoint.label}</strong>{' '}
                <span>· {activePoint.subLabel}</span>
              </span>
              <span>
                Saldo <strong className="text-[#F8FAFC]">{formatMxn(activePoint.equityMxn)}</strong>
                {activePoint.result !== 'start' && (
                  <strong
                    className={`ml-1.5 ${
                      activePoint.deltaMxn > 0
                        ? 'text-teal-300'
                        : activePoint.deltaMxn < 0
                          ? 'text-rose-300'
                          : 'text-[#CBD5E1]'
                    }`}
                  >
                    ({formatSignedMxn(activePoint.deltaMxn)})
                  </strong>
                )}
              </span>
            </div>
          )}
        </div>
      ) : (
        <div className="mt-3 flex flex-col gap-2 rounded-xl border border-dashed border-white/[0.12] px-3.5 py-3 text-small sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-center gap-2.5">
            <span
              aria-hidden="true"
              className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-[#C8F135]/35 bg-[#C8F135]/10 text-[#C8F135]"
            >
              <TrendingUp className="h-4 w-4" />
            </span>
            <p className="text-[#CBD5E1]">
              Tu curva de crecimiento se dibujará automáticamente en cuanto cierre tu primer pick{' '}
              <span className="text-[#8B9BB8]">(se marca solo o puedes editarlo).</span>
            </p>
          </div>
          {summary.pendingCount > 0 && (
            <span className="mono-nums shrink-0 rounded-full border border-amber-300/40 bg-amber-400/12 px-2.5 py-1 text-caption font-semibold text-amber-200">
              {summary.pendingCount} pendiente{summary.pendingCount === 1 ? '' : 's'}
            </span>
          )}
        </div>
      )}
    </div>
  );
}

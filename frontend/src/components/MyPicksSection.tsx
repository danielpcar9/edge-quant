import { useId } from 'react';
import { ArrowRight, Bookmark, Trash2 } from 'lucide-react';
import {
  calculatePickMxn,
  formatMxn,
  type BankrollConfig,
  type TrackedPick,
} from '../utils/trackedPicks';
import { formatGameSchedule } from '../utils/timeFormat';
import { MatchupLogos, TeamLogo } from './TeamLogo';

interface MyPicksSectionProps {
  picks: TrackedPick[];
  bankroll: BankrollConfig;
  nowMs: number;
  onChangeBankroll: (next: BankrollConfig) => void;
  onRemovePick: (id: string) => void;
  onClearAll: () => void;
  onGoToSignals?: () => void;
}

export function MyPicksSection({
  picks,
  bankroll,
  nowMs,
  onChangeBankroll,
  onRemovePick,
  onClearAll,
  onGoToSignals,
}: MyPicksSectionProps) {
  const bankrollId = useId();
  const unitPctId = useId();

  const oneUnitMxn = bankroll.bankrollMxn * (bankroll.unitPct / 100);
  const totals = picks.reduce(
    (acc, pick) => {
      const { riskMxn, profitMxn } = calculatePickMxn(pick, bankroll);
      acc.units += pick.stake_units;
      acc.risk += riskMxn;
      acc.profit += profitMxn;
      return acc;
    },
    { units: 0, risk: 0, profit: 0 }
  );

  return (
    <section
      id="mis-picks-section"
      aria-labelledby="my-picks-heading"
      className="mt-4 sm:mt-6"
    >
      <div className="elevated-card rounded-2xl p-4 sm:rounded-3xl sm:p-6">
        <div className="flex flex-wrap items-end justify-between gap-3 border-b border-white/[0.08] pb-4">
          <div>
            <p className="mono-nums text-xs font-semibold tracking-[0.14em] text-[#9CA3AF] uppercase">
              Mis picks
            </p>
            <h2
              id="my-picks-heading"
              className="mt-1 flex items-center gap-2 text-xl font-bold tracking-tight text-[#F3F4F6] sm:text-2xl"
            >
              <Bookmark className="h-5 w-5 text-[#C8F135]" aria-hidden="true" />
              <span>Seguimiento y gestión de bankroll</span>
            </h2>
          </div>

          {picks.length > 0 && (
            <button
              type="button"
              onClick={onClearAll}
              className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-white/[0.14] bg-white/[0.04] px-3.5 py-2 text-xs font-medium text-[#D1D5DB] transition-colors hover:border-rose-400/45 hover:text-rose-300"
            >
              <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Limpiar lista</span>
            </button>
          )}
        </div>

        {/* Editable Bankroll & 1u % controls */}
        <div className="mt-4 grid grid-cols-1 gap-3 border-b border-white/[0.08] pb-4 sm:grid-cols-3">
          <div>
            <label htmlFor={bankrollId} className="block text-xs font-medium text-[#D1D5DB]">
              Bankroll total (MXN)
            </label>
            <input
              id={bankrollId}
              name="bankroll_mxn"
              type="number"
              min="0"
              step="500"
              inputMode="numeric"
              value={bankroll.bankrollMxn === 0 ? '' : bankroll.bankrollMxn}
              onChange={(e) => {
                const parsed = Number(e.target.value);
                onChangeBankroll({
                  ...bankroll,
                  bankrollMxn: Number.isFinite(parsed) && parsed >= 0 ? parsed : 0,
                });
              }}
              className="mono-nums mt-1.5 w-full rounded-xl border border-white/[0.14] bg-[#090A0D]/75 px-3 py-2 text-base text-[#F3F4F6] sm:text-sm"
            />
          </div>

          <div>
            <label htmlFor={unitPctId} className="block text-xs font-medium text-[#D1D5DB]">
              Valor de 1u (% del bankroll)
            </label>
            <input
              id={unitPctId}
              name="unit_pct"
              type="number"
              min="0.1"
              max="25"
              step="0.25"
              inputMode="decimal"
              value={bankroll.unitPct}
              onChange={(e) => {
                const parsed = Number(e.target.value);
                if (Number.isFinite(parsed) && parsed > 0 && parsed <= 100) {
                  onChangeBankroll({ ...bankroll, unitPct: parsed });
                }
              }}
              className="mono-nums mt-1.5 w-full rounded-xl border border-white/[0.14] bg-[#090A0D]/75 px-3 py-2 text-base text-[#F3F4F6] sm:text-sm"
            />
          </div>

          <div className="flex flex-col justify-end">
            <p className="text-xs text-[#9CA3AF]">Equivalencia actual</p>
            <p className="mono-nums mt-1 text-base font-bold text-[#F3F4F6]">
              1u = {formatMxn(oneUnitMxn)}
            </p>
            {picks.length > 0 && (
              <p className="mono-nums text-xs text-[#9CA3AF]">
                En riesgo: <strong className="text-[#F3F4F6]">{formatMxn(totals.risk)}</strong> · Ganancia est.:{' '}
                <strong className="text-teal-300">+{formatMxn(totals.profit)}</strong>
              </p>
            )}
          </div>
        </div>

        {/* Followed picks list */}
        {picks.length > 0 ? (
          <ul className="mt-2 divide-y divide-white/[0.08]">
            {picks.map((pick) => {
              const { riskMxn, profitMxn } = calculatePickMxn(pick, bankroll);
              const sched = formatGameSchedule(pick.commence_time, nowMs);
              const stakeStr =
                pick.stake_units % 1 === 0 ? `${pick.stake_units.toFixed(1)}u` : `${pick.stake_units}u`;
              const oddsStr =
                pick.side_odds > 0 ? `+${Math.round(pick.side_odds)}` : `${Math.round(pick.side_odds)}`;

              const isSpread = pick.market === 'spreads' || pick.market === 'spreads_1h' || pick.market === 'moneyline';
              const isFirstHalf = pick.market === 'spreads_1h' || pick.market === 'totals_1h';

              return (
                <li
                  key={pick.id}
                  className="flex flex-wrap items-center justify-between gap-3 py-3"
                >
                  <div className="flex min-w-0 items-center gap-3">
                    {isSpread ? (
                      <TeamLogo sport={pick.sport} team={pick.recommended_team} size={34} />
                    ) : (() => {
                      const [awayTeam, homeTeam] = pick.matchup.split(' @ ');
                      return awayTeam && homeTeam ? (
                        <MatchupLogos sport={pick.sport} awayTeam={awayTeam} homeTeam={homeTeam} size={28} />
                      ) : null;
                    })()}
                    <div className="min-w-0">
                      <p className="flex flex-wrap items-center gap-1.5 text-sm font-bold text-[#F3F4F6]">
                        <span>{pick.recommended_side}</span>
                        {isFirstHalf && (
                          <span className="mono-nums rounded-full border border-sky-400/45 bg-sky-500/14 px-2 py-0.5 text-[11px] font-bold text-sky-300">
                            1H
                          </span>
                        )}
                        <span className="mono-nums font-normal text-xs text-[#9CA3AF]">
                          ({pick.sport} · {oddsStr})
                        </span>
                      </p>
                      <p className="mono-nums text-xs text-[#9CA3AF]">
                        {pick.matchup} · {sched.fullLabel}
                      </p>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-3">
                    <div className="mono-nums text-right">
                      <p className="text-sm font-bold text-[#F3F4F6]">
                        Arriesgar {formatMxn(riskMxn)}{' '}
                        <span className="text-xs font-medium text-[#9CA3AF]">({stakeStr})</span>
                      </p>
                      <p className="text-xs font-semibold text-teal-300">
                        Ganancia potencial +{formatMxn(profitMxn)}
                      </p>
                    </div>

                    <button
                      type="button"
                      onClick={() => onRemovePick(pick.id)}
                      aria-label={`Quitar ${pick.recommended_side} de Mis picks`}
                      className="inline-flex min-h-[44px] items-center gap-1 rounded-full border border-white/[0.14] bg-white/[0.04] px-3.5 py-2 text-xs font-medium text-[#D1D5DB] transition-colors hover:border-rose-400/45 hover:text-rose-300"
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Quitar</span>
                    </button>
                  </div>
                </li>
              );
            })}
          </ul>
        ) : (
          <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
            <p className="text-sm text-[#9CA3AF]">
              Aún no sigues ningún pick. Toca <strong className="text-[#F3F4F6]">Seguir</strong> en cualquier señal para calcular cuánto arriesgar en MXN y guardar tu lista.
            </p>
            {onGoToSignals && (
              <button
                type="button"
                onClick={onGoToSignals}
                className="inline-flex min-h-[44px] shrink-0 items-center gap-1.5 rounded-full bg-[#C8F135] px-4 py-2 text-xs font-bold text-[#090A0D] transition-opacity hover:opacity-90"
              >
                <span>Ver partidos</span>
                <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            )}
          </div>
        )}
      </div>
    </section>
  );
}

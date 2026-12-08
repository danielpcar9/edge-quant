import type { ActiveSignal } from '../../types';
import { formatGameSchedule } from '../../utils/timeFormat';
import { TeamLogo } from '../TeamLogo';

interface DetailHeaderProps {
  signal: ActiveSignal;
  nowMs: number;
  awayAbbr: string;
  homeAbbr: string;
  /** e.g. "ATL +5.5" from the spreads signal; hidden when that market has no signal. */
  lineChip?: string | null;
  /** Market total of the same game; hidden when unknown. */
  totalChip?: number | null;
}

function TeamBlock({
  signal,
  team,
  abbr,
  role,
  align,
}: {
  signal: ActiveSignal;
  team: string;
  abbr: string;
  role: string;
  align: 'start' | 'end';
}) {
  return (
    <div className={`flex min-w-0 flex-1 flex-col gap-1 ${align === 'end' ? 'items-end text-right' : 'items-start'}`}>
      <span className="read-logo grid h-11 w-11 place-items-center rounded-full">
        <TeamLogo sport={signal.sport} team={team} size={30} />
      </span>
      <span className="font-display-condensed text-title font-extrabold leading-none read-tp">{abbr}</span>
      <span className="max-w-full truncate text-caption read-tm">{team}</span>
      <span className="read-eyebrow">{role}</span>
    </div>
  );
}

export function DetailHeader({ signal, nowMs, awayAbbr, homeAbbr, lineChip, totalChip }: DetailHeaderProps) {
  const sched = formatGameSchedule(signal.commence_time, nowMs);
  const half = signal.market === 'spreads_1h' || signal.market === 'totals_1h';
  return (
    <header className="read-card space-y-3.5" aria-label={`${signal.away_team} en ${signal.home_team}`}>
      <div className="flex items-start justify-between gap-2">
        <TeamBlock signal={signal} team={signal.away_team} abbr={awayAbbr} role="Visita" align="start" />
        <div className="flex shrink-0 flex-col items-center gap-0.5 pt-2 text-center">
          <span className="text-small read-tm" aria-hidden="true">@</span>
          <span className="num text-body font-bold read-tp">{sched.timeLabel || '—'}</span>
          <span className="text-caption read-tm">
            {sched.dayTag} · {signal.sport}
            {half ? ' · 1H' : ''}
          </span>
          {sched.countdownLabel && (
            <span className={`text-caption ${sched.isLive ? 'read-lime font-semibold' : 'read-tm'}`}>
              {sched.countdownLabel}
            </span>
          )}
        </div>
        <TeamBlock signal={signal} team={signal.home_team} abbr={homeAbbr} role="Local" align="end" />
      </div>
      {(lineChip || totalChip != null) && (
        <div className="flex flex-wrap gap-2">
          {lineChip && (
            <span className="read-chip">
              <span className="text-caption read-tm">Línea</span>
              <span className="num text-small font-bold read-tp">{lineChip}</span>
            </span>
          )}
          {totalChip != null && (
            <span className="read-chip">
              <span className="text-caption read-tm">Total</span>
              <span className="num text-small font-bold read-tp">{totalChip.toFixed(1)}</span>
            </span>
          )}
        </div>
      )}
    </header>
  );
}

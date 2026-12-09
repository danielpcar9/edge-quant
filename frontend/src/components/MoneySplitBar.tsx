import { motion, useReducedMotion } from 'framer-motion';
import { AlertTriangle, Banknote, TrendingDown, Users } from 'lucide-react';
import type { Sport } from '../types';
import { EASE_STANDARD } from '../utils/motion';
import { TeamLogo } from './TeamLogo';

interface MoneySplitBarProps {
  sport: Sport;
  isTotals?: boolean;
  sideTeam: string;
  opponentTeam: string;
  betsPct: number | null;
  moneyPct: number | null;
  sharpOnThisSide: boolean;
  sharpOnOpponent: boolean;
  rlmOnOpponent?: boolean;
  opponentBetsPct: number | null;
  opponentMoneyPct: number | null;
}

const BAR_TRANSITION = { duration: 0.24, ease: EASE_STANDARD };

function shortTeamLabel(name: string, isTotals: boolean): string {
  if (isTotals) return name;
  return name.split(' ').slice(-1)[0] || name;
}

function formatDiff(val: number): string {
  if (val > 0) return `+${val}%`;
  if (val < 0) return `−${Math.abs(val)}%`;
  return '0%';
}

export function MoneySplitBar({
  sport,
  isTotals = false,
  sideTeam,
  opponentTeam,
  betsPct,
  moneyPct,
  sharpOnThisSide,
  sharpOnOpponent,
  rlmOnOpponent = false,
  opponentBetsPct,
  opponentMoneyPct,
}: MoneySplitBarProps) {
  const prefersReducedMotion = useReducedMotion();

  if (betsPct === null && moneyPct === null) {
    return (
      <p className="text-small text-[#9CA3AF]">
        Splits públicos aún no disponibles para este partido.
      </p>
    );
  }

  const safeSideBets = Math.min(100, Math.max(0, betsPct ?? 50));
  const safeOppBets = Math.min(100, Math.max(0, opponentBetsPct ?? 100 - safeSideBets));
  const safeSideMoney = Math.min(100, Math.max(0, moneyPct ?? safeSideBets));
  const safeOppMoney = Math.min(100, Math.max(0, opponentMoneyPct ?? 100 - safeSideMoney));

  const sideDiff = Math.round(safeSideMoney - safeSideBets);
  const oppDiff = Math.round(safeOppMoney - safeOppBets);
  const sideShort = shortTeamLabel(sideTeam, isTotals);
  const oppShort = shortTeamLabel(opponentTeam, isTotals);

  const betsTotal = safeSideBets + safeOppBets;
  const sideBetsW = betsTotal > 0 ? (safeSideBets / betsTotal) * 100 : 50;
  const oppBetsW = 100 - sideBetsW;

  const moneyTotal = safeSideMoney + safeOppMoney;
  const sideMoneyW = moneyTotal > 0 ? (safeSideMoney / moneyTotal) * 100 : 50;
  const oppMoneyW = 100 - sideMoneyW;

  return (
    <div className="space-y-2.5">
      {/* Header + Sharp/RLM indicator */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-small">
        <span className="font-semibold text-[#D1D5DB]">Consenso público vs dinero</span>
        {sharpOnThisSide ? (
          <span className="mono-nums inline-flex items-center gap-1 rounded-md bg-[#8B5CF6]/20 px-2 py-0.5 text-small font-semibold text-[#C4B5FD] ring-1 ring-[#8B5CF6]/50">
            <Banknote className="h-3.5 w-3.5 text-[#A78BFA]" aria-hidden="true" />
            <span>
              Dinero pro en {sideShort} ({formatDiff(sideDiff)})
            </span>
          </span>
        ) : sharpOnOpponent ? (
          <span className="mono-nums inline-flex items-center gap-1 rounded-md border border-rose-400/35 bg-rose-500/12 px-2 py-0.5 text-small font-semibold text-rose-200">
            <AlertTriangle className="h-3.5 w-3.5 text-rose-300" aria-hidden="true" />
            <span>
              Dinero pro en {oppShort} ({formatDiff(oppDiff)})
            </span>
          </span>
        ) : rlmOnOpponent ? (
          <span className="mono-nums inline-flex items-center gap-1 rounded-md border border-rose-400/35 bg-rose-500/12 px-2 py-0.5 text-small font-semibold text-rose-200">
            <TrendingDown className="h-3.5 w-3.5 text-rose-300" aria-hidden="true" />
            <span>Línea a favor de {oppShort}</span>
          </span>
        ) : (
          <span className="mono-nums text-small text-[#9CA3AF]">
            {sideShort} {formatDiff(sideDiff)} · {oppShort} {formatDiff(oppDiff)}
          </span>
        )}
      </div>

      {/* Head-to-head team/side legend (left = recommended side, right = opponent) */}
      <div className="grid grid-cols-2 items-center gap-2 text-small">
        <div className="flex min-w-0 items-center gap-1.5">
          {!isTotals && <TeamLogo sport={sport} team={sideTeam} size={18} priority="low" />}
          <span
            className={`h-2 w-2 shrink-0 rounded-full ${
              sharpOnThisSide ? 'bg-[#8B5CF6]' : 'bg-[#38BDF8]'
            }`}
            aria-hidden="true"
          />
          <span className="truncate font-semibold text-[#F3F4F6]">{sideShort}</span>
        </div>
        <div className="flex min-w-0 items-center justify-end gap-1.5 text-right">
          <span className="truncate font-semibold text-[#D1D5DB]">{oppShort}</span>
          <span
            className={`h-2 w-2 shrink-0 rounded-full ${
              sharpOnOpponent ? 'bg-rose-400' : 'bg-[#FB923C]'
            }`}
            aria-hidden="true"
          />
          {!isTotals && <TeamLogo sport={sport} team={opponentTeam} size={18} priority="low" />}
        </div>
      </div>

      {/* Bar 1: % Tickets (head-to-head 100%) */}
      <div className="space-y-1">
        <div className="grid grid-cols-[auto_1fr_auto] items-center gap-2 text-small">
          <span className="num font-bold text-[#38BDF8]">{safeSideBets.toFixed(0)}%</span>
          <span className="inline-flex items-center justify-center gap-1 text-[#9CA3AF]">
            <Users className="h-3.5 w-3.5 shrink-0 text-[#9CA3AF]" aria-hidden="true" />
            <span>Apuestas (público)</span>
          </span>
          <span className="num font-bold text-[#FB923C]">{safeOppBets.toFixed(0)}%</span>
        </div>
        <div
          role="img"
          aria-label={`Apuestas: ${sideTeam} ${safeSideBets.toFixed(0)}%, ${opponentTeam} ${safeOppBets.toFixed(0)}%`}
          className="flex h-2 w-full gap-[2px] overflow-hidden rounded-full bg-[#090A0D]"
        >
          <motion.div
            className={`h-full rounded-l-full ${
              safeSideBets >= safeOppBets ? 'bg-[#38BDF8]' : 'bg-[#38BDF8]/75'
            }`}
            initial={{ width: prefersReducedMotion ? `${sideBetsW}%` : '50%' }}
            animate={{ width: `${sideBetsW}%` }}
            transition={prefersReducedMotion ? { duration: 0 } : BAR_TRANSITION}
          />
          <motion.div
            className={`h-full rounded-r-full ${
              safeOppBets > safeSideBets ? 'bg-[#FB923C]' : 'bg-[#FB923C]/75'
            }`}
            initial={{ width: prefersReducedMotion ? `${oppBetsW}%` : '50%' }}
            animate={{ width: `${oppBetsW}%` }}
            transition={prefersReducedMotion ? { duration: 0 } : BAR_TRANSITION}
          />
        </div>
      </div>

      {/* Bar 2: % Dinero / Handle (head-to-head 100%) */}
      <div className="space-y-1">
        <div className="grid grid-cols-[auto_1fr_auto] items-center gap-2 text-small">
          <span
            className={`num font-bold ${
              sharpOnThisSide ? 'text-[#C4B5FD]' : 'text-[#38BDF8]'
            }`}
          >
            {safeSideMoney.toFixed(0)}%
          </span>
          <span className="inline-flex items-center justify-center gap-1 text-[#F3F4F6]">
            <Banknote
              className={`h-3.5 w-3.5 shrink-0 ${
                sharpOnThisSide
                  ? 'text-[#A78BFA]'
                  : sharpOnOpponent
                    ? 'text-rose-300'
                    : 'text-[#9CA3AF]'
              }`}
              aria-hidden="true"
            />
            <span>Dinero apostado</span>
          </span>
          <span
            className={`num font-bold ${
              sharpOnOpponent ? 'text-rose-300' : 'text-[#FB923C]'
            }`}
          >
            {safeOppMoney.toFixed(0)}%
          </span>
        </div>
        <div
          role="img"
          aria-label={`Dinero apostado: ${sideTeam} ${safeSideMoney.toFixed(0)}%, ${opponentTeam} ${safeOppMoney.toFixed(0)}%`}
          className="flex h-2 w-full gap-[2px] overflow-hidden rounded-full bg-[#090A0D]"
        >
          <motion.div
            className={`h-full rounded-l-full ${
              sharpOnThisSide
                ? 'bg-gradient-to-r from-[#8B5CF6] to-[#A78BFA]'
                : safeSideMoney >= safeOppMoney
                  ? 'bg-[#38BDF8]'
                  : 'bg-[#38BDF8]/75'
            }`}
            initial={{ width: prefersReducedMotion ? `${sideMoneyW}%` : '50%' }}
            animate={{ width: `${sideMoneyW}%` }}
            transition={prefersReducedMotion ? { duration: 0 } : { ...BAR_TRANSITION, delay: 0.05 }}
          />
          <motion.div
            className={`h-full rounded-r-full ${
              sharpOnOpponent
                ? 'bg-rose-400'
                : safeOppMoney > safeSideMoney
                  ? 'bg-[#FB923C]'
                  : 'bg-[#FB923C]/75'
            }`}
            initial={{ width: prefersReducedMotion ? `${oppMoneyW}%` : '50%' }}
            animate={{ width: `${oppMoneyW}%` }}
            transition={prefersReducedMotion ? { duration: 0 } : { ...BAR_TRANSITION, delay: 0.05 }}
          />
        </div>
      </div>

      {/* Brecha dinero vs tickets para ambos equipos */}
      <p className="mono-nums flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.08] pt-2 text-caption text-[#9CA3AF]">
        <span>
          {sideShort}:{' '}
          <strong className={sharpOnThisSide ? 'text-[#C4B5FD]' : 'text-[#D1D5DB]'}>
            {formatDiff(sideDiff)}
          </strong>{' '}
          dinero vs apuestas
        </span>
        <span>
          {oppShort}:{' '}
          <strong className={sharpOnOpponent ? 'text-rose-300' : 'text-[#D1D5DB]'}>
            {formatDiff(oppDiff)}
          </strong>{' '}
          dinero vs apuestas
        </span>
      </p>
    </div>
  );
}

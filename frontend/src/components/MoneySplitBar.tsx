import { motion, useReducedMotion } from 'framer-motion';
import { AlertTriangle, Banknote, Users } from 'lucide-react';

interface MoneySplitBarProps {
  sideTeam: string;
  opponentTeam: string;
  betsPct: number | null;
  moneyPct: number | null;
  sharpOnThisSide: boolean;
  sharpOnOpponent: boolean;
  opponentBetsPct: number | null;
  opponentMoneyPct: number | null;
}

const SPRING = { type: 'spring' as const, stiffness: 280, damping: 28 };

export function MoneySplitBar({
  sideTeam,
  opponentTeam,
  betsPct,
  moneyPct,
  sharpOnThisSide,
  sharpOnOpponent,
  opponentBetsPct,
  opponentMoneyPct,
}: MoneySplitBarProps) {
  const prefersReducedMotion = useReducedMotion();

  if (betsPct === null && moneyPct === null) {
    return (
      <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] px-3.5 py-2.5 text-xs text-[#6B7280]">
        Splits públicos aún no disponibles
      </div>
    );
  }

  const safeBets = betsPct ?? 50;
  const safeMoney = moneyPct ?? safeBets;
  const diff = Number((safeMoney - safeBets).toFixed(1));
  const hasMoneyLead = diff > 0;
  const oppShort = opponentTeam.split(' ').slice(-1)[0];
  const oppDiff =
    opponentMoneyPct !== null && opponentBetsPct !== null
      ? Number((opponentMoneyPct - opponentBetsPct).toFixed(0))
      : null;

  return (
    <div className="space-y-2.5 rounded-2xl border border-white/[0.06] bg-[#090A0D]/55 p-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <span className="font-medium tracking-wider text-[#9CA3AF] uppercase">
          Consenso en {sideTeam.split(' ').slice(-1)[0]}
        </span>
        {sharpOnThisSide ? (
          <span className="mono-nums inline-flex items-center gap-1 rounded-md bg-[#8B5CF6]/20 px-2 py-0.5 text-[11px] font-semibold text-[#C4B5FD] ring-1 ring-[#8B5CF6]/50">
            <Banknote className="h-3 w-3 text-[#8B5CF6]" aria-hidden="true" />
            <span>+{diff.toFixed(0)}% Sharp a favor</span>
          </span>
        ) : sharpOnOpponent ? (
          <span className="mono-nums inline-flex items-center gap-1 rounded-md border border-amber-400/35 bg-amber-400/12 px-2 py-0.5 text-[11px] font-semibold text-amber-200">
            <AlertTriangle className="h-3 w-3 text-amber-300" aria-hidden="true" />
            <span>
              Sharp en {oppShort} ({oppDiff !== null ? `+${oppDiff}%` : 'en contra'})
            </span>
          </span>
        ) : hasMoneyLead ? (
          <span className="mono-nums rounded-md bg-white/[0.05] px-2 py-0.5 text-[11px] text-[#9CA3AF]">
            +{diff.toFixed(0)}% Dinero vs Tickets
          </span>
        ) : (
          <span className="mono-nums text-[11px] text-[#6B7280]">
            {diff.toFixed(0)}% Dinero vs Tickets
          </span>
        )}
      </div>

      {/* % Tickets */}
      <div className="space-y-1">
        <div className="flex items-center justify-between text-xs">
          <span className="inline-flex items-center gap-1.5 text-[#9CA3AF]">
            <Users className="h-3.5 w-3.5 text-[#6B7280]" aria-hidden="true" />
            % Tickets (Público)
          </span>
          <span className="mono-nums font-medium text-[#F3F4F6]">{safeBets.toFixed(0)}%</span>
        </div>
        <div className="h-2 w-full overflow-hidden rounded-full bg-white/[0.07]">
          <motion.div
            className="h-full rounded-full bg-[#6B7280]"
            initial={{ width: prefersReducedMotion ? `${safeBets}%` : '0%' }}
            animate={{ width: `${Math.min(100, Math.max(0, safeBets))}%` }}
            transition={prefersReducedMotion ? { duration: 0 } : SPRING}
          />
        </div>
      </div>

      {/* % Dinero (Handle) */}
      <div className="space-y-1">
        <div className="flex items-center justify-between text-xs">
          <span className="inline-flex items-center gap-1.5 text-[#F3F4F6]">
            <Banknote
              className={`h-3.5 w-3.5 ${sharpOnThisSide ? 'text-[#8B5CF6]' : 'text-[#9CA3AF]'}`}
              aria-hidden="true"
            />
            % Dinero (Handle)
          </span>
          <span
            className={`mono-nums font-semibold ${
              sharpOnThisSide ? 'text-[#C4B5FD]' : 'text-[#F3F4F6]'
            }`}
          >
            {safeMoney.toFixed(0)}%
          </span>
        </div>
        <div className="h-2 w-full overflow-hidden rounded-full bg-white/[0.07]">
          <motion.div
            className={`h-full rounded-full ${
              sharpOnThisSide
                ? 'bg-gradient-to-r from-[#8B5CF6] to-[#A78BFA]'
                : 'bg-[#F3F4F6]/65'
            }`}
            initial={{ width: prefersReducedMotion ? `${safeMoney}%` : '0%' }}
            animate={{ width: `${Math.min(100, Math.max(0, safeMoney))}%` }}
            transition={prefersReducedMotion ? { duration: 0 } : { ...SPRING, delay: 0.06 }}
          />
        </div>
      </div>

      {sharpOnOpponent && opponentBetsPct !== null && opponentMoneyPct !== null && (
        <p className="mono-nums border-t border-white/[0.06] pt-2 text-[11px] text-amber-200/90">
          Dinero profesional en {opponentTeam}: {opponentBetsPct.toFixed(0)}% Tickets ·{' '}
          {opponentMoneyPct.toFixed(0)}% Dinero
        </p>
      )}
    </div>
  );
}

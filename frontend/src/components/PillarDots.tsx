interface PillarDotsProps {
  pillars: {
    fair_line: boolean;
    sharp_money: boolean;
    rlm: boolean;
  };
  score: number;
  compact?: boolean;
  /** Tighter spacing below `sm` so the pill fits narrow 3-column cells (Top 5 at 360px). */
  dense?: boolean;
}

/**
 * Accessible 3-dot pillar indicator (Edge en pts, Sharp, RLM) with descriptive tooltip
 * replacing raw confidence percentage badges.
 */
export function PillarDots({ pillars, score, compact = false, dense = false }: PillarDotsProps) {
  const items = [
    {
      key: 'fair_line',
      label: 'Ventaja',
      active: pillars.fair_line,
      activeClass: 'bg-teal-400 ring-1 ring-teal-300/60',
    },
    {
      key: 'sharp_money',
      label: 'Dinero pro',
      active: pillars.sharp_money,
      activeClass: 'bg-[#A78BFA] ring-1 ring-[#C4B5FD]/60',
    },
    {
      key: 'rlm',
      label: 'Línea a favor',
      active: pillars.rlm,
      activeClass: 'bg-teal-400 ring-1 ring-teal-300/60',
    },
  ] as const;

  const tooltip = items
    .map((item) => `${item.active ? '✓' : '○'} ${item.label}`)
    .join(' · ');

  return (
    <span
      title={`Señales (${score}/3): ${tooltip}`}
      aria-label={`${score} de 3 señales activas: ${tooltip}`}
      className={`mono-nums inline-flex max-w-full items-center rounded-full border border-white/[0.12] bg-white/[0.04] font-semibold whitespace-nowrap text-[#E5E7EB] ${
        dense ? 'gap-1 text-caption sm:gap-1.5' : 'gap-1.5 text-small'
      } ${
        compact ? (dense ? 'px-1.5 py-0.5 sm:px-2' : 'px-2 py-0.5') : 'px-2.5 py-1'
      }`}
    >
      <span
        className={`inline-flex items-center ${dense ? 'gap-0.5 sm:gap-1' : 'gap-1'}`}
        aria-hidden="true"
      >
        {items.map((item) => (
          <span
            key={item.key}
            className={`h-2 w-2 rounded-full ${
              item.active ? item.activeClass : 'bg-white/20'
            }`}
          />
        ))}
      </span>
      <span>{score}/3</span>
    </span>
  );
}

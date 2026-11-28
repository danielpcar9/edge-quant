interface PillarDotsProps {
  pillars: {
    fair_line: boolean;
    sharp_money: boolean;
    rlm: boolean;
  };
  score: number;
  compact?: boolean;
}

/**
 * Accessible 3-dot pillar indicator (Edge en pts, Sharp, RLM) with descriptive tooltip
 * replacing raw confidence percentage badges.
 */
export function PillarDots({ pillars, score, compact = false }: PillarDotsProps) {
  const items = [
    {
      key: 'fair_line',
      label: 'Edge (pts)',
      active: pillars.fair_line,
      activeClass: 'bg-teal-400 ring-1 ring-teal-300/60',
    },
    {
      key: 'sharp_money',
      label: 'Sharp',
      active: pillars.sharp_money,
      activeClass: 'bg-[#A78BFA] ring-1 ring-[#C4B5FD]/60',
    },
    {
      key: 'rlm',
      label: 'RLM',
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
      className={`mono-nums inline-flex items-center gap-1.5 rounded-full border border-white/[0.12] bg-white/[0.04] text-xs font-semibold text-[#E5E7EB] ${
        compact ? 'px-2 py-0.5' : 'px-2.5 py-1'
      }`}
    >
      <span className="inline-flex items-center gap-1" aria-hidden="true">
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

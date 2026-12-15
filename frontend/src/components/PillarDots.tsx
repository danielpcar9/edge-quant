import { CleanTooltip } from './CleanTooltip';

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
  /** Static non-interactive pill used in offscreen PNG share captures. */
  staticRender?: boolean;
}

/**
 * Accessible 3-dot pillar indicator (Edge en pts, Sharp, RLM) with CleanTooltip
 * replacing native title attributes so mobile touch & keyboard users can inspect it.
 */
export function PillarDots({
  pillars,
  score,
  compact = false,
  dense = false,
  staticRender = false,
}: PillarDotsProps) {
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

  const pillClasses = `mono-nums inline-flex max-w-full items-center rounded-full border border-white/[0.12] bg-white/[0.04] font-semibold whitespace-nowrap text-[#E5E7EB] ${
    dense ? 'gap-1 text-caption sm:gap-1.5' : 'gap-1.5 text-small'
  } ${compact ? (dense ? 'px-1.5 py-0.5 sm:px-2' : 'px-2 py-0.5') : 'px-2.5 py-1'}`;

  const pillBody = (
    <>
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
    </>
  );

  if (staticRender) {
    return (
      <span aria-label={`Señales: ${score} de 3 activas`} className={pillClasses}>
        {pillBody}
      </span>
    );
  }

  const tooltipContent = (
    <div className="space-y-1">
      <div className="flex items-center justify-between gap-3 text-caption">
        <span className="od-tooltip-title">Señales activas</span>
        <span className="od-tooltip-meta mono-nums font-bold">{score}/3</span>
      </div>
      <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-caption">
        {items.map((item) => (
          <span
            key={item.key}
            className={item.active ? 'od-tooltip-pos' : 'od-tooltip-meta'}
          >
            {item.active ? '✓' : '○'} {item.label}
          </span>
        ))}
      </div>
    </div>
  );

  return (
    <CleanTooltip
      content={tooltipContent}
      ariaLabel={`Señales: ${score} de 3 activas`}
      triggerClassName={`icon-button cursor-pointer transition-colors hover:border-white/25 ${pillClasses}`}
      maxWidth={236}
      estimatedHeight={58}
    >
      {pillBody}
    </CleanTooltip>
  );
}

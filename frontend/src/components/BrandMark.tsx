interface BrandMarkProps {
  className?: string;
}

/**
 * ODDSLOCK "Pick Confirmado" emblem: open precision ring pierced by a sharp checkmark.
 * Theme-aware via CSS custom properties (--brand-ring, --brand-check).
 */
export function BrandMark({ className = 'h-5 w-5' }: BrandMarkProps) {
  return (
    <svg
      viewBox="0 0 64 64"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
      className={className}
    >
      <path
        d="M 49.9 32.3 A 20 20 0 1 1 35.2 14.7"
        stroke="var(--brand-ring)"
        strokeWidth="5.4"
        strokeLinecap="round"
      />
      <path
        d="M 21 34 L 29.5 42.5 L 54 14"
        stroke="var(--brand-check)"
        strokeWidth="6.4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/**
 * Primary header lockup: Pick Confirmado badge + ODDSLOCK wordmark + vertical 利確 kanji stamp
 * (stamp from `sm` up; on phones the header needs the width and 利確 stays in the footer).
 */
export function BrandLockup() {
  return (
    <span className="inline-flex items-center gap-2 sm:gap-2.5">
      <span
        aria-hidden="true"
        className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-[#C8F135]/40 bg-[#C8F135]/10 sm:h-9 sm:w-9"
      >
        <BrandMark className="h-[20px] w-[20px] sm:h-[22px] sm:w-[22px]" />
      </span>
      <span className="brand-word inline-flex items-center gap-1.5 sm:gap-2">
        <span className="font-bold tracking-[0.06em] text-[#F3F4F6]">ODDSLOCK</span>
        <span
          lang="ja"
          aria-hidden="true"
          className="hidden border-l border-[#C8F135]/40 pl-1.5 text-small leading-[1.05] font-bold text-[#C8F135] select-none sm:inline"
          style={{ writingMode: 'vertical-rl', textOrientation: 'upright' }}
        >
          利確
        </span>
      </span>
    </span>
  );
}

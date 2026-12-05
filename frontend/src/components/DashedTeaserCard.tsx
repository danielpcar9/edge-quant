import { ArrowRight } from 'lucide-react';

export interface DashedTeaserAction {
  label: string;
  onClick: () => void;
  variant?: 'primary' | 'secondary';
}

export interface DashedTeaserCardProps {
  eyebrow?: string;
  title: string;
  description: string;
  previewVariant?: 'top5' | 'table' | 'signals' | 'picks' | 'quiniela' | 'audit';
  primaryAction?: DashedTeaserAction;
  secondaryAction?: DashedTeaserAction;
  compact?: boolean;
  className?: string;
}

function TeaserGhostPreview({
  variant,
}: {
  variant: NonNullable<DashedTeaserCardProps['previewVariant']>;
}) {
  if (variant === 'table') {
    return (
      <div
        aria-hidden="true"
        className="dashed-teaser-ghost mx-auto mb-3.5 max-w-md space-y-1.5 rounded-xl p-2.5 text-left"
      >
        <div className="mono-nums grid grid-cols-4 gap-2 text-caption font-semibold tracking-wider uppercase opacity-70">
          <span>Partido</span>
          <span className="text-right">Mod.</span>
          <span className="text-right">Mkt.</span>
          <span className="text-right">Ventaja</span>
        </div>
        {[0, 1].map((row) => (
          <div key={row} className="grid grid-cols-4 items-center gap-2">
            <span className="h-2.5 w-20 rounded bg-current opacity-20" />
            <span className="ml-auto h-2.5 w-8 rounded bg-current opacity-15" />
            <span className="ml-auto h-2.5 w-8 rounded bg-current opacity-15" />
            <span className="ml-auto h-4 w-12 rounded-md border border-dashed border-[#C8F135]/45 bg-[#C8F135]/10" />
          </div>
        ))}
      </div>
    );
  }

  if (variant === 'top5') {
    return (
      <div
        aria-hidden="true"
        className="dashed-teaser-ghost mb-3 flex items-center justify-between gap-4 rounded-xl px-3 py-2"
      >
        <div className="min-w-0 flex-1 space-y-1.5">
          <div className="h-2 w-3/4 rounded bg-current opacity-25" />
          <div className="h-2 w-1/2 rounded bg-current opacity-15" />
        </div>
        <div className="flex h-6 shrink-0 items-end gap-1">
          {[45, 70, 55, 85, 65, 90, 50, 75, 60, 80].map((pct, idx) => (
            <span
              key={idx}
              className="w-1.5 rounded-sm bg-current opacity-25"
              style={{ height: `${pct}%` }}
            />
          ))}
        </div>
      </div>
    );
  }

  if (variant === 'picks') {
    return (
      <div
        aria-hidden="true"
        className="dashed-teaser-ghost mb-3 grid grid-cols-3 gap-2 rounded-xl p-2.5 text-caption"
      >
        <div className="space-y-1">
          <span className="block opacity-70">Partido</span>
          <span className="block h-2.5 w-14 rounded bg-current opacity-20" />
        </div>
        <div className="space-y-1">
          <span className="block opacity-70">Apuesta MXN</span>
          <span className="block h-2.5 w-12 rounded bg-[#C8F135]/35" />
        </div>
        <div className="space-y-1 text-right">
          <span className="block opacity-70">Resultado</span>
          <span className="ml-auto block h-2.5 w-10 rounded bg-current opacity-20" />
        </div>
      </div>
    );
  }

  if (variant === 'quiniela') {
    return (
      <div
        aria-hidden="true"
        className="dashed-teaser-ghost mx-auto mb-3.5 flex max-w-md flex-wrap justify-center gap-1.5"
      >
        {['Ganador / Margen', 'HT / FT', 'Total TDs', 'Total FGs', '1H', 'Primer Score'].map(
          (tag) => (
            <span
              key={tag}
              className="mono-nums rounded-full border border-dashed border-current/25 px-2 py-0.5 text-caption opacity-75"
            >
              {tag}
            </span>
          )
        )}
      </div>
    );
  }

  if (variant === 'audit') {
    return (
      <div
        aria-hidden="true"
        className="dashed-teaser-ghost mx-auto mb-3 flex max-w-sm items-center justify-between gap-2 rounded-xl px-3 py-2 text-caption"
      >
        <span className="mono-nums opacity-75">Tomada</span>
        <span className="h-px flex-1 border-t border-dashed border-current/30" />
        <span className="mono-nums opacity-75">Cierre</span>
        <span className="h-px flex-1 border-t border-dashed border-current/30" />
        <span className="mono-nums rounded-full border border-dashed border-teal-400/50 px-2 py-0.5 text-teal-300">
          Ganó al cierre
        </span>
      </div>
    );
  }

  return null;
}

/**
 * Reusable dashed-border teaser replacing dull empty-state boxes across ODDSLOCK.
 * Communicates what lives here when active or matches a filter, with direct action CTAs.
 */
export function DashedTeaserCard({
  eyebrow,
  title,
  description,
  previewVariant = 'signals',
  primaryAction,
  secondaryAction,
  compact = false,
  className = '',
}: DashedTeaserCardProps) {
  return (
    <article
      className={`dashed-teaser rounded-2xl ${compact ? 'p-4' : 'p-5 sm:p-6'} ${className}`}
    >
      {previewVariant && <TeaserGhostPreview variant={previewVariant} />}

      {eyebrow && (
        <p className="mono-nums text-caption font-semibold tracking-[0.14em] text-[#8B9BB8] uppercase">
          {eyebrow}
        </p>
      )}
      <h3 className="mt-1 text-body font-bold text-[#F8FAFC]">{title}</h3>
      <p className="mt-1 max-w-2xl text-small leading-relaxed text-[#CBD5E1]">{description}</p>

      {(primaryAction || secondaryAction) && (
        <div className="mt-3.5 flex flex-wrap items-center gap-2">
          {primaryAction && (
            <button
              type="button"
              onClick={primaryAction.onClick}
              className={`inline-flex min-h-[44px] items-center gap-1.5 rounded-full px-4 py-2 text-small font-bold transition-opacity hover:opacity-90 ${
                primaryAction.variant === 'secondary'
                  ? 'border border-white/[0.16] bg-white/[0.04] text-[#F8FAFC] hover:border-[#C8F135]/50'
                  : 'bg-[#C8F135] text-[#080C18]'
              }`}
            >
              <span>{primaryAction.label}</span>
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          )}

          {secondaryAction && (
            <button
              type="button"
              onClick={secondaryAction.onClick}
              className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-white/[0.16] bg-white/[0.04] px-4 py-2 text-small font-semibold text-[#CBD5E1] transition-colors hover:border-[#C8F135]/50 hover:text-[#F8FAFC]"
            >
              <span>{secondaryAction.label}</span>
            </button>
          )}
        </div>
      )}
    </article>
  );
}

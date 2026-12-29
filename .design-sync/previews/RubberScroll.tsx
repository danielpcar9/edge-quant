import { type ReactNode } from 'react';
import { PillarDots, RubberScroll, sampleSignals } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

/** Región con scroll que rebota en los bordes (rueda, trackpad y táctil). */
export const FilaHorizontal = () => (
  <Lienzo w={420}>
    <RubberScroll axis="x" className="flex gap-3 overflow-x-auto" role="region" aria-label="Señales" tabIndex={0}>
      {[sampleSignals.pick, sampleSignals.maybe, sampleSignals.total, sampleSignals.nhl].map((s) => (
        <div key={s.game_id} className="shrink-0 rounded-2xl border border-[var(--surface-border)] bg-[var(--bg-surface)] p-4" style={{ width: 210 }}>
          <p className="text-caption" style={{ color: 'var(--text-muted)' }}>{s.sport}</p>
          <p className="mb-2 text-body font-bold">{s.recommended_side}</p>
          <PillarDots pillars={s.confluence_pillars} score={s.confluence_score} compact />
        </div>
      ))}
    </RubberScroll>
  </Lienzo>
);

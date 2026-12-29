import { type ReactNode } from 'react';
import { DayFilterDropdown } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

const dias = [
  { key: '2026-12-28', compactLabel: 'Hoy', fullLabel: 'Hoy, lun 28 dic', count: 12, hasPick: true },
  { key: '2026-12-29', compactLabel: 'Mañana', fullLabel: 'Mañana, mar 29 dic', count: 9, hasPick: false },
];

export const Hoy = () => (
  <Lienzo w={320}>
    <DayFilterDropdown dayOptions={dias} activeDayKey="2026-12-28" totalCount={37} onSelectDay={() => {}} />
  </Lienzo>
);

export const TodosLosDias = () => (
  <Lienzo w={320}>
    <DayFilterDropdown dayOptions={dias} activeDayKey={null} totalCount={37} onSelectDay={() => {}} />
  </Lienzo>
);

import { useState, type ReactNode } from 'react';
import { ToggleGroup, ToggleGroupItem } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

/** Filtro principal (bandeja con pastilla lima). La pastilla activa se dibuja con `.filter-option-pill`. */
export const MercadoPrincipal = () => {
  const [v, setV] = useState('spreads');
  const tabs = [['moneyline', 'Ganador'], ['spreads', 'Spread'], ['totals', 'Totales']];
  return (
    <Lienzo w={460}>
      <ToggleGroup aria-label="Seleccionar mercado" value={v} onValueChange={setV}>
        {tabs.map(([id, label]) => (
          <ToggleGroupItem key={id} value={id}>
            {v === id && <span aria-hidden="true" className="filter-option-pill" />}
            <span className="filter-option-label" data-label={label}>{label}</span>
          </ToggleGroupItem>
        ))}
      </ToggleGroup>
    </Lienzo>
  );
};

/** Filtros secundarios: `variant="plain"`, con conteo opcional. */
export const LigaSecundaria = () => {
  const [v, setV] = useState('ALL');
  const tabs: [string, string, number][] = [['ALL', 'Todas', 37], ['NFL', 'NFL', 16], ['NBA', 'NBA', 12], ['NHL', 'NHL', 9]];
  return (
    <Lienzo w={460}>
      <ToggleGroup variant="plain" aria-label="Seleccionar liga" value={v} onValueChange={setV}>
        {tabs.map(([id, label, n]) => (
          <ToggleGroupItem key={id} value={id} aria-label={`${label}, ${n} partidos`}>
            <span className="filter-option-label" data-label={label}>{label}</span>
            <span aria-hidden="true" className="filter-option-count">{n}</span>
          </ToggleGroupItem>
        ))}
      </ToggleGroup>
    </Lienzo>
  );
};

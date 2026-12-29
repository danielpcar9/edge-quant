import { useState } from 'react';
import { Popover, PopoverContent, PopoverTrigger, ToggleGroup, ToggleGroupItem } from 'oddslock-ui';

export const MasFiltros = () => {
  const [liga, setLiga] = useState('NBA');
  return (
    <div style={{ background: 'var(--bg-canvas)', padding: 24, minHeight: 300 }}>
      <Popover defaultOpen>
        <PopoverTrigger className="ui-menu-item rounded-full border border-[var(--surface-border)] px-4 text-small font-semibold" style={{ color: 'var(--text-primary)' }}>
          Más filtros
        </PopoverTrigger>
        <PopoverContent align="start">
          <p className="mb-2 text-caption" style={{ color: 'var(--text-muted)' }}>Liga</p>
          <ToggleGroup variant="plain" aria-label="Seleccionar liga" value={liga} onValueChange={setLiga}>
            {['NFL', 'NBA', 'NHL'].map((l) => (
              <ToggleGroupItem key={l} value={l}>
                <span className="filter-option-label" data-label={l}>{l}</span>
              </ToggleGroupItem>
            ))}
          </ToggleGroup>
        </PopoverContent>
      </Popover>
    </div>
  );
};

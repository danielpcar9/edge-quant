import { useState } from 'react';
import { Calendar, ChevronDown } from 'lucide-react';
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger,
} from './ui/dropdown-menu';

export interface DayOptionItem {
  key: string;
  compactLabel: string;
  fullLabel: string;
  count: number;
  hasPick: boolean;
}

interface DayFilterDropdownProps {
  dayOptions: DayOptionItem[];
  activeDayKey: string | null;
  totalCount: number;
  onSelectDay: (selection: 'all' | string) => void;
}

const ALL_DAYS = 'all';

/**
 * Fecha de Partidos: los días salen de los datos (Hoy, Mañana y fechas concretas, con conteo
 * y punto si hay pick) más «Todas las fechas». Solo se elige entre esas opciones, así que es un
 * Dropdown Menu de shadcn con opciones únicas (RadioGroup), no un calendario. Con un solo día
 * no hay nada que elegir y queda como chip estático.
 */
export function DayFilterDropdown({
  dayOptions,
  activeDayKey,
  totalCount,
  onSelectDay,
}: DayFilterDropdownProps) {
  const [open, setOpen] = useState(false);

  if (dayOptions.length === 1) {
    const onlyDay = dayOptions[0];
    return (
      <span className="filter-day inline-flex min-h-[44px] shrink-0 items-center gap-1.5 px-2 whitespace-nowrap">
        <Calendar className="h-4 w-4 shrink-0 md:h-[18px] md:w-[18px]" aria-hidden="true" />
        <span>{onlyDay.compactLabel}</span>
        <span className="filter-option-count">{onlyDay.count}</span>
      </span>
    );
  }

  const activeDay = activeDayKey ? dayOptions.find((d) => d.key === activeDayKey) : undefined;
  const isSpecificDay = Boolean(activeDay);
  const triggerLabel = activeDay ? activeDay.compactLabel : 'Todas';
  const triggerCount = activeDay ? activeDay.count : totalCount;

  return (
    <DropdownMenu open={open} onOpenChange={setOpen}>
      <DropdownMenuTrigger
        aria-label={`Filtrar por fecha: ${activeDay ? activeDay.fullLabel : 'Todas las fechas'} (${triggerCount})`}
        data-selected={isSpecificDay}
        className="filter-day inline-flex min-h-[44px] max-w-full min-w-0 items-center gap-1 rounded-lg px-1.5 whitespace-nowrap sm:gap-1.5 sm:px-2"
      >
        <Calendar className="h-4 w-4 shrink-0 md:h-[18px] md:w-[18px]" aria-hidden="true" />
        <span className="min-w-0 truncate">{triggerLabel}</span>
        <span className="filter-option-count">{triggerCount}</span>
        <ChevronDown
          className={`filter-more-chevron h-3 w-3 shrink-0 md:h-3.5 md:w-3.5 ${open ? 'rotate-180' : ''}`}
          aria-hidden="true"
        />
      </DropdownMenuTrigger>

      <DropdownMenuContent align="end" className="w-[236px] max-w-[calc(100vw-24px)]">
        <DropdownMenuLabel>Filtrar por fecha</DropdownMenuLabel>
        <DropdownMenuRadioGroup
          value={activeDay ? activeDay.key : ALL_DAYS}
          onValueChange={(value) => onSelectDay(value === ALL_DAYS ? 'all' : value)}
          className="space-y-0.5"
        >
          <DropdownMenuRadioItem value={ALL_DAYS}>
            <span className="min-w-0 flex-1">Todas las fechas</span>
            <span className="ui-menu-count mono-nums text-caption">{totalCount}</span>
          </DropdownMenuRadioItem>

          {dayOptions.map((day) => (
            <DropdownMenuRadioItem key={day.key} value={day.key}>
              <span className="inline-flex min-w-0 flex-1 items-center gap-2">
                {day.hasPick && <span className="ui-menu-dot h-1.5 w-1.5 shrink-0 rounded-full" aria-hidden="true" />}
                <span className="truncate">{day.fullLabel}</span>
                {day.hasPick && <span className="sr-only">(con pick)</span>}
              </span>
              <span className="ui-menu-count mono-nums text-caption">{day.count}</span>
            </DropdownMenuRadioItem>
          ))}
        </DropdownMenuRadioGroup>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

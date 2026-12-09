import { type CSSProperties, useCallback, useEffect, useId, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Calendar, Check, ChevronDown } from 'lucide-react';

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

type AnchorCSSProperties = CSSProperties & {
  anchorName?: string;
  positionAnchor?: string;
};

function supportsNativePopover(): boolean {
  return typeof HTMLElement !== 'undefined' && Object.hasOwn(HTMLElement.prototype, 'popover');
}

function supportsAnchorPositionArea(): boolean {
  return typeof CSS !== 'undefined' && CSS.supports('position-area: block-end');
}

function positionPopoverNearTrigger(trigger: HTMLElement, popover: HTMLElement): void {
  const rect = trigger.getBoundingClientRect();
  const popRect = popover.getBoundingClientRect();
  const popW = popRect.width > 0 ? popRect.width : 236;
  const popH = popRect.height > 0 ? popRect.height : 196;
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const margin = 12;
  const gap = 6;

  const left = Math.max(margin, Math.min(vw - margin - popW, rect.right - popW));
  let top = rect.bottom + gap;
  if (top + popH > vh - margin && rect.top - gap - popH >= margin) {
    top = rect.top - gap - popH;
  } else {
    top = Math.max(margin, Math.min(vh - margin - popH, top));
  }

  popover.style.left = `${Math.round(left)}px`;
  popover.style.top = `${Math.round(top)}px`;
}

export function DayFilterDropdown({
  dayOptions,
  activeDayKey,
  totalCount,
  onSelectDay,
}: DayFilterDropdownProps) {
  const [isOpen, setIsOpen] = useState(false);

  const rawId = useId();
  const safeId = rawId.replace(/[^a-zA-Z0-9_-]/g, '');
  const popoverId = `day-filter-${safeId}`;
  const anchorName = `--day-anchor-${safeId}`;

  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const hasNativePopover = supportsNativePopover();

  useEffect(() => {
    const popoverEl = popoverRef.current;
    if (!hasNativePopover || !popoverEl) return;

    const handleToggle = (event: Event) => {
      const toggleEvent = event as ToggleEvent;
      const opening = toggleEvent.newState === 'open';
      setIsOpen(opening);
      if (opening && !supportsAnchorPositionArea() && triggerRef.current) {
        positionPopoverNearTrigger(triggerRef.current, popoverEl);
      }
    };

    popoverEl.addEventListener('toggle', handleToggle);
    return () => {
      popoverEl.removeEventListener('toggle', handleToggle);
    };
  }, [hasNativePopover]);

  useEffect(() => {
    if (hasNativePopover || !isOpen) return;
    const popoverEl = popoverRef.current;
    const triggerEl = triggerRef.current;
    if (popoverEl && triggerEl) {
      positionPopoverNearTrigger(triggerEl, popoverEl);
    }

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setIsOpen(false);
        triggerRef.current?.focus();
      }
    };
    const handlePointerDown = (event: PointerEvent) => {
      const target = event.target as Node | null;
      if (
        target &&
        !triggerRef.current?.contains(target) &&
        !popoverRef.current?.contains(target)
      ) {
        setIsOpen(false);
      }
    };

    document.addEventListener('keydown', handleKeyDown);
    document.addEventListener('pointerdown', handlePointerDown);
    return () => {
      document.removeEventListener('keydown', handleKeyDown);
      document.removeEventListener('pointerdown', handlePointerDown);
    };
  }, [hasNativePopover, isOpen]);

  const closePopover = useCallback(() => {
    if (hasNativePopover) {
      const popoverEl = popoverRef.current;
      if (popoverEl && popoverEl.matches(':popover-open')) {
        popoverEl.hidePopover();
      }
    } else {
      setIsOpen(false);
    }
  }, [hasNativePopover]);

  if (dayOptions.length === 0) return null;

  if (dayOptions.length === 1) {
    const onlyDay = dayOptions[0];
    return (
      <span className="filter-chip-secondary mono-nums inline-flex min-h-[44px] shrink-0 items-center gap-1.5 rounded-full px-3 text-small font-semibold whitespace-nowrap">
        <Calendar className="h-3.5 w-3.5 shrink-0 opacity-80" aria-hidden="true" />
        <span>
          {onlyDay.compactLabel} ({onlyDay.count})
        </span>
      </span>
    );
  }

  const activeDay = activeDayKey ? dayOptions.find((d) => d.key === activeDayKey) : undefined;
  const isSpecificDay = Boolean(activeDay);
  const triggerLabel = activeDay ? activeDay.compactLabel : 'Todas';
  const triggerCount = activeDay ? activeDay.count : totalCount;

  const popoverContent = (
    <>
      <p className="share-popover-caption px-2.5 pt-1.5 pb-1 text-caption font-semibold tracking-wider uppercase">
        Filtrar por fecha
      </p>
      <div className="space-y-0.5">
        <button
          type="button"
          onClick={() => {
            onSelectDay('all');
            closePopover();
          }}
          className={`share-popover-item flex min-h-[44px] w-full items-center justify-between gap-2 rounded-xl border px-2.5 py-2 text-left text-small ${
            !isSpecificDay
              ? 'border-[#C8F135]/45 bg-[#C8F135]/12 font-bold text-[#C8F135]'
              : 'border-transparent font-medium'
          }`}
        >
          <span>Todas las fechas</span>
          <span className="mono-nums inline-flex items-center gap-1.5 text-caption">
            <span className={!isSpecificDay ? 'opacity-90' : 'share-popover-sub'}>
              {totalCount}
            </span>
            {!isSpecificDay && <Check className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />}
          </span>
        </button>

        {dayOptions.map((day) => {
          const isSelected = activeDayKey === day.key;
          return (
            <button
              key={day.key}
              type="button"
              onClick={() => {
                onSelectDay(day.key);
                closePopover();
              }}
              className={`share-popover-item flex min-h-[44px] w-full items-center justify-between gap-2 rounded-xl border px-2.5 py-2 text-left text-small ${
                isSelected
                  ? 'border-[#C8F135]/45 bg-[#C8F135]/12 font-bold text-[#C8F135]'
                  : 'border-transparent font-medium'
              }`}
            >
              <span className="inline-flex min-w-0 items-center gap-2">
                {day.hasPick && (
                  <span
                    className="h-1.5 w-1.5 shrink-0 rounded-full bg-[#C8F135]"
                    aria-hidden="true"
                  />
                )}
                <span className="truncate">{day.fullLabel}</span>
              </span>
              <span className="mono-nums inline-flex shrink-0 items-center gap-1.5 text-caption">
                <span className={isSelected ? 'opacity-90' : 'share-popover-sub'}>
                  {day.count}
                </span>
                {isSelected && <Check className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />}
              </span>
            </button>
          );
        })}
      </div>
    </>
  );

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        popoverTarget={hasNativePopover ? popoverId : undefined}
        onClick={
          hasNativePopover
            ? undefined
            : () => {
                setIsOpen((prev) => !prev);
              }
        }
        aria-expanded={isOpen}
        aria-controls={popoverId}
        aria-label={`Filtrar por fecha: ${activeDay ? activeDay.fullLabel : 'Todas las fechas'} (${triggerCount})`}
        style={{ anchorName } as AnchorCSSProperties}
        className={`mono-nums inline-flex min-h-[44px] max-w-full min-w-0 items-center gap-1 rounded-full px-2.5 text-small whitespace-nowrap transition-colors sm:gap-1.5 sm:px-3 ${
          isSpecificDay ? 'filter-chip-active font-bold' : 'filter-chip-secondary font-semibold'
        }`}
      >
        <Calendar className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
        <span className="min-w-0 truncate">
          {triggerLabel} <span className="opacity-80">({triggerCount})</span>
        </span>
        <ChevronDown
          className={`h-3 w-3 shrink-0 opacity-80 transition-transform duration-[180ms] ${
            isOpen ? 'rotate-180' : ''
          }`}
          aria-hidden="true"
        />
      </button>

      {hasNativePopover ? (
        <div
          id={popoverId}
          ref={popoverRef}
          popover="auto"
          style={{ positionAnchor: anchorName } as AnchorCSSProperties}
          className="share-popover w-[236px] max-w-[calc(100vw-24px)] rounded-2xl p-1.5"
        >
          {popoverContent}
        </div>
      ) : (
        isOpen &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            id={popoverId}
            ref={popoverRef}
            className="share-popover fixed w-[236px] max-w-[calc(100vw-24px)] rounded-2xl p-1.5"
          >
            {popoverContent}
          </div>,
          document.body
        )
      )}
    </>
  );
}

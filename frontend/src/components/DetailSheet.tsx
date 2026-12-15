import { useEffect, useId, useRef, useState, type ReactNode, type RefObject } from 'react';
import { createPortal } from 'react-dom';
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion';
import { X } from 'lucide-react';
import {
  DRAWER_CLOSE_S,
  DRAWER_OPEN_S,
  EASE_STANDARD,
  SCRIM_CLOSE_S,
  SCRIM_OPEN_S,
} from '../utils/motion';

/**
 * Hoja de detalle (§6.7 de DESIGN_SYSTEM.md). Escrita desde cero, sin código de terceros.
 *
 * - < 1024 px: hoja inferior que sube desde el borde (máx. 92 dvh).
 * - ≥ 1024 px: cajón lateral derecho de 500 px (variante `side`).
 * - Variante `dialog` (banca, calculadora): desde 640 px es una caja centrada de 560 px.
 * - Un solo cierre visible («Cerrar»), más Esc y toque en el fondo.
 * - Foco: al abrir va a «Cerrar», Tab no sale de la hoja y al cerrar vuelve al control que la abrió.
 * - El fondo usa `.stage-modal-open`, que atenúa encabezado, filtros y dock; al cerrar todo recupera color.
 * - Solo anima transform y opacidad; con `prefers-reduced-motion` aparece y desaparece sin animación.
 */

interface DetailSheetProps {
  open: boolean;
  onClose: () => void;
  /** Título visible y nombre accesible del diálogo. */
  title: ReactNode;
  /** Línea secundaria bajo el título (equipos, hora). */
  subtitle?: ReactNode;
  /** Acciones extra en el encabezado, antes de «Cerrar». */
  headerActions?: ReactNode;
  /** `side` (detalle): lateral en >= 1024 px. `dialog` (banca, calculadora): centrado desde 640 px. */
  variant?: 'side' | 'dialog';
  /** Elemento que recibe el foco al abrir (p. ej. el campo de la banca). Por defecto, «Cerrar». */
  initialFocusRef?: RefObject<HTMLElement | null>;
  children: ReactNode;
}

const DESKTOP_QUERY = '(min-width: 1024px)';
const DIALOG_QUERY = '(min-width: 640px)';
const FOCUSABLE =
  'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

function useMediaQuery(query: string): boolean {
  const [matches, setMatches] = useState(() =>
    typeof window !== 'undefined' ? window.matchMedia(query).matches : false
  );
  useEffect(() => {
    const mq = window.matchMedia(query);
    const onChange = () => setMatches(mq.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, [query]);
  return matches;
}

export function DetailSheet({
  open,
  onClose,
  title,
  subtitle,
  headerActions,
  variant = 'side',
  initialFocusRef,
  children,
}: DetailSheetProps) {
  const reduced = useReducedMotion();
  const isWide = useMediaQuery(variant === 'dialog' ? DIALOG_QUERY : DESKTOP_QUERY);
  const titleId = useId();
  const sheetRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const onCloseRef = useRef(onClose);
  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);

  // Foco, Esc, trampa de Tab y bloqueo del scroll de fondo mientras la hoja está abierta.
  useEffect(() => {
    if (!open) return;
    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const prevOverflow = document.documentElement.style.overflow;
    document.documentElement.style.overflow = 'hidden';
    // El resto de la app queda fuera del árbol de accesibilidad y del foco mientras la hoja está abierta.
    const appRoot = document.getElementById('root');
    const prevInert = appRoot?.inert ?? false;
    if (appRoot) appRoot.inert = true;
    const raf = requestAnimationFrame(() =>
      (initialFocusRef?.current ?? closeRef.current)?.focus({ preventScroll: true })
    );

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        // Un popover o tooltip abierto dentro de la hoja se cierra primero; la hoja sigue abierta.
        let popoverOpen = false;
        try {
          popoverOpen = !!sheetRef.current?.querySelector(':popover-open');
        } catch {
          popoverOpen = false;
        }
        const tooltipOpen = !!document.querySelector('[data-od-tooltip-open="true"]');
        if (popoverOpen || tooltipOpen) return;
        e.stopPropagation();
        onCloseRef.current();
        return;
      }
      if (e.key !== 'Tab' || !sheetRef.current) return;
      const items = [...sheetRef.current.querySelectorAll<HTMLElement>(FOCUSABLE)].filter(
        (el) => el.offsetParent !== null || el === document.activeElement
      );
      if (items.length === 0) return;
      const first = items[0];
      const last = items[items.length - 1];
      const active = document.activeElement;
      if (e.shiftKey && (active === first || !sheetRef.current.contains(active))) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && (active === last || !sheetRef.current.contains(active))) {
        e.preventDefault();
        first.focus();
      }
    };
    document.addEventListener('keydown', onKeyDown, true);
    return () => {
      cancelAnimationFrame(raf);
      document.removeEventListener('keydown', onKeyDown, true);
      document.documentElement.style.overflow = prevOverflow;
      if (appRoot) appRoot.inert = prevInert;
      if (opener && opener.isConnected) opener.focus({ preventScroll: true });
    };
  }, [open, initialFocusRef]);

  if (typeof document === 'undefined') return null;

  const sheetMotion = !isWide
    ? { hidden: { y: '100%', opacity: 1 }, shown: { y: 0, opacity: 1 } }
    : variant === 'dialog'
      ? { hidden: { y: 16, opacity: 0 }, shown: { y: 0, opacity: 1 } }
      : { hidden: { x: '100%', opacity: 1 }, shown: { x: 0, opacity: 1 } };

  return createPortal(
    <AnimatePresence>
      {open && (
        <div key="detail-sheet" className="stage-modal-open fixed inset-0 z-50">
          <motion.div
            aria-hidden="true"
            onClick={onClose}
            initial={reduced ? false : { opacity: 0 }}
            animate={{ opacity: 1, transition: reduced ? { duration: 0 } : { duration: SCRIM_OPEN_S, ease: EASE_STANDARD } }}
            exit={{ opacity: 0, transition: reduced ? { duration: 0 } : { duration: SCRIM_CLOSE_S, ease: EASE_STANDARD } }}
            className="detail-sheet-scrim fixed inset-0"
          />
          <motion.div
            ref={sheetRef}
            role="dialog"
            aria-modal="true"
            aria-labelledby={titleId}
            initial={reduced ? false : sheetMotion.hidden}
            animate={{
              ...sheetMotion.shown,
              transition: reduced ? { duration: 0 } : { duration: DRAWER_OPEN_S, ease: EASE_STANDARD },
            }}
            exit={
              reduced
                ? { opacity: 0, transition: { duration: 0 } }
                : { ...sheetMotion.hidden, transition: { duration: DRAWER_CLOSE_S, ease: EASE_STANDARD } }
            }
            className={`detail-sheet depth-raised${variant === 'dialog' ? ' detail-sheet--dialog' : ''}`}
          >
            <span aria-hidden="true" className="detail-sheet-grabber" />
            <header className="detail-sheet-header">
              <div className="min-w-0 flex-1">
                <h2 id={titleId} className="mono-nums text-body font-semibold text-[var(--text-primary)]">
                  {title}
                </h2>
                {subtitle && <p className="mt-0.5 text-small text-[var(--text-muted)]">{subtitle}</p>}
              </div>
              <div className="flex shrink-0 items-center gap-1.5">
                {headerActions}
                <button
                  ref={closeRef}
                  type="button"
                  onClick={onClose}
                  className="detail-sheet-close"
                >
                  <X className="h-4 w-4 shrink-0" aria-hidden="true" />
                  <span>Cerrar</span>
                </button>
              </div>
            </header>
            <div className="detail-sheet-body">{children}</div>
          </motion.div>
        </div>
      )}
    </AnimatePresence>,
    document.body
  );
}

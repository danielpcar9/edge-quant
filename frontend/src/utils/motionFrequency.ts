/**
 * Frecuencia de uso → intensidad de la micro-interacción (principio 6).
 *
 * Las acciones frecuentes (seguir, guardar, cambiar de tab, votar) animan menos
 * cada vez que se repiten en la sesión; las raras (iniciar reto, compartir)
 * conservan el pulso completo y un anillo lima. El conteo vive solo en memoria
 * + sessionStorage (llave nueva, ninguna llave existente se renombra) y no toca
 * datos del modelo ni del usuario.
 */
export type MotionAction = 'follow' | 'save' | 'tab' | 'vote' | 'ladder-start' | 'share';

const RARE_ACTIONS: ReadonlySet<MotionAction> = new Set(['ladder-start', 'share']);
const SESSION_KEY = 'oddslock_motion_freq_v1';

/** Pico de escala inicial y mínimo para acciones frecuentes. */
const FREQUENT_PEAK = 1.08;
const FREQUENT_FLOOR = 1.025;
const FREQUENT_DECAY = 0.78;
/** Acciones raras: siempre el pulso completo + anillo. */
const RARE_PEAK = 1.11;
const RARE_RING_PX = 10;

let counts: Partial<Record<MotionAction, number>> | null = null;

function loadCounts(): Partial<Record<MotionAction, number>> {
  if (counts) return counts;
  counts = {};
  try {
    const raw = typeof sessionStorage !== 'undefined' ? sessionStorage.getItem(SESSION_KEY) : null;
    if (raw) {
      const parsed = JSON.parse(raw) as unknown;
      if (parsed && typeof parsed === 'object') {
        for (const [k, v] of Object.entries(parsed as Record<string, unknown>)) {
          if (typeof v === 'number' && Number.isFinite(v) && v >= 0) {
            counts[k as MotionAction] = Math.min(50, Math.floor(v));
          }
        }
      }
    }
  } catch {
    /* sessionStorage bloqueado: solo memoria */
  }
  return counts;
}

function saveCounts(): void {
  try {
    if (typeof sessionStorage !== 'undefined' && counts) {
      sessionStorage.setItem(SESSION_KEY, JSON.stringify(counts));
    }
  } catch {
    /* ignore */
  }
}

export function isRareAction(action: MotionAction): boolean {
  return RARE_ACTIONS.has(action);
}

/**
 * Intensidad 0..1 para la acción, registrando un uso más.
 * Frecuentes: 1, 0.78, 0.61, 0.47 … (piso 0.3). Raras: siempre 1.
 */
export function consumeMotionIntensity(action: MotionAction): number {
  const c = loadCounts();
  const used = c[action] ?? 0;
  c[action] = Math.min(50, used + 1);
  saveCounts();
  if (isRareAction(action)) return 1;
  return Math.max(0.3, FREQUENT_DECAY ** used);
}

/** Pico de escala del pulso para una intensidad dada. */
export function pulsePeakFor(action: MotionAction, intensity: number): number {
  if (isRareAction(action)) return RARE_PEAK;
  return FREQUENT_FLOOR + (FREQUENT_PEAK - FREQUENT_FLOOR) * Math.max(0, Math.min(1, intensity));
}

/**
 * Prepara el pulso de éxito justo antes de aplicar `.btn-overshoot-pop` /
 * `.mi-pulse` al mismo botón: fija `--mi-pulse-peak` (y `--mi-ring-size` para
 * acciones raras) en <html>. Devuelve la clase a usar.
 */
export function primeSuccessPulse(action: MotionAction): 'mi-pulse' | 'mi-pulse-rare' {
  const intensity = consumeMotionIntensity(action);
  const peak = pulsePeakFor(action, intensity);
  if (typeof document !== 'undefined') {
    const root = document.documentElement.style;
    root.setProperty('--mi-pulse-peak', peak.toFixed(3));
    root.setProperty('--mi-ring-size', isRareAction(action) ? `${RARE_RING_PX}px` : '0px');
  }
  return isRareAction(action) ? 'mi-pulse-rare' : 'mi-pulse';
}

/** Duración (s) de una transición de tab/ícono escalada por frecuencia (mín. 45%). */
export function scaledDuration(baseSeconds: number, intensity: number): number {
  return baseSeconds * (0.45 + 0.55 * Math.max(0, Math.min(1, intensity)));
}

/** Solo para pruebas. */
export function __resetMotionFrequencyForTests(): void {
  counts = {};
  saveCounts();
}

/** Intensidad actual sin registrar un uso (para íconos que acompañan al pulso). */
export function peekMotionIntensity(action: MotionAction): number {
  const used = loadCounts()[action] ?? 0;
  if (isRareAction(action)) return 1;
  return Math.max(0.3, FREQUENT_DECAY ** Math.max(0, used - 1));
}

/**
 * Cambio de tab: el panel nuevo entra con un wipe que se acorta con cada uso
 * (380 ms → ~170 ms). Fija `--mi-tab-dur` en <html> antes del render.
 */
export function primeTabSwitch(): number {
  const intensity = consumeMotionIntensity('tab');
  if (typeof document !== 'undefined') {
    const ms = Math.round(scaledDuration(0.38, intensity) * 1000);
    document.documentElement.style.setProperty('--mi-tab-dur', `${ms}ms`);
  }
  return intensity;
}

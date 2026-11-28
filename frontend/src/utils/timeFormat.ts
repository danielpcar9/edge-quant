import { useEffect, useState } from 'react';

/**
 * Shared minute-aligned clock hook so countdowns and "verificado hace X min"
 * update automatically every minute in the user's browser timezone.
 */
export function useMinuteClock(): number {
  const [nowMs, setNowMs] = useState<number>(() => Date.now());

  useEffect(() => {
    let intervalId: number | null = null;
    const msUntilNextMinute = 60_000 - (Date.now() % 60_000);

    const timeoutId = window.setTimeout(() => {
      setNowMs(Date.now());
      intervalId = window.setInterval(() => {
        setNowMs(Date.now());
      }, 60_000);
    }, msUntilNextMinute);

    return () => {
      window.clearTimeout(timeoutId);
      if (intervalId !== null) {
        window.clearInterval(intervalId);
      }
    };
  }, []);

  return nowMs;
}

/**
 * Format full date + local 24h clock time + live countdown in the browser's local timezone:
 * e.g. "Hoy · 20:30 · en 15 min", "Mañana · 19:00 · en 22 h", or "dom 29 nov · 12:00 · en 1 d 15 h".
 */
export function formatGameSchedule(iso: string, nowMs: number): {
  fullLabel: string;
  dateLabel: string;
  dayTag: string;
  timeLabel: string;
  relativeDay: 'today' | 'tomorrow' | 'future';
  countdownLabel: string;
  isLive: boolean;
} {
  try {
    const dt = new Date(iso);
    if (Number.isNaN(dt.getTime())) {
      return {
        fullLabel: iso,
        dateLabel: iso,
        dayTag: iso,
        timeLabel: '',
        relativeDay: 'future',
        countdownLabel: '',
        isLive: false,
      };
    }

    const nowDate = new Date(nowMs);
    const todayKey = getLocalDayKey(nowDate);
    const tomorrowDate = new Date(nowDate);
    tomorrowDate.setDate(tomorrowDate.getDate() + 1);
    const tomorrowKey = getLocalDayKey(tomorrowDate);
    const gameKey = getLocalDayKey(dt);

    const weekday = dt
      .toLocaleDateString('es-MX', { weekday: 'short' })
      .replace(/\.$/, '')
      .toLowerCase();
    const day = dt.getDate();
    const month = dt
      .toLocaleDateString('es-MX', { month: 'short' })
      .replace(/\.$/, '')
      .toLowerCase();
    const calendarLabel = `${weekday} ${day} ${month}`;

    const relativeDay: 'today' | 'tomorrow' | 'future' =
      gameKey === todayKey ? 'today' : gameKey === tomorrowKey ? 'tomorrow' : 'future';
    const dayTag =
      relativeDay === 'today' ? 'Hoy' : relativeDay === 'tomorrow' ? 'Mañana' : calendarLabel;
    const timeLabel = dt.toLocaleTimeString('es-MX', {
      hour: '2-digit',
      minute: '2-digit',
      hour12: false,
    });
    const dateLabel = `${dayTag} · ${timeLabel}`;

    const diffMs = dt.getTime() - nowMs;
    if (diffMs <= 0) {
      return {
        fullLabel: `${dayTag} · en curso`,
        dateLabel,
        dayTag,
        timeLabel,
        relativeDay,
        countdownLabel: 'en curso',
        isLive: true,
      };
    }

    const totalMinutes = Math.max(1, Math.floor(diffMs / 60_000));
    const totalHours = Math.floor(totalMinutes / 60);
    const remMinutes = totalMinutes % 60;

    let countdownLabel: string;
    if (totalHours === 0) {
      countdownLabel = `en ${remMinutes} min`;
    } else if (totalHours < 72) {
      countdownLabel =
        remMinutes > 0 ? `en ${totalHours} h ${remMinutes} min` : `en ${totalHours} h`;
    } else {
      const days = Math.floor(totalHours / 24);
      const remHours = totalHours % 24;
      countdownLabel = remHours > 0 ? `en ${days} d ${remHours} h` : `en ${days} d`;
    }

    return {
      fullLabel: `${dateLabel} · ${countdownLabel}`,
      dateLabel,
      dayTag,
      timeLabel,
      relativeDay,
      countdownLabel,
      isLive: false,
    };
  } catch {
    return {
      fullLabel: iso,
      dateLabel: iso,
      dayTag: iso,
      timeLabel: '',
      relativeDay: 'future',
      countdownLabel: '',
      isLive: false,
    };
  }
}

/**
 * Compute freshness state for the top bar status chip based on the 60-min auto-sync interval:
 * - fresh (green): <= 75 min (1.25x interval)
 * - stale (amber): 76..120 min (2x interval)
 * - expired (red): > 120 min or sync failed
 */
export function getFreshnessStatus(
  iso: string | null,
  nowMs: number,
  hasSyncError = false
): {
  label: string;
  shortLabel: string;
  tone: 'fresh' | 'stale' | 'expired';
} {
  if (hasSyncError) {
    return { label: 'Error al actualizar', shortLabel: 'Error', tone: 'expired' };
  }
  if (!iso) {
    return { label: 'Sin sincronizar', shortLabel: 'Sin sync', tone: 'stale' };
  }
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) {
    return { label: 'Actualizado recientemente', shortLabel: 'Actualizado', tone: 'stale' };
  }
  const diffMin = Math.max(0, Math.floor((nowMs - dt.getTime()) / 60_000));
  const label =
    diffMin < 1
      ? 'Actualizado hace <1 min'
      : diffMin < 60
        ? `Actualizado hace ${diffMin} min`
        : `Actualizado hace ${Math.floor(diffMin / 60)} h ${diffMin % 60} min`;
  const shortLabel =
    diffMin < 1
      ? 'Hace <1 min'
      : diffMin < 60
        ? `Hace ${diffMin} min`
        : `Hace ${Math.floor(diffMin / 60)} h ${diffMin % 60} m`;

  if (diffMin <= 75) return { label, shortLabel, tone: 'fresh' };
  if (diffMin <= 120) return { label, shortLabel, tone: 'stale' };
  return { label, shortLabel, tone: 'expired' };
}

/**
 * Local-timezone calendar day key ("YYYY-MM-DD") for grouping/filtering games by date.
 */
export function getLocalDayKey(date: Date): string {
  const y = date.getFullYear();
  const m = String(date.getMonth() + 1).padStart(2, '0');
  const d = String(date.getDate()).padStart(2, '0');
  return `${y}-${m}-${d}`;
}

/**
 * Format compact Spanish day pill label in the user's browser timezone
 * (e.g. "Hoy", "Mañana", "dom 29 nov").
 */
export function formatDayPillLabel(
  dayKey: string,
  date: Date,
  todayKey: string,
  tomorrowKey: string
): { compact: string; full: string } {
  const shortDay = date
    .toLocaleDateString('es-MX', { weekday: 'short', day: 'numeric' })
    .replace(/\./g, '')
    .toLowerCase();
  if (dayKey === todayKey) {
    return { compact: 'Hoy', full: `Hoy · ${shortDay}` };
  }
  if (dayKey === tomorrowKey) {
    return { compact: 'Mañana', full: `Mañana · ${shortDay}` };
  }
  const withMonth = date
    .toLocaleDateString('es-MX', { weekday: 'short', day: 'numeric', month: 'short' })
    .replace(/\./g, '')
    .toLowerCase();
  return { compact: shortDay, full: withMonth };
}

/**
 * Format relative verification age from a real snapshot/sync timestamp:
 * e.g. "verificado hace 12 min" or "verificado hace 1 h 15 min".
 */
export function formatVerifiedAgo(iso: string | null, nowMs: number): string {
  if (!iso) return 'verificado en esta sesión';
  try {
    const dt = new Date(iso);
    if (Number.isNaN(dt.getTime())) return 'verificado recientemente';
    const diffMin = Math.max(0, Math.floor((nowMs - dt.getTime()) / 60_000));
    if (diffMin < 1) return 'verificado hace menos de 1 min';
    if (diffMin < 60) return `verificado hace ${diffMin} min`;
    const hours = Math.floor(diffMin / 60);
    const remMin = diffMin % 60;
    if (hours < 24) {
      return remMin > 0
        ? `verificado hace ${hours} h ${remMin} min`
        : `verificado hace ${hours} h`;
    }
    const days = Math.floor(hours / 24);
    return `verificado hace ${days} d`;
  } catch {
    return 'verificado recientemente';
  }
}

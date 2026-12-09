/**
 * Shared ODDSLOCK UX motion tokens.
 * - Standard ease-in-out everywhere: cubic-bezier(0.4, 0, 0.2, 1) (zero linear motion)
 * - Row stagger: 50 ms per row, capped at 6 rows (300 ms max cascade)
 * - Dropdowns/popovers: 180 ms open (150–250 ms range), 110 ms fast close, 95% -> 100% scale
 * - Panels/modals: fast exits (half of entry duration)
 * - Bounce reserved exclusively for celebratory milestones (e.g. completing a Reto Escalera step)
 */
export const EASE_STANDARD = [0.4, 0, 0.2, 1] as const;

export const ROW_STAGGER_S = 0.05;
export const ROW_STAGGER_MAX_INDEX = 6;

export function rowStaggerDelay(index: number): number {
  return Math.min(Math.max(0, index), ROW_STAGGER_MAX_INDEX) * ROW_STAGGER_S;
}

export const DROPDOWN_OPEN_S = 0.18; // 180 ms (within 150–250 ms)
export const DROPDOWN_CLOSE_S = 0.11; // 110 ms (< open)

export const PANEL_OPEN_S = 0.22;
export const PANEL_CLOSE_S = 0.11;
export const DRAWER_OPEN_S = 0.24;
export const DRAWER_CLOSE_S = 0.12;
export const SCRIM_OPEN_S = 0.2;
export const SCRIM_CLOSE_S = 0.11;

export const FOLLOW_THROUGH_DELAY_S = 0.045; // 45 ms content settle after container
export const FOLLOW_THROUGH_BODY_DELAY_S = 0.075; // 75 ms tab body settle

export const CELEBRATE_SPRING = {
  type: 'spring' as const,
  stiffness: 420,
  damping: 18,
};

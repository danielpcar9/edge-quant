// From Uiverse.io by mahiatlinux - https://uiverse.io/mahiatlinux/honest-emu-97
// MIT License, Copyright (c) PriyanshuGupta28 (Priyanshu Gupta), mahiatlinux (Maheswar Kumar)

export interface TooltipAnchorRect {
  left: number;
  top: number;
  bottom: number;
  width: number;
  height?: number;
}

export interface TooltipViewport {
  width: number;
  height: number;
}

export interface TooltipSize {
  width: number;
  height: number;
}

export interface TooltipPositionOptions {
  /** Minimum clearance from viewport horizontal edges (px). */
  margin?: number;
  /** Vertical gap between trigger and tooltip (px). */
  gap?: number;
  /** Preferred maximum tooltip width before clamping to viewport (px). */
  preferredMaxWidth?: number;
  /** Minimum vertical space required above trigger before flipping below (px). */
  minTopClearance?: number;
}

export interface TooltipPlacement {
  left: number;
  anchorY: number;
  maxWidth: number;
  placement: 'top' | 'bottom';
}

export function readTooltipAnchorRect(el: HTMLElement): TooltipAnchorRect {
  const r = el.getBoundingClientRect();
  return { left: r.left, top: r.top, bottom: r.bottom, width: r.width, height: r.height };
}

/**
 * Computes viewport-clamped fixed coordinates for CleanTooltip so it rises above
 * its trigger by default, flips below only when near the top viewport edge, and
 * never overflows horizontally at 360px.
 */
export function computeTooltipPosition(
  anchor: TooltipAnchorRect,
  size: TooltipSize,
  viewport: TooltipViewport,
  opts: TooltipPositionOptions = {}
): TooltipPlacement {
  const margin = opts.margin ?? 10;
  const gap = opts.gap ?? 10;
  const preferredMaxWidth = opts.preferredMaxWidth ?? 260;
  const maxWidth = Math.max(120, Math.min(preferredMaxWidth, viewport.width - margin * 2));
  const effectiveWidth = Math.min(Math.max(size.width, 0), maxWidth);

  const centerX = anchor.left + anchor.width / 2;
  const rawLeft = centerX - effectiveWidth / 2;
  const maxLeft = Math.max(margin, viewport.width - effectiveWidth - margin);
  const left = Math.round(Math.max(margin, Math.min(maxLeft, rawLeft)));

  const neededAbove = Math.max(opts.minTopClearance ?? 88, size.height + gap + margin);
  const spaceAbove = anchor.top;
  const spaceBelow = Math.max(0, viewport.height - anchor.bottom);
  const placeBelow = spaceAbove < neededAbove && spaceBelow > spaceAbove;

  const placement: 'top' | 'bottom' = placeBelow ? 'bottom' : 'top';
  const anchorY = Math.round(placeBelow ? anchor.bottom + gap : Math.max(margin, anchor.top - gap));

  return { left, anchorY, maxWidth, placement };
}

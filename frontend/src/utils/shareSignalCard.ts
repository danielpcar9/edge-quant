import type { ActiveSignal, Sport } from '../types';
import {
  buildL10Series,
  buildSignalSummaryContext,
  buildTopFiveProofLines,
  computeProbabilityBridgeMetrics,
  extractBookQuotes,
  formatAxisMarker,
  formatCondensedPickHeadline,
  formatEdgeValue,
  formatGapPp,
  formatMarketLine,
  formatOdds,
  type BookQuote,
  type MarketNarrative,
  type SignalSummaryContext,
  displayBookName,
} from './signalSummary';
import { fetchStaticGameHistory } from './staticFallback';
import { getTeamBranding } from './teamLogos';
import type { ThemeMode } from './theme';
import { formatGameSchedule } from './timeFormat';

export type ShareCardOutcome = 'shared' | 'copied' | 'downloaded' | 'cancelled';
export type ShareCardMode = 'card' | 'full';

export interface ShareCardOptions {
  mode?: ShareCardMode;
  rank?: number;
}

const FULL_WIDTH = 560;
const COMPACT_CARD_WIDTH = 480;
const SCALE = 2;
const OUTER_PAD = 18;
const INNER_PAD = 22;
const DISPLAY_FONT = '"Space Grotesk", system-ui, -apple-system, sans-serif';
const CONDENSED_FONT = '"Barlow Condensed", "Space Grotesk", system-ui, -apple-system, sans-serif';
const MONO_FONT = '"JetBrains Mono", ui-monospace, SFMono-Regular, monospace';
const SITE_LABEL = 'edge-quant.eldanypalomo.workers.dev';

interface ToneStyle {
  bg: string;
  border: string;
  text: string;
}

interface CardPalette {
  mode: ThemeMode;
  backdrop: string;
  dotGrid: string;
  limeMist: string;
  violetMist: string;
  cardBg: string;
  cardBorder: string;
  cardBorderTier1: string;
  cardShadow: string | null;
  topAccentMid: string;
  subSurface: string;
  subSurfaceBorder: string;
  divider: string;
  brandBoxBg: string;
  brandBoxBorder: string;
  brandAccent: string;
  textPrimary: string;
  textSecondary: string;
  textMuted: string;
  textFaint: string;
  metaBg: string;
  metaBorder: string;
  limeSolidBg: string;
  limeSolidBorder: string;
  limeSolidText: string;
  limeText: string;
  limeSolid: string;
  limeGapBar: string;
  limeRing: string;
  limeTint: ToneStyle;
  teal: ToneStyle;
  tealSolid: string;
  tealGapBar: string;
  tealRing: string;
  amber: ToneStyle;
  rose: ToneStyle;
  roseSolid: string;
  roseGapBar: string;
  roseRing: string;
  sky: ToneStyle;
  violet: ToneStyle;
  purple: ToneStyle;
  purpleSolid: string;
  neutral: ToneStyle;
  neutralChipBg: string;
  neutralChipBorder: string;
  axisTrack: string;
  axisOpenBg: string;
  axisOpenBorder: string;
  axisCurrBg: string;
  axisDotOutline: string;
  axisNeutralDot: string;
  pillarOffDot: string;
  logoShadow: string;
  logoShadowDark: string;
}

const DARK_PALETTE: CardPalette = {
  mode: 'dark',
  backdrop: '#080C18',
  dotGrid: 'rgba(148, 163, 184, 0.06)',
  limeMist: 'rgba(200, 241, 53, 0.11)',
  violetMist: 'rgba(59, 130, 246, 0.12)',
  cardBg: 'rgba(16, 25, 46, 0.96)',
  cardBorder: 'rgba(148, 163, 184, 0.16)',
  cardBorderTier1: 'rgba(200, 241, 53, 0.40)',
  cardShadow: null,
  topAccentMid: 'rgba(200, 241, 53, 0.85)',
  subSurface: 'rgba(11, 18, 36, 0.74)',
  subSurfaceBorder: 'rgba(148, 163, 184, 0.14)',
  divider: 'rgba(148, 163, 184, 0.12)',
  brandBoxBg: 'rgba(200, 241, 53, 0.12)',
  brandBoxBorder: 'rgba(200, 241, 53, 0.40)',
  brandAccent: '#C8F135',
  textPrimary: '#F8FAFC',
  textSecondary: '#CBD5E1',
  textMuted: '#8B9BB8',
  textFaint: '#64748B',
  metaBg: 'rgba(148, 163, 184, 0.06)',
  metaBorder: 'rgba(148, 163, 184, 0.15)',
  limeSolidBg: '#C8F135',
  limeSolidBorder: '#C8F135',
  limeSolidText: '#080C18',
  limeText: '#C8F135',
  limeSolid: '#C8F135',
  limeGapBar: 'rgba(200, 241, 53, 0.72)',
  limeRing: 'rgba(200, 241, 53, 0.34)',
  limeTint: {
    bg: 'rgba(200, 241, 53, 0.14)',
    border: 'rgba(200, 241, 53, 0.50)',
    text: '#C8F135',
  },
  teal: {
    bg: 'rgba(20, 184, 166, 0.15)',
    border: 'rgba(45, 212, 191, 0.45)',
    text: '#5EEAD4',
  },
  tealSolid: '#2DD4BF',
  tealGapBar: 'rgba(45, 212, 191, 0.60)',
  tealRing: 'rgba(45, 212, 191, 0.35)',
  amber: {
    bg: 'rgba(251, 191, 36, 0.14)',
    border: 'rgba(252, 211, 77, 0.45)',
    text: '#FDE68A',
  },
  rose: {
    bg: 'rgba(244, 63, 94, 0.12)',
    border: 'rgba(251, 113, 133, 0.40)',
    text: '#FECDD3',
  },
  roseSolid: '#FB7185',
  roseGapBar: 'rgba(251, 113, 133, 0.55)',
  roseRing: 'rgba(251, 113, 133, 0.35)',
  sky: {
    bg: 'rgba(14, 165, 233, 0.14)',
    border: 'rgba(56, 189, 248, 0.45)',
    text: '#7DD3FC',
  },
  violet: {
    bg: 'rgba(139, 92, 246, 0.18)',
    border: 'rgba(139, 92, 246, 0.45)',
    text: '#DDD6FE',
  },
  purple: {
    bg: 'rgba(139, 92, 246, 0.20)',
    border: 'rgba(139, 92, 246, 0.50)',
    text: '#C4B5FD',
  },
  purpleSolid: '#A78BFA',
  neutral: {
    bg: 'rgba(255, 255, 255, 0.05)',
    border: 'rgba(255, 255, 255, 0.14)',
    text: '#D1D5DB',
  },
  neutralChipBg: 'transparent',
  neutralChipBorder: 'rgba(255, 255, 255, 0.10)',
  axisTrack: 'rgba(148, 163, 184, 0.16)',
  axisOpenBg: '#080C18',
  axisOpenBorder: '#8B9BB8',
  axisCurrBg: '#F8FAFC',
  axisDotOutline: '#080C18',
  axisNeutralDot: '#CBD5E1',
  pillarOffDot: 'rgba(148, 163, 184, 0.28)',
  logoShadow: 'rgba(0, 0, 0, 0.42)',
  logoShadowDark: 'rgba(255, 255, 255, 0.35)',
};

const LIGHT_PALETTE: CardPalette = {
  mode: 'light',
  backdrop: '#F1F5F9',
  dotGrid: 'rgba(15, 23, 42, 0.065)',
  limeMist: 'rgba(132, 204, 22, 0.13)',
  violetMist: 'rgba(124, 58, 237, 0.08)',
  cardBg: '#FFFFFF',
  cardBorder: 'rgba(15, 23, 42, 0.11)',
  cardBorderTier1: 'rgba(77, 124, 15, 0.42)',
  cardShadow: 'rgba(15, 23, 42, 0.08)',
  topAccentMid: 'rgba(101, 163, 13, 0.85)',
  subSurface: '#F8FAFC',
  subSurfaceBorder: 'rgba(15, 23, 42, 0.10)',
  divider: 'rgba(15, 23, 42, 0.10)',
  brandBoxBg: 'rgba(132, 204, 22, 0.16)',
  brandBoxBorder: 'rgba(77, 124, 15, 0.45)',
  brandAccent: '#3F6212',
  textPrimary: '#0F172A',
  textSecondary: '#334155',
  textMuted: '#475569',
  textFaint: '#64748B',
  metaBg: '#F8FAFC',
  metaBorder: 'rgba(15, 23, 42, 0.13)',
  limeSolidBg: '#C8F135',
  limeSolidBorder: 'rgba(63, 98, 18, 0.42)',
  limeSolidText: '#080C18',
  limeText: '#3F6212',
  limeSolid: '#65A30D',
  limeGapBar: 'rgba(132, 204, 22, 0.72)',
  limeRing: 'rgba(77, 124, 15, 0.30)',
  limeTint: {
    bg: 'rgba(132, 204, 22, 0.16)',
    border: 'rgba(77, 124, 15, 0.45)',
    text: '#3F6212',
  },
  teal: {
    bg: 'rgba(13, 148, 136, 0.11)',
    border: 'rgba(13, 148, 136, 0.42)',
    text: '#0F766E',
  },
  tealSolid: '#0D9488',
  tealGapBar: 'rgba(13, 148, 136, 0.52)',
  tealRing: 'rgba(13, 148, 136, 0.30)',
  amber: {
    bg: 'rgba(217, 119, 6, 0.12)',
    border: 'rgba(217, 119, 6, 0.45)',
    text: '#92400E',
  },
  rose: {
    bg: 'rgba(225, 29, 72, 0.10)',
    border: 'rgba(225, 29, 72, 0.40)',
    text: '#BE123C',
  },
  roseSolid: '#E11D48',
  roseGapBar: 'rgba(225, 29, 72, 0.48)',
  roseRing: 'rgba(225, 29, 72, 0.28)',
  sky: {
    bg: 'rgba(2, 132, 199, 0.11)',
    border: 'rgba(2, 132, 199, 0.42)',
    text: '#0369A1',
  },
  violet: {
    bg: 'rgba(124, 58, 237, 0.11)',
    border: 'rgba(124, 58, 237, 0.42)',
    text: '#6D28D9',
  },
  purple: {
    bg: 'rgba(124, 58, 237, 0.11)',
    border: 'rgba(124, 58, 237, 0.42)',
    text: '#6D28D9',
  },
  purpleSolid: '#7C3AED',
  neutral: {
    bg: 'rgba(15, 23, 42, 0.045)',
    border: 'rgba(15, 23, 42, 0.15)',
    text: '#334155',
  },
  neutralChipBg: '#FFFFFF',
  neutralChipBorder: 'rgba(15, 23, 42, 0.14)',
  axisTrack: 'rgba(15, 23, 42, 0.11)',
  axisOpenBg: '#FFFFFF',
  axisOpenBorder: '#64748B',
  axisCurrBg: '#0F172A',
  axisDotOutline: '#FFFFFF',
  axisNeutralDot: '#475569',
  pillarOffDot: 'rgba(15, 23, 42, 0.20)',
  logoShadow: 'rgba(15, 23, 42, 0.16)',
  logoShadowDark: 'rgba(15, 23, 42, 0.22)',
};

function getActiveTheme(): ThemeMode {
  if (typeof document === 'undefined') return 'dark';
  return document.documentElement.dataset.theme === 'light' ? 'light' : 'dark';
}

function formatCommenceTime(iso: string): string {
  return formatGameSchedule(iso, Date.now()).fullLabel;
}

function formatStakeUnits(units: number): string {
  return units % 1 === 0 ? `${units.toFixed(1)}u` : `${units}u`;
}

function slugify(value: string): string {
  return value
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
}

function roundRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
) {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

function fillStrokeRounded(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
  fill: string | CanvasGradient,
  stroke?: string,
  lineWidth = 1
) {
  roundRectPath(ctx, x, y, w, h, r);
  ctx.fillStyle = fill;
  ctx.fill();
  if (stroke && stroke !== 'transparent') {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lineWidth;
    ctx.stroke();
  }
}

function truncateText(
  ctx: CanvasRenderingContext2D,
  text: string,
  maxWidth: number
): string {
  if (ctx.measureText(text).width <= maxWidth) return text;
  const ellipsis = '…';
  let trimmed = text;
  while (trimmed.length > 1 && ctx.measureText(trimmed + ellipsis).width > maxWidth) {
    trimmed = trimmed.slice(0, -1);
  }
  return trimmed + ellipsis;
}

function wrapLines(
  ctx: CanvasRenderingContext2D,
  text: string,
  maxWidth: number,
  maxLines = 4
): string[] {
  const words = text.trim().split(/\s+/);
  const lines: string[] = [];
  let current = '';

  for (let i = 0; i < words.length; i += 1) {
    const word = words[i];
    const candidate = current ? `${current} ${word}` : word;
    if (ctx.measureText(candidate).width <= maxWidth) {
      current = candidate;
    } else if (lines.length === maxLines - 1) {
      const rest = current ? `${current} ${words.slice(i).join(' ')}` : words.slice(i).join(' ');
      lines.push(truncateText(ctx, rest, maxWidth));
      return lines;
    } else {
      if (current) lines.push(current);
      current = word;
    }
  }
  if (current) {
    lines.push(truncateText(ctx, current, maxWidth));
  }
  return lines;
}

const logoImageCache = new Map<string, HTMLImageElement | null>();

async function fetchCorsImage(url: string, timeoutMs = 1500): Promise<HTMLImageElement | null> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const resp = await fetch(url, { mode: 'cors', signal: controller.signal });
    if (!resp.ok) return null;
    const blob = await resp.blob();
    const objUrl = URL.createObjectURL(blob);
    try {
      const img = await new Promise<HTMLImageElement | null>((resolve) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = () => resolve(null);
        el.src = objUrl;
      });
      return img;
    } finally {
      URL.revokeObjectURL(objUrl);
    }
  } catch {
    return null;
  } finally {
    window.clearTimeout(timer);
  }
}

async function loadTeamLogoImage(
  sport: Sport,
  team: string,
  theme: ThemeMode
): Promise<HTMLImageElement | null> {
  const cacheKey = `${sport}:${team}:${theme}`;
  if (logoImageCache.has(cacheKey)) {
    return logoImageCache.get(cacheKey) ?? null;
  }
  const branding = getTeamBranding(sport, team);
  if (!branding) return null;

  // Prefer official vector SVG first, then theme-matched PNG fallback
  const candidates =
    theme === 'light'
      ? [branding.svgUrl, branding.fallbackUrl, branding.logoUrl]
      : [branding.svgUrl, branding.logoUrl, branding.fallbackUrl];

  for (const url of candidates) {
    const img = await fetchCorsImage(url);
    if (img) {
      logoImageCache.set(cacheKey, img);
      return img;
    }
  }
  return null;
}

function drawTeamLogo(
  ctx: CanvasRenderingContext2D,
  sport: Sport,
  team: string,
  img: HTMLImageElement | null | undefined,
  x: number,
  y: number,
  size: number,
  pal: CardPalette
) {
  const branding = getTeamBranding(sport, team);

  if (img && img.naturalWidth > 0 && img.naturalHeight > 0) {
    const ratio = Math.min(size / img.naturalWidth, size / img.naturalHeight);
    const w = img.naturalWidth * ratio;
    const h = img.naturalHeight * ratio;
    ctx.save();
    ctx.shadowColor = branding?.darkEmblem ? pal.logoShadowDark : pal.logoShadow;
    ctx.shadowBlur = branding?.darkEmblem && pal.mode === 'dark' ? 3 : 4;
    ctx.shadowOffsetY = 1;
    ctx.drawImage(img, x + (size - w) / 2, y + (size - h) / 2, w, h);
    ctx.restore();
    return;
  }

  // Vector team monogram fallback
  const accent = branding?.color ?? '#6B7280';
  const abbr = branding?.abbr ?? team.slice(0, 3).toUpperCase();
  ctx.save();
  ctx.beginPath();
  ctx.arc(x + size / 2, y + size / 2, size / 2 - 0.5, 0, Math.PI * 2);
  ctx.fillStyle = `${accent}2A`;
  ctx.fill();
  ctx.strokeStyle = `${accent}AA`;
  ctx.lineWidth = 1.25;
  ctx.stroke();
  ctx.font = `700 ${Math.max(8, Math.round(size * 0.34))}px ${MONO_FONT}`;
  ctx.fillStyle = pal.textPrimary;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(abbr.slice(0, 3), x + size / 2, y + size / 2 + 0.5);
  ctx.restore();
}

function toneForMarket(tone: MarketNarrative['tone'], pal: CardPalette): ToneStyle {
  if (tone === 'purple') return pal.purple;
  if (tone === 'teal') return pal.teal;
  if (tone === 'rose') return pal.rose;
  if (tone === 'amber') return pal.amber;
  return pal.neutral;
}

interface BackdropOptions {
  cardWidth: number;
  totalHeight: number;
  highlightBorder: boolean;
  teamGlow?: { awayColor: string; homeColor: string } | null;
}

function drawCardBackdropAndShell(
  ctx: CanvasRenderingContext2D,
  pal: CardPalette,
  opts: BackdropOptions
) {
  const { cardWidth, totalHeight, highlightBorder, teamGlow = null } = opts;
  const cardX = OUTER_PAD;
  const cardY = OUTER_PAD;
  const cardW = cardWidth - OUTER_PAD * 2;
  const cardH = totalHeight - OUTER_PAD * 2;

  ctx.fillStyle = pal.backdrop;
  ctx.fillRect(0, 0, cardWidth, totalHeight);

  // Subtle dot grid
  ctx.fillStyle = pal.dotGrid;
  for (let gx = 14; gx < cardWidth; gx += 24) {
    for (let gy = 14; gy < totalHeight; gy += 24) {
      ctx.beginPath();
      ctx.arc(gx, gy, 0.85, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Restrained ambient glows
  const limeGlow = ctx.createRadialGradient(80, 60, 10, 80, 60, 280);
  limeGlow.addColorStop(0, pal.limeMist);
  limeGlow.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = limeGlow;
  ctx.fillRect(0, 0, cardWidth, totalHeight);

  const violetGlow = ctx.createRadialGradient(
    cardWidth - 60,
    totalHeight * 0.45,
    10,
    cardWidth - 60,
    totalHeight * 0.45,
    260
  );
  violetGlow.addColorStop(0, pal.violetMist);
  violetGlow.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = violetGlow;
  ctx.fillRect(0, 0, cardWidth, totalHeight);

  // Elevated card shell
  ctx.save();
  if (pal.cardShadow) {
    ctx.shadowColor = pal.cardShadow;
    ctx.shadowBlur = 20;
    ctx.shadowOffsetY = 6;
  }
  fillStrokeRounded(
    ctx,
    cardX,
    cardY,
    cardW,
    cardH,
    22,
    pal.cardBg,
    highlightBorder ? pal.cardBorderTier1 : pal.cardBorder,
    1.2
  );
  ctx.restore();

  // Optional dual-team subtle corner glow inside card shell
  if (teamGlow) {
    ctx.save();
    roundRectPath(ctx, cardX + 1, cardY + 1, cardW - 2, cardH - 2, 21);
    ctx.clip();
    const awayAlpha = pal.mode === 'light' ? '14' : '24';
    const homeAlpha = pal.mode === 'light' ? '14' : '24';

    const leftTeamGlow = ctx.createRadialGradient(
      cardX + cardW * 0.08,
      cardY + 12,
      8,
      cardX + cardW * 0.08,
      cardY + 12,
      190
    );
    leftTeamGlow.addColorStop(0, `${teamGlow.awayColor}${awayAlpha}`);
    leftTeamGlow.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = leftTeamGlow;
    ctx.fillRect(cardX, cardY, cardW, 180);

    const rightTeamGlow = ctx.createRadialGradient(
      cardX + cardW * 0.92,
      cardY + 12,
      8,
      cardX + cardW * 0.92,
      cardY + 12,
      190
    );
    rightTeamGlow.addColorStop(0, `${teamGlow.homeColor}${homeAlpha}`);
    rightTeamGlow.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = rightTeamGlow;
    ctx.fillRect(cardX, cardY, cardW, 180);
    ctx.restore();
  }

  // Top accent hairline for highlighted picks
  if (highlightBorder) {
    const topGrad = ctx.createLinearGradient(cardX + 32, cardY, cardX + cardW - 32, cardY);
    topGrad.addColorStop(0, 'rgba(0, 0, 0, 0)');
    topGrad.addColorStop(0.5, pal.topAccentMid);
    topGrad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = topGrad;
    ctx.fillRect(cardX + 32, cardY, cardW - 64, 2);
  }
}

function drawBrandLockup(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  pal: CardPalette,
  compact = false
) {
  const boxSize = compact ? 24 : 28;
  const iconScale = compact ? 17 / 64 : 20 / 64;
  const iconOffset = compact ? 3.5 : 4;
  fillStrokeRounded(ctx, x, y - 1, boxSize, boxSize, compact ? 7 : 8, pal.brandBoxBg, pal.brandBoxBorder, 1);

  ctx.save();
  ctx.translate(x + iconOffset, y - 1 + iconOffset);
  ctx.scale(iconScale, iconScale);
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.beginPath();
  ctx.arc(30, 34, 20, (-5 * Math.PI) / 180, (285 * Math.PI) / 180, false);
  ctx.strokeStyle = pal.textPrimary;
  ctx.lineWidth = 5.6;
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(21, 34);
  ctx.lineTo(29.5, 42.5);
  ctx.lineTo(54, 14);
  ctx.strokeStyle = pal.brandAccent;
  ctx.lineWidth = 6.6;
  ctx.stroke();
  ctx.restore();

  const textX = x + boxSize + 8;
  const midY = y + boxSize / 2;
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  ctx.font = `700 ${compact ? 14 : 15.5}px ${DISPLAY_FONT}`;
  ctx.fillStyle = pal.textPrimary;
  const brandName = 'ODDSLOCK';
  ctx.fillText(brandName, textX, midY);
  const brandW = ctx.measureText(brandName).width;

  const sepX = textX + brandW + 7;
  ctx.strokeStyle = pal.brandBoxBorder;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(sepX, y + 2.5);
  ctx.lineTo(sepX, y + boxSize - 3.5);
  ctx.stroke();

  ctx.font = `700 ${compact ? 8 : 8.5}px ${MONO_FONT}`;
  ctx.fillStyle = pal.brandAccent;
  ctx.textAlign = 'left';
  ctx.fillText('利', sepX + 5, midY - 4.5);
  ctx.fillText('確', sepX + 5, midY + 5);
}

function drawBiColorHeadline(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  maxWidth: number,
  signal: ActiveSignal,
  pal: CardPalette,
  baseFontSize: number
): number {
  const headline = formatCondensedPickHeadline(signal);
  const fullText = `${headline.accent} ${headline.suffix}`;
  const isPick = signal.verdict === 'PICK';
  const isSkip = signal.verdict === 'SKIP';

  let fontSize = baseFontSize;
  ctx.font = `800 ${fontSize}px ${CONDENSED_FONT}`;
  while (fontSize > 21 && ctx.measureText(fullText).width > maxWidth) {
    fontSize -= 1;
    ctx.font = `800 ${fontSize}px ${CONDENSED_FONT}`;
  }

  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';

  const accentText = headline.accent;
  const accentColor = isSkip ? pal.textMuted : isPick ? pal.limeText : pal.teal.text;
  const suffixColor = isSkip ? pal.textMuted : pal.textPrimary;

  const accentW = ctx.measureText(accentText).width;
  if (accentW >= maxWidth) {
    ctx.fillStyle = accentColor;
    ctx.fillText(truncateText(ctx, accentText, maxWidth), x, y);
    return Math.ceil(fontSize * 1.02);
  }

  ctx.fillStyle = accentColor;
  ctx.fillText(accentText, x, y);

  const spaceW = ctx.measureText(' ').width;
  const suffixX = x + accentW + spaceW;
  const remainingW = Math.max(24, maxWidth - accentW - spaceW);
  ctx.fillStyle = suffixColor;
  ctx.fillText(truncateText(ctx, headline.suffix, remainingW), suffixX, y);

  return Math.ceil(fontSize * 1.02);
}

function drawThreeMarkerAxis(
  ctx: CanvasRenderingContext2D,
  axX: number,
  axW: number,
  trackY: number,
  legY: number,
  signal: ActiveSignal,
  summary: SignalSummaryContext,
  pal: CardPalette,
  accentLime: boolean
) {
  const { isMoneyline, isTotals, isSkip, edgeUnit, axisValues } = summary;
  const isNhlPuckLineAxis = axisValues.isProbAxis && !isMoneyline && signal.sport === 'NHL';
  const isPos = signal.stat_edge > 0.05 && !isSkip;
  const isNeg = signal.stat_edge < -0.05 && !isSkip;

  const vals = [axisValues.openingVal, axisValues.currentVal, axisValues.modelVal];
  const rawMin = Math.min(...vals);
  const rawMax = Math.max(...vals);
  const minSpan = axisValues.isProbAxis ? 8.0 : edgeUnit === 'goals' ? 1.0 : 2.0;
  const rawSpan = Math.max(minSpan, rawMax - rawMin);
  const pad = rawSpan * 0.16;
  const minVal = rawMin - pad;
  const maxVal = rawMax + pad;
  const totalSpan = Math.max(0.1, maxVal - minVal);
  const toPct = (v: number) => Math.min(0.96, Math.max(0.04, (v - minVal) / totalSpan));

  const openX = axX + toPct(axisValues.openingVal) * axW;
  const currX = axX + toPct(axisValues.currentVal) * axW;
  const modelX = axX + toPct(axisValues.modelVal) * axW;
  const gapLeftX = Math.min(currX, modelX);
  const gapW = Math.max(6, Math.abs(modelX - currX));
  const gapCenterX = Math.min(
    axX + axW * 0.85,
    Math.max(axX + axW * 0.15, gapLeftX + gapW / 2)
  );

  const posTextColor = accentLime ? pal.limeText : pal.teal.text;
  const posSolidColor = accentLime ? pal.limeSolid : pal.tealSolid;
  const posRingColor = accentLime ? pal.limeRing : pal.tealRing;
  const posGapColor = accentLime ? pal.limeGapBar : pal.tealGapBar;

  // Floating gap label
  ctx.font = `700 10.5px ${MONO_FONT}`;
  ctx.fillStyle = isPos ? posTextColor : isNeg ? pal.rose.text : pal.textSecondary;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'bottom';
  const calloutStr = axisValues.isProbAxis
    ? `${signal.stat_edge >= 0 ? '+' : '−'}${Math.abs(signal.stat_edge).toFixed(1)}%`
    : `${signal.stat_edge >= 0 ? '+' : '−'}${Math.abs(signal.stat_edge).toFixed(edgeUnit === 'goals' ? 2 : 1)}`;
  ctx.fillText(calloutStr, gapCenterX, trackY - 5);

  const trackH = 7;
  fillStrokeRounded(ctx, axX, trackY, axW, trackH, 3.5, pal.axisTrack);
  fillStrokeRounded(
    ctx,
    gapLeftX,
    trackY,
    gapW,
    trackH,
    3.5,
    isPos ? posGapColor : isNeg ? pal.roseGapBar : pal.pillarOffDot
  );

  const midY = trackY + trackH / 2;

  // Marker 1: Apertura (hollow ring)
  ctx.beginPath();
  ctx.arc(openX, midY, 5.5, 0, Math.PI * 2);
  ctx.fillStyle = pal.axisOpenBg;
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = pal.axisOpenBorder;
  ctx.stroke();

  // Marker 2: Momio actual (solid contrast dot)
  ctx.beginPath();
  ctx.arc(currX, midY, 6.2, 0, Math.PI * 2);
  ctx.fillStyle = pal.axisCurrBg;
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = pal.axisDotOutline;
  ctx.stroke();

  // Marker 3: Modelo (ringed accent dot)
  const modelDotColor = isPos ? posSolidColor : isNeg ? pal.roseSolid : pal.axisNeutralDot;
  const modelRingColor = isPos ? posRingColor : isNeg ? pal.roseRing : pal.pillarOffDot;
  ctx.beginPath();
  ctx.arc(modelX, midY, 9, 0, Math.PI * 2);
  ctx.fillStyle = modelRingColor;
  ctx.fill();
  ctx.beginPath();
  ctx.arc(modelX, midY, 6.2, 0, Math.PI * 2);
  ctx.fillStyle = modelDotColor;
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = pal.axisDotOutline;
  ctx.stroke();

  // 3-column legend underneath
  const openDisp = formatAxisMarker({
    val: axisValues.openingVal,
    isProbAxis: axisValues.isProbAxis,
    isTotals,
    handicapLine: isNhlPuckLineAxis ? signal.side_market_line : null,
    explicitOdds: signal.side_opening_odds ?? null,
  });
  const currDisp = formatAxisMarker({
    val: axisValues.currentVal,
    isProbAxis: axisValues.isProbAxis,
    isTotals,
    handicapLine: isNhlPuckLineAxis ? signal.side_market_line : null,
    explicitOdds: signal.side_odds,
  });
  const modelDisp = formatAxisMarker({
    val: axisValues.modelVal,
    isProbAxis: axisValues.isProbAxis,
    isTotals,
    handicapLine: isNhlPuckLineAxis ? signal.side_market_line : null,
  });

  // Col 1: Apertura
  ctx.beginPath();
  ctx.arc(axX + 4, legY + 5, 3.5, 0, Math.PI * 2);
  ctx.fillStyle = pal.axisOpenBg;
  ctx.fill();
  ctx.lineWidth = 1.4;
  ctx.strokeStyle = pal.axisOpenBorder;
  ctx.stroke();
  ctx.font = `500 10px ${MONO_FONT}`;
  ctx.fillStyle = pal.textMuted;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  ctx.fillText('Apertura', axX + 12, legY);
  ctx.font = `600 11.5px ${MONO_FONT}`;
  ctx.fillStyle = pal.textSecondary;
  ctx.fillText(openDisp.primary, axX, legY + 15);
  if (openDisp.secondary) {
    ctx.font = `400 10px ${MONO_FONT}`;
    ctx.fillStyle = pal.textMuted;
    ctx.fillText(openDisp.secondary, axX, legY + 30);
  }

  // Col 2: Momio actual
  const col2X = axX + axW * 0.34;
  ctx.beginPath();
  ctx.arc(col2X + 4, legY + 5, 3.5, 0, Math.PI * 2);
  ctx.fillStyle = pal.axisCurrBg;
  ctx.fill();
  ctx.font = `500 10px ${MONO_FONT}`;
  ctx.fillStyle = pal.textMuted;
  ctx.fillText('Momio actual', col2X + 12, legY);
  ctx.font = `600 11.5px ${MONO_FONT}`;
  ctx.fillStyle = pal.textPrimary;
  ctx.fillText(currDisp.primary, col2X, legY + 15);
  const currValW = ctx.measureText(currDisp.primary).width;
  if (currDisp.secondary) {
    ctx.font = `400 10px ${MONO_FONT}`;
    ctx.fillStyle = pal.textMuted;
    ctx.fillText(
      truncateText(ctx, `${currDisp.secondary} (${displayBookName(signal.bookmaker)})`, axW * 0.38),
      col2X,
      legY + 30
    );
  } else {
    ctx.font = `400 10px ${MONO_FONT}`;
    ctx.fillStyle = pal.textMuted;
    ctx.fillText(
      truncateText(ctx, ` (${displayBookName(signal.bookmaker)})`, Math.max(30, axW * 0.36 - currValW)),
      col2X + currValW,
      legY + 16
    );
  }

  // Col 3: Modelo (right-aligned)
  const rightEdge = axX + axW;
  ctx.font = `500 10px ${MONO_FONT}`;
  const modeloLblW = ctx.measureText('Modelo').width;
  ctx.beginPath();
  ctx.arc(rightEdge - modeloLblW - 8, legY + 5, 3.5, 0, Math.PI * 2);
  ctx.fillStyle = modelDotColor;
  ctx.fill();
  ctx.fillStyle = pal.textMuted;
  ctx.textAlign = 'right';
  ctx.fillText('Modelo', rightEdge, legY);
  ctx.font = `700 11.5px ${MONO_FONT}`;
  ctx.fillStyle = isPos ? posTextColor : isNeg ? pal.rose.text : pal.textPrimary;
  ctx.fillText(modelDisp.primary, rightEdge, legY + 15);
  if (modelDisp.secondary) {
    ctx.font = `400 10px ${MONO_FONT}`;
    ctx.fillStyle = pal.textMuted;
    ctx.fillText(modelDisp.secondary, rightEdge, legY + 30);
  }
}

function drawFooterWatermark(
  ctx: CanvasRenderingContext2D,
  contentX: number,
  contentW: number,
  y: number,
  pal: CardPalette
) {
  ctx.strokeStyle = pal.divider;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(contentX, y + 2);
  ctx.lineTo(contentX + contentW, y + 2);
  ctx.stroke();

  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  ctx.font = `700 11px ${MONO_FONT}`;
  ctx.fillStyle = pal.brandAccent;
  ctx.fillText('ODDSLOCK · 利確', contentX, y + 20);

  ctx.textAlign = 'right';
  ctx.font = `500 10.5px ${MONO_FONT}`;
  ctx.fillStyle = pal.textMuted;
  ctx.fillText(SITE_LABEL, contentX + contentW, y + 20);
}

function drawTopFiveCardLayout(
  ctx: CanvasRenderingContext2D,
  signal: ActiveSignal,
  logos: Map<string, HTMLImageElement | null>,
  bestBook: BookQuote | null,
  pal: CardPalette,
  dryRun: boolean,
  rank?: number,
  totalHeight = 620
): number {
  const summary = buildSignalSummaryContext(signal);
  const { isMoneyline, isTotals, isSkip, edgeUnit, axisValues } = summary;
  const formatLine = (val: number) => formatMarketLine(val, isTotals, isMoneyline);
  const isPick = signal.verdict === 'PICK';
  const headline = formatCondensedPickHeadline(signal);
  const sched = formatGameSchedule(signal.commence_time, Date.now());

  const cardX = OUTER_PAD;
  const cardY = OUTER_PAD;
  const cardW = COMPACT_CARD_WIDTH - OUTER_PAD * 2;
  const contentX = cardX + INNER_PAD;
  const contentW = cardW - INNER_PAD * 2;

  if (!dryRun) {
    const awayColor = getTeamBranding(signal.sport, signal.away_team)?.color ?? '#38BDF8';
    const homeColor = getTeamBranding(signal.sport, signal.home_team)?.color ?? '#C8F135';
    drawCardBackdropAndShell(ctx, pal, {
      cardWidth: COMPACT_CARD_WIDTH,
      totalHeight,
      highlightBorder: isPick,
      teamGlow: isPick || rank === 1 ? { awayColor, homeColor } : null,
    });
  }

  let y = cardY + INNER_PAD;

  // --- 1. Compact Top Brand + Rank Bar ---
  if (!dryRun) {
    drawBrandLockup(ctx, contentX, y, pal, true);
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    if (rank !== undefined && rank >= 1) {
      ctx.font = `800 22px ${CONDENSED_FONT}`;
      ctx.fillStyle = pal.textMuted;
      ctx.fillText(`${rank}`, contentX + contentW, y + 12);
    } else {
      ctx.font = `700 10px ${MONO_FONT}`;
      ctx.fillStyle = pal.textMuted;
      ctx.fillText('SEÑAL ACTIVA', contentX + contentW, y + 12);
    }
  }
  y += 34;

  // --- 2. Matchup Row: Logo(s) + Verdict/Market/Day Pills + Matchup & Schedule ---
  const matchupRowH = 44;
  if (!dryRun) {
    let lx = contentX;
    if (!isTotals) {
      drawTeamLogo(ctx, signal.sport, signal.recommended_team, logos.get(signal.recommended_team), lx, y + 3, 38, pal);
      lx += 48;
    } else {
      drawTeamLogo(ctx, signal.sport, signal.away_team, logos.get(signal.away_team), lx, y + 9, 24, pal);
      ctx.font = `600 10px ${MONO_FONT}`;
      ctx.fillStyle = pal.textMuted;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('@', lx + 30, y + 21);
      drawTeamLogo(ctx, signal.sport, signal.home_team, logos.get(signal.home_team), lx + 36, y + 9, 24, pal);
      lx += 68;
    }

    const verdictSpec = isPick
      ? {
          text: rank === 1 ? 'Pick destacado' : 'Pick',
          bg: pal.limeSolidBg,
          border: pal.limeSolidBorder,
          color: pal.limeSolidText,
        }
      : signal.verdict === 'MAYBE'
        ? { text: 'Valor', bg: pal.amber.bg, border: pal.amber.border, color: pal.amber.text }
        : { text: 'Skip', bg: pal.neutral.bg, border: pal.neutral.border, color: pal.neutral.text };

    let bx = lx;
    ctx.font = `700 10.5px ${MONO_FONT}`;
    const vW = ctx.measureText(verdictSpec.text).width + 16;
    fillStrokeRounded(ctx, bx, y + 1, vW, 20, 10, verdictSpec.bg, verdictSpec.border, 1);
    ctx.fillStyle = verdictSpec.color;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(verdictSpec.text, bx + vW / 2, y + 11.5);
    bx += vW + 6;

    const mktPillText = `${signal.sport} · ${headline.marketBadge}`;
    ctx.font = `600 10px ${MONO_FONT}`;
    const mW = ctx.measureText(mktPillText).width + 14;
    fillStrokeRounded(ctx, bx, y + 1, mW, 20, 10, pal.metaBg, pal.metaBorder, 1);
    ctx.fillStyle = pal.textSecondary;
    ctx.fillText(mktPillText, bx + mW / 2, y + 11.5);
    bx += mW + 6;

    if (sched.relativeDay !== 'today') {
      const dayTone = sched.relativeDay === 'tomorrow' ? pal.violet : pal.neutral;
      ctx.font = `600 10px ${MONO_FONT}`;
      const dW = ctx.measureText(sched.dayTag).width + 14;
      if (bx + dW <= contentX + contentW) {
        fillStrokeRounded(ctx, bx, y + 1, dW, 20, 10, dayTone.bg, dayTone.border, 1);
        ctx.fillStyle = dayTone.text;
        ctx.fillText(sched.dayTag, bx + dW / 2, y + 11.5);
      }
    }

    // Matchup + time line underneath
    const infoMaxW = contentX + contentW - lx;
    const prefixStr = `${signal.away_team} @ ${signal.home_team} · `;
    ctx.font = `500 11px ${MONO_FONT}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    const schedW = ctx.measureText(sched.fullLabel).width;
    const maxPrefixW = Math.max(60, infoMaxW - schedW);
    const trimmedPrefix =
      ctx.measureText(prefixStr).width <= maxPrefixW
        ? prefixStr
        : truncateText(ctx, `${signal.away_team} @ ${signal.home_team}`, Math.max(50, maxPrefixW - 14)) + ' · ';
    const drawnPrefixW = ctx.measureText(trimmedPrefix).width;
    ctx.fillStyle = pal.textMuted;
    ctx.fillText(trimmedPrefix, lx, y + 33);
    ctx.fillStyle = sched.isLive ? pal.amber.text : pal.textMuted;
    ctx.fillText(sched.fullLabel, lx + drawnPrefixW, y + 33);
  }
  y += matchupRowH + 10;

  // --- 3. Large Condensed Bi-Color Headline ---
  const headlineH = dryRun ? 37 : drawBiColorHeadline(ctx, contentX, y, contentW, signal, pal, 36);
  y += headlineH + 12;

  // --- 4. Inner Navy Projection Box (Compact 3-Marker Axis + Prob. modelo / Implícita) ---
  const axisBoxH = axisValues.isProbAxis ? 118 : 104;
  if (!dryRun) {
    fillStrokeRounded(ctx, contentX, y, contentW, axisBoxH, 14, pal.subSurface, pal.subSurfaceBorder, 1);
    const axX = contentX + 14;
    const axW = contentW - 28;

    drawThreeMarkerAxis(ctx, axX, axW, y + 22, y + 40, signal, summary, pal, isPick);

    const footerLineY = axisValues.isProbAxis ? y + 88 : y + 74;
    ctx.strokeStyle = pal.divider;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(axX, footerLineY);
    ctx.lineTo(axX + axW, footerLineY);
    ctx.stroke();

    const rowCenterY = footerLineY + 15;
    const bridge = computeProbabilityBridgeMetrics({
      modelProbPct: signal.cover_prob_pct,
      impliedProbPct: signal.implied_prob_pct,
      pushProbPct: signal.push_prob_pct,
      sideOdds: signal.side_odds,
    });
    const gapText =
      Math.abs(bridge.gapPp) < 0.05
        ? '0.0% vs momio'
        : `${formatGapPp(bridge.gapPp)} vs momio`;

    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.font = `700 10.5px ${MONO_FONT}`;
    ctx.fillStyle = pal.textPrimary;
    const modVal = `${signal.cover_prob_pct.toFixed(1)}%`;
    ctx.fillText(modVal, axX, rowCenterY);
    const modValW = ctx.measureText(modVal).width;

    ctx.font = `500 10.5px ${MONO_FONT}`;
    ctx.fillStyle = pal.textMuted;
    ctx.fillText(` vs ${bridge.equilibriumProbPct.toFixed(1)}%`, axX + modValW, rowCenterY);

    ctx.font = `700 10px ${MONO_FONT}`;
    const pillPadX = 8;
    const pillW = ctx.measureText(gapText).width + pillPadX * 2;
    const pillH = 18;
    const pillX = axX + axW - pillW;
    const pillY = rowCenterY - pillH / 2;
    const pillTone = bridge.isNoValue ? pal.rose : pal.limeTint;
    fillStrokeRounded(ctx, pillX, pillY, pillW, pillH, 9, pillTone.bg, pillTone.border, 1);
    ctx.textAlign = 'center';
    ctx.fillStyle = pillTone.text;
    ctx.fillText(gapText, pillX + pillW / 2, rowCenterY + 0.5);
  }
  y += axisBoxH + 12;

  // --- 5. Two Proof Lines + Compact L10 Bars (synced with Top 5 card) ---
  const proofLines = buildTopFiveProofLines(signal);
  ctx.font = `500 11.5px ${DISPLAY_FONT}`;
  for (const proof of proofLines) {
    const pLines = wrapLines(ctx, proof.text, contentW - 14, 2);
    if (!dryRun) {
      const dotCol =
        proof.kind === 'model'
          ? isPick
            ? pal.limeSolid
            : pal.tealSolid
          : proof.kind === 'market'
            ? pal.purpleSolid
            : pal.tealSolid;
      ctx.beginPath();
      ctx.arc(contentX + 4, y + 7, 2.8, 0, Math.PI * 2);
      ctx.fillStyle = dotCol;
      ctx.fill();

      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillStyle = pal.textSecondary;
      pLines.forEach((line, lIdx) => {
        ctx.fillText(line, contentX + 14, y + lIdx * 15);
      });
    }
    y += pLines.length * 15 + 5;
  }

  const l10 = buildL10Series(signal);
  if (l10 && l10.bars.length >= 3) {
    const l10BoxH = 62;
    if (!dryRun) {
      fillStrokeRounded(ctx, contentX, y, contentW, l10BoxH, 12, pal.subSurface, pal.subSurfaceBorder, 1);
      const padL10X = contentX + 12;
      const padL10W = contentW - 24;

      ctx.font = `600 10px ${DISPLAY_FONT}`;
      ctx.fillStyle = pal.textMuted;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(truncateText(ctx, l10.title, padL10W - 48), padL10X, y + 7);

      ctx.font = `700 10px ${MONO_FONT}`;
      ctx.fillStyle = l10.hits / Math.max(1, l10.total) >= 0.6 ? pal.limeText : pal.textSecondary;
      ctx.textAlign = 'right';
      ctx.fillText(l10.summaryText, padL10X + padL10W, y + 7);

      const vals = l10.bars.map((b) => b.value);
      if (l10.threshold !== null) vals.push(l10.threshold);
      const rMin = Math.min(...vals);
      const rMax = Math.max(...vals);
      const rSpan = Math.max(4, rMax - rMin);
      const minV = rMin - rSpan * 0.14;
      const maxV = rMax + rSpan * 0.14;
      const span = Math.max(1, maxV - minV);

      const chartTop = y + 23;
      const chartH = 30;
      const toY = (v: number) => chartTop + (1 - (v - minV) / span) * chartH;
      const baseY = l10.threshold !== null ? toY(l10.threshold) : chartTop + chartH;
      const nBars = l10.bars.length;
      const slotW = padL10W / nBars;
      const barW = Math.max(10, Math.min(24, slotW - 6));

      l10.bars.forEach((b, bIdx) => {
        const bx = padL10X + bIdx * slotW + (slotW - barW) / 2;
        const vy = toY(b.value);
        let topY = Math.min(baseY, vy);
        let bh = Math.abs(baseY - vy);
        if (bh < 3) {
          bh = 3;
          topY = b.value >= (l10.threshold ?? minV) ? baseY - bh : baseY;
        }
        const barCol =
          b.outcome === 'hit'
            ? pal.limeGapBar
            : b.outcome === 'miss'
              ? pal.roseGapBar
              : pal.pillarOffDot;
        fillStrokeRounded(ctx, bx, topY, barW, bh, 2, barCol);
      });

      if (l10.threshold !== null) {
        ctx.save();
        ctx.strokeStyle = pal.textMuted;
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(padL10X, baseY);
        ctx.lineTo(padL10X + padL10W, baseY);
        ctx.stroke();
        ctx.restore();
      }
    }
    y += l10BoxH + 10;
  } else {
    y += 5;
  }

  // --- 6. 3 Compact Stat Tiles (EV est. | Ventaja | Señales) ---
  const tilesH = 52;
  if (!dryRun) {
    const gap = 8;
    const tileW = (contentW - gap * 2) / 3;

    // Tile 1: EV est.
    fillStrokeRounded(ctx, contentX, y, tileW, tilesH, 12, pal.subSurface, pal.subSurfaceBorder, 1);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.font = `500 10px ${DISPLAY_FONT}`;
    ctx.fillStyle = pal.textMuted;
    ctx.fillText('Valor est.', contentX + 11, y + 9);
    ctx.font = `700 14.5px ${MONO_FONT}`;
    ctx.fillStyle =
      isSkip
        ? pal.textMuted
        : signal.ev_pct > 0
          ? pal.limeText
          : signal.ev_pct < 0
            ? pal.rose.text
            : pal.textPrimary;
    const evTileStr =
      signal.ev_pct >= 0 ? `+${signal.ev_pct.toFixed(1)}%` : `−${Math.abs(signal.ev_pct).toFixed(1)}%`;
    ctx.fillText(evTileStr, contentX + 11, y + 25);

    // Tile 2: Ventaja
    const t2x = contentX + tileW + gap;
    fillStrokeRounded(ctx, t2x, y, tileW, tilesH, 12, pal.subSurface, pal.subSurfaceBorder, 1);
    ctx.font = `500 10px ${DISPLAY_FONT}`;
    ctx.fillStyle = pal.textMuted;
    ctx.fillText('Ventaja', t2x + 11, y + 9);
    ctx.font = `700 14px ${MONO_FONT}`;
    ctx.fillStyle = isSkip ? pal.textMuted : isPick ? pal.limeText : pal.teal.text;
    ctx.fillText(truncateText(ctx, formatEdgeValue(signal.stat_edge, edgeUnit), tileW - 20), t2x + 11, y + 25);

    // Tile 3: Señales
    const t3x = contentX + (tileW + gap) * 2;
    fillStrokeRounded(ctx, t3x, y, tileW, tilesH, 12, pal.subSurface, pal.subSurfaceBorder, 1);
    ctx.font = `500 10px ${DISPLAY_FONT}`;
    ctx.fillStyle = pal.textMuted;
    ctx.fillText('Señales', t3x + 11, y + 9);

    const p = signal.confluence_pillars;
    const dotColors = [
      p.fair_line ? pal.tealSolid : pal.pillarOffDot,
      p.sharp_money ? pal.purpleSolid : pal.pillarOffDot,
      p.rlm ? pal.tealSolid : pal.pillarOffDot,
    ];
    dotColors.forEach((col, i) => {
      ctx.beginPath();
      ctx.arc(t3x + 15 + i * 12, y + 33, 4, 0, Math.PI * 2);
      ctx.fillStyle = col;
      ctx.fill();
    });
    ctx.font = `700 12.5px ${MONO_FONT}`;
    ctx.fillStyle = pal.textSecondary;
    ctx.textAlign = 'right';
    ctx.fillText(`${signal.confluence_score}/3`, t3x + tileW - 11, y + 26);
  }
  y += tilesH + 12;

  // --- 7. Bottom Lime Summary Band (replaces Seguir/Detalles buttons) ---
  const bandH = 40;
  if (!dryRun) {
    const verdictWord = isPick ? 'PICK' : signal.verdict === 'MAYBE' ? 'VALOR' : 'SKIP';
    const stakeLabel =
      !isSkip && signal.stake_units > 0 ? formatStakeUnits(signal.stake_units) : 'Sin apuesta';
    const bookSummary = bestBook
      ? isMoneyline
        ? `${displayBookName(bestBook.book)} ${formatOdds(bestBook.odds)}`
        : `${displayBookName(bestBook.book)} ${formatLine(bestBook.line)} (${formatOdds(bestBook.odds)})`
      : `${signal.bookmaker} (${formatOdds(signal.side_odds)})`;
    const bandText = `${verdictWord} · ${stakeLabel} · ${bookSummary}`;

    fillStrokeRounded(
      ctx,
      contentX,
      y,
      contentW,
      bandH,
      12,
      isSkip ? pal.subSurface : pal.limeSolidBg,
      isSkip ? pal.subSurfaceBorder : pal.limeSolidBorder,
      1
    );
    ctx.font = `700 12px ${MONO_FONT}`;
    ctx.fillStyle = isSkip ? pal.textMuted : pal.limeSolidText;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(truncateText(ctx, bandText, contentW - 24), contentX + contentW / 2, y + bandH / 2 + 0.5);
  }
  y += bandH + 12;

  // --- 8. Branded Footer Watermark ---
  if (!dryRun) {
    drawFooterWatermark(ctx, contentX, contentW, y, pal);
  }
  y += 30;

  return y + INNER_PAD + OUTER_PAD;
}

function drawFullSignalCardLayout(
  ctx: CanvasRenderingContext2D,
  signal: ActiveSignal,
  logos: Map<string, HTMLImageElement | null>,
  bestBook: BookQuote | null,
  pal: CardPalette,
  dryRun: boolean,
  totalHeight = 900
): number {
  const summary = buildSignalSummaryContext(signal);
  const {
    isMoneyline,
    isTotals,
    isFirstHalf,
    isSkip,
    edgeUnit,
    axisValues,
    totalInjuries,
    venueLabel,
    restLabel,
    marketRead,
  } = summary;
  const formatLine = (val: number) => formatMarketLine(val, isTotals, isMoneyline);
  const isPick = signal.verdict === 'PICK';
  const isTier1 = signal.tier === 1 && !signal.injury_shock;

  const cardX = OUTER_PAD;
  const cardY = OUTER_PAD;
  const cardW = FULL_WIDTH - OUTER_PAD * 2;
  const contentX = cardX + INNER_PAD;
  const contentW = cardW - INNER_PAD * 2;

  if (!dryRun) {
    drawCardBackdropAndShell(ctx, pal, {
      cardWidth: FULL_WIDTH,
      totalHeight,
      highlightBorder: isPick || isTier1,
    });
  }

  let y = cardY + INNER_PAD;

  // --- 1. Top Bar: Brand (Pick Confirmado + ODDSLOCK + vertical 利確) + Sport · Market · Kickoff ---
  if (!dryRun) {
    drawBrandLockup(ctx, contentX, y, pal, false);

    const marketTag = isMoneyline
      ? 'ML'
      : isTotals
        ? isFirstHalf
          ? 'O/U 1H'
          : 'O/U'
        : isFirstHalf
          ? 'SPREAD 1H'
          : signal.sport === 'NHL'
            ? 'PUCK LINE'
            : 'SPREAD';
    const metaText = `${signal.sport} · ${marketTag} · ${formatCommenceTime(signal.commence_time)}`;
    ctx.font = `600 10.5px ${MONO_FONT}`;
    const metaW = ctx.measureText(metaText).width;
    fillStrokeRounded(
      ctx,
      contentX + contentW - metaW - 18,
      y + 2,
      metaW + 18,
      22,
      8,
      pal.metaBg,
      pal.metaBorder,
      1
    );
    ctx.fillStyle = pal.textSecondary;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(metaText, contentX + contentW - 9, y + 13.5);
  }
  y += 38;

  // --- 2. Pick Header Row (Condensed Bi-Color Headline + Frameless Logo + Edge/Stake/PillarDots) ---
  const heroH = 68;
  if (!dryRun) {
    const edgeHeroStr = formatEdgeValue(signal.stat_edge, edgeUnit);
    ctx.font = `700 19px ${MONO_FONT}`;
    const edgeHeroW = ctx.measureText(edgeHeroStr).width;
    ctx.fillStyle =
      isSkip
        ? pal.textMuted
        : signal.stat_edge > 0.05
          ? isPick
            ? pal.limeText
            : pal.teal.text
          : signal.stat_edge < -0.05
            ? pal.rose.text
            : pal.textPrimary;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'top';
    ctx.fillText(edgeHeroStr, contentX + contentW, y + 4);

    // Stake + PillarDots row underneath right-aligned edge
    const stakeText =
      !isSkip && signal.stake_units > 0 ? `Monto ${formatStakeUnits(signal.stake_units)}` : 'Sin apuesta';
    const p = signal.confluence_pillars;
    const scoreStr = `${signal.confluence_score}/3`;
    ctx.font = `600 11px ${MONO_FONT}`;
    const scoreW = ctx.measureText(scoreStr).width;
    const dotsBlockW = 3 * 7 + 2 * 4 + 6 + scoreW;
    const pillPadX = 8;
    const pillW = dotsBlockW + pillPadX * 2;
    const pillX = contentX + contentW - pillW;
    const pillY = y + 34;
    fillStrokeRounded(ctx, pillX, pillY, pillW, 20, 10, pal.metaBg, pal.metaBorder, 1);

    const dotColors = [
      p.fair_line ? pal.tealSolid : pal.pillarOffDot,
      p.sharp_money ? pal.purpleSolid : pal.pillarOffDot,
      p.rlm ? pal.tealSolid : pal.pillarOffDot,
    ];
    dotColors.forEach((col, i) => {
      ctx.beginPath();
      ctx.arc(pillX + pillPadX + 3.5 + i * 11, pillY + 10, 3.5, 0, Math.PI * 2);
      ctx.fillStyle = col;
      ctx.fill();
    });
    ctx.font = `600 10.5px ${MONO_FONT}`;
    ctx.fillStyle = pal.textSecondary;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(scoreStr, pillX + pillW - pillPadX, pillY + 10.5);

    ctx.font = `700 12px ${MONO_FONT}`;
    ctx.fillStyle = pal.textPrimary;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    const stakeW = ctx.measureText(stakeText).width;
    ctx.fillText(stakeText, pillX - 8, pillY + 10.5);

    const rightReserve = Math.max(edgeHeroW, pillW + 8 + stakeW) + 14;

    // Left: Frameless logo(s) + Verdict/1H pills + Condensed Bi-Color Headline + Matchup
    let lx = contentX;
    if (!isTotals) {
      drawTeamLogo(ctx, signal.sport, signal.recommended_team, logos.get(signal.recommended_team), lx, y + 14, 38, pal);
      lx += 48;
    } else {
      drawTeamLogo(ctx, signal.sport, signal.away_team, logos.get(signal.away_team), lx, y + 21, 22, pal);
      drawTeamLogo(ctx, signal.sport, signal.home_team, logos.get(signal.home_team), lx + 26, y + 21, 22, pal);
      lx += 56;
    }

    const leftMaxW = contentX + contentW - rightReserve - lx;

    const verdictSpec = isPick
      ? { text: 'Pick', bg: pal.limeSolidBg, border: pal.limeSolidBorder, color: pal.limeSolidText }
      : signal.verdict === 'MAYBE'
        ? { text: 'Valor', bg: pal.amber.bg, border: pal.amber.border, color: pal.amber.text }
        : { text: 'Skip', bg: pal.neutral.bg, border: pal.neutral.border, color: pal.neutral.text };

    ctx.font = `700 10px ${MONO_FONT}`;
    const vPillW = ctx.measureText(verdictSpec.text).width + 14;
    const h1PillW = isFirstHalf ? ctx.measureText('1H').width + 12 : 0;

    fillStrokeRounded(ctx, lx, y, vPillW, 18, 9, verdictSpec.bg, verdictSpec.border, 1);
    ctx.fillStyle = verdictSpec.color;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(verdictSpec.text, lx + vPillW / 2, y + 9.5);

    let bx = lx + vPillW + 5;
    if (isFirstHalf) {
      fillStrokeRounded(ctx, bx, y, h1PillW, 18, 9, pal.sky.bg, pal.sky.border, 1);
      ctx.fillStyle = pal.sky.text;
      ctx.fillText('1H', bx + h1PillW / 2, y + 9.5);
      bx += h1PillW + 5;
    }

    drawBiColorHeadline(ctx, lx, y + 22, leftMaxW, signal, pal, 28);

    // Matchup subtitle underneath pick
    ctx.font = `500 11.5px ${DISPLAY_FONT}`;
    ctx.fillStyle = pal.textMuted;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(
      truncateText(ctx, `${signal.away_team} @ ${signal.home_team}`, leftMaxW),
      lx,
      y + 59
    );
  }
  y += heroH + 10;

  // Hairline divider separating Pick Header from Detalles → Resumen body
  if (!dryRun) {
    ctx.strokeStyle = pal.divider;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(contentX, y);
    ctx.lineTo(contentX + contentW, y);
    ctx.stroke();
  }
  y += 14;

  // --- 3. Context Capsule + Best Line Pill ---
  const injuryPart =
    totalInjuries > 0
      ? `${totalInjuries} ${totalInjuries === 1 ? 'baja' : 'bajas'}`
      : 'Sin bajas';
  const ctxPrefix = restLabel ? `${venueLabel} · ${restLabel} · ` : `${venueLabel} · `;
  ctx.font = `500 10.5px ${DISPLAY_FONT}`;
  const ctxPrefixW = ctx.measureText(ctxPrefix).width;
  ctx.font = `600 10.5px ${DISPLAY_FONT}`;
  const ctxInjW = ctx.measureText(injuryPart).width;
  const ctxPillW = Math.min(contentW, ctxPrefixW + ctxInjW + 22);

  let bestPillW = 0;
  let bestPrefix = '';
  let bestVal = '';
  if (bestBook) {
    bestPrefix = isMoneyline ? 'Mejor momio: ' : 'Mejor línea: ';
    bestVal = isMoneyline
      ? `${displayBookName(bestBook.book)} ${formatOdds(bestBook.odds)}`
      : `${displayBookName(bestBook.book)} ${formatLine(bestBook.line)} (${formatOdds(bestBook.odds)})`;
    ctx.font = `500 10.5px ${MONO_FONT}`;
    const bpW = ctx.measureText(bestPrefix).width;
    ctx.font = `700 10.5px ${MONO_FONT}`;
    const bvW = ctx.measureText(bestVal).width;
    bestPillW = Math.min(contentW, bpW + bvW + 22);
  }

  const pillsFitSameRow = !bestBook || ctxPillW + bestPillW + 8 <= contentW;
  const capsuleH = 26;
  if (!dryRun) {
    fillStrokeRounded(ctx, contentX, y, ctxPillW, capsuleH, 9, pal.subSurface, pal.subSurfaceBorder, 1);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.font = `500 10.5px ${DISPLAY_FONT}`;
    ctx.fillStyle = pal.textSecondary;
    ctx.fillText(ctxPrefix, contentX + 11, y + capsuleH / 2 + 0.5);
    ctx.font = `600 10.5px ${DISPLAY_FONT}`;
    ctx.fillStyle = totalInjuries > 0 ? pal.rose.text : pal.textMuted;
    ctx.fillText(
      truncateText(ctx, injuryPart, Math.max(40, ctxPillW - 22 - ctxPrefixW)),
      contentX + 11 + ctxPrefixW,
      y + capsuleH / 2 + 0.5
    );

    if (bestBook) {
      const bx = pillsFitSameRow ? contentX + contentW - bestPillW : contentX;
      const by = pillsFitSameRow ? y : y + capsuleH + 7;
      const bestTone = isPick ? pal.limeTint : pal.teal;
      fillStrokeRounded(ctx, bx, by, bestPillW, capsuleH, 9, bestTone.bg, bestTone.border, 1);
      ctx.font = `500 10.5px ${MONO_FONT}`;
      ctx.fillStyle = pal.textSecondary;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(bestPrefix, bx + 11, by + capsuleH / 2 + 0.5);
      const bpW = ctx.measureText(bestPrefix).width;
      ctx.font = `700 10.5px ${MONO_FONT}`;
      ctx.fillStyle = bestTone.text;
      ctx.fillText(
        truncateText(ctx, bestVal, Math.max(50, bestPillW - 22 - bpW)),
        bx + 11 + bpW,
        by + capsuleH / 2 + 0.5
      );
    }
  }
  y += (pillsFitSameRow ? capsuleH : capsuleH * 2 + 7) + 14;

  // --- 4. Visual 3-Marker LineAxis ---
  const isNhlPuckLineAxis = axisValues.isProbAxis && !isMoneyline && signal.sport === 'NHL';
  const axisBoxH = axisValues.isProbAxis ? 124 : 110;
  if (!dryRun) {
    fillStrokeRounded(ctx, contentX, y, contentW, axisBoxH, 14, pal.subSurface, pal.subSurfaceBorder, 1);

    const axX = contentX + 14;
    const axW = contentW - 28;
    const isPos = signal.stat_edge > 0.05 && !isSkip;
    const isNeg = signal.stat_edge < -0.05 && !isSkip;

    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.font = `600 11px ${DISPLAY_FONT}`;
    ctx.fillStyle = pal.textSecondary;
    ctx.fillText(
      isMoneyline
        ? 'Moneyline: apertura, momio actual y modelo'
        : isNhlPuckLineAxis
          ? 'Puck line: apertura, momio actual y modelo'
          : axisValues.isProbAxis
            ? 'Probabilidad: apertura, actual y modelo'
            : isFirstHalf
              ? 'Línea 1H: apertura, momio actual y modelo'
              : 'Línea: apertura, momio actual y modelo',
      axX,
      y + 18
    );

    const edgeBadgeStr = formatEdgeValue(signal.stat_edge, edgeUnit);
    const gapTone = isPos ? (isPick ? pal.limeTint : pal.teal) : isNeg ? pal.rose : pal.neutral;
    ctx.font = `700 10.5px ${MONO_FONT}`;
    const ebW = ctx.measureText(edgeBadgeStr).width + 14;
    fillStrokeRounded(ctx, axX + axW - ebW, y + 8, ebW, 20, 10, gapTone.bg, gapTone.border, 1);
    ctx.fillStyle = gapTone.text;
    ctx.textAlign = 'center';
    ctx.fillText(edgeBadgeStr, axX + axW - ebW / 2, y + 18.5);

    drawThreeMarkerAxis(ctx, axX, axW, y + 50, y + 72, signal, summary, pal, isPick);
  }
  y += axisBoxH + 12;

  // --- 5. EV Box ---
  ctx.font = `500 11px ${DISPLAY_FONT}`;
  const verdictLines = wrapLines(ctx, summary.cleanedVerdictReason, contentW - 28, 2);
  const evBoxH = 56 + verdictLines.length * 15 + 10;
  if (!dryRun) {
    fillStrokeRounded(ctx, contentX, y, contentW, evBoxH, 14, pal.subSurface, pal.subSurfaceBorder, 1);

    const ex = contentX + 14;
    const ew = contentW - 28;
    const evTitle = isMoneyline
      ? 'Valor del moneyline (el que decide)'
      : isTotals
        ? isFirstHalf
          ? 'Valor del total 1H (el que decide)'
          : 'Valor del total (el que decide)'
        : isFirstHalf
          ? 'Valor del spread 1H (el que decide)'
          : signal.sport === 'NHL'
            ? 'Valor del puck line (el que decide)'
            : 'Valor del spread (el que decide)';

    ctx.textBaseline = 'top';
    ctx.textAlign = 'left';
    ctx.font = `600 11px ${DISPLAY_FONT}`;
    ctx.fillStyle = pal.textSecondary;
    ctx.fillText(evTitle, ex, y + 12);

    ctx.textAlign = 'right';
    ctx.font = `500 10.5px ${DISPLAY_FONT}`;
    ctx.fillStyle = pal.textMuted;
    ctx.fillText('estimado por el modelo', ex + ew, y + 12);

    ctx.textAlign = 'left';
    ctx.font = `700 13px ${MONO_FONT}`;
    ctx.fillStyle = pal.textPrimary;
    const probMain = `Prob. ${signal.cover_prob_pct.toFixed(1)}%`;
    ctx.fillText(probMain, ex, y + 31);
    const probMainW = ctx.measureText(probMain).width;

    ctx.font = `400 10.5px ${MONO_FONT}`;
    ctx.fillStyle = pal.textMuted;
    const pushPart = signal.push_prob_pct > 0 ? ` · empate ${signal.push_prob_pct.toFixed(1)}%` : '';
    ctx.fillText(` (casa ${signal.implied_prob_pct.toFixed(1)}%${pushPart})`, ex + probMainW, y + 33);

    const evStr = `Valor ${signal.ev_pct >= 0 ? `+${signal.ev_pct.toFixed(1)}%` : `−${Math.abs(signal.ev_pct).toFixed(1)}%`}`;
    const oddsStr = ` (${formatOdds(signal.side_odds)})`;
    ctx.font = `400 10.5px ${MONO_FONT}`;
    const oddsW = ctx.measureText(oddsStr).width;
    ctx.fillStyle = pal.textMuted;
    ctx.textAlign = 'right';
    ctx.fillText(oddsStr, ex + ew, y + 33);

    ctx.font = `700 13px ${MONO_FONT}`;
    ctx.fillStyle = isSkip
      ? pal.textMuted
      : signal.ev_pct > 0
        ? isPick
          ? pal.limeText
          : pal.teal.text
        : signal.ev_pct < 0
          ? pal.rose.text
          : pal.textSecondary;
    ctx.fillText(evStr, ex + ew - oddsW, y + 31);

    ctx.textAlign = 'left';
    ctx.font = `500 11px ${DISPLAY_FONT}`;
    ctx.fillStyle = pal.textMuted;
    verdictLines.forEach((line, idx) => {
      ctx.fillText(line, ex, y + 54 + idx * 15);
    });
  }
  y += evBoxH + 14;

  // --- 6. 3 Numbered Key Reasons ---
  const reasons = [
    {
      num: '1',
      title: 'Modelo',
      tone: signal.stat_edge > 0.05 && !isSkip ? (isPick ? pal.limeTint : pal.teal) : pal.neutral,
      body: summary.reason1Text,
    },
    {
      num: '2',
      title: `Mercado · ${marketRead.badge}`,
      tone: toneForMarket(marketRead.tone, pal),
      body: marketRead.text,
    },
    {
      num: '3',
      title: 'Contexto y bajas',
      tone: totalInjuries > 0 ? pal.rose : pal.neutral,
      body: summary.reason3Text,
    },
  ];

  const reasonTextW = contentW - 30;
  reasons.forEach((item, idx) => {
    ctx.font = `500 11px ${DISPLAY_FONT}`;
    const bodyLines = wrapLines(ctx, item.body, reasonTextW, 3);
    const blockH = 18 + bodyLines.length * 15 + 8;

    if (!dryRun) {
      if (idx > 0) {
        ctx.strokeStyle = pal.divider;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(contentX, y);
        ctx.lineTo(contentX + contentW, y);
        ctx.stroke();
      }

      const ry = y + 9;
      fillStrokeRounded(ctx, contentX, ry, 20, 20, 6, item.tone.bg, item.tone.border, 1);
      ctx.font = `700 10.5px ${MONO_FONT}`;
      ctx.fillStyle = item.tone.text;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(item.num, contentX + 10, ry + 10.5);

      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.font = `600 11.5px ${DISPLAY_FONT}`;
      ctx.fillStyle = item.tone.text;
      ctx.fillText(item.title, contentX + 30, ry + 1);

      ctx.font = `500 11px ${DISPLAY_FONT}`;
      ctx.fillStyle = pal.textSecondary;
      bodyLines.forEach((line, lIdx) => {
        ctx.fillText(line, contentX + 30, ry + 18 + lIdx * 15);
      });
    }
    y += blockH + 9;
  });

  y += 4;

  // --- 7. Comparativa de 3 pilares (ambos lados) (exact mirror of Detalles → Resumen) ---
  const sides = signal.sides ?? [];
  if (sides.length > 0) {
    const sideRowH = 54;
    const boxH = 34 + sides.length * sideRowH + (sides.length - 1) * 8 + 12;

    if (!dryRun) {
      fillStrokeRounded(ctx, contentX, y, contentW, boxH, 14, pal.subSurface, pal.subSurfaceBorder, 1);

      ctx.textBaseline = 'top';
      ctx.textAlign = 'left';
      ctx.font = `600 11px ${DISPLAY_FONT}`;
      ctx.fillStyle = pal.textSecondary;
      ctx.fillText('Comparativa de 3 señales (ambos lados)', contentX + 14, y + 11);

      ctx.textAlign = 'right';
      ctx.font = `600 10.5px ${MONO_FONT}`;
      ctx.fillStyle = pal.textMuted;
      ctx.fillText(`${signal.confluence_score}/3 señales`, contentX + contentW - 14, y + 12);

      let sy = y + 34;
      sides.forEach((side) => {
        const shortName = isTotals ? side.team : side.team.split(' ').slice(-1)[0];
        const rowBg = pal.mode === 'light' ? '#FFFFFF' : 'rgba(255, 255, 255, 0.025)';
        const rowBorder =
          side.score === 3
            ? pal.cardBorderTier1
            : side.score === 2
              ? pal.purple.border
              : pal.subSurfaceBorder;

        fillStrokeRounded(ctx, contentX + 12, sy, contentW - 24, sideRowH, 10, rowBg, rowBorder, 1);

        // Row 1: logo + team line + modelo line + score
        let sx = contentX + 22;
        if (!isTotals) {
          drawTeamLogo(ctx, signal.sport, side.team, logos.get(side.team), sx, sy + 7, 17, pal);
          sx += 23;
        }
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.font = `700 12px ${DISPLAY_FONT}`;
        ctx.fillStyle = pal.textPrimary;
        const teamLine = isMoneyline
          ? `${shortName} ${formatOdds(side.odds)}`
          : `${shortName} ${formatLine(side.market_line)}`;
        ctx.fillText(teamLine, sx, sy + 16);
        sx += ctx.measureText(teamLine).width + 8;

        ctx.font = `500 10.5px ${MONO_FONT}`;
        ctx.fillStyle = pal.textMuted;
        ctx.fillText(
          edgeUnit === 'prob_pct'
            ? `modelo ${(side.fair_prob ?? side.cover_prob_pct).toFixed(1)}%`
            : `modelo ${formatLine(side.fair_line)}`,
          sx,
          sy + 16
        );

        ctx.font = `700 11px ${MONO_FONT}`;
        ctx.fillStyle = pal.textPrimary;
        ctx.textAlign = 'right';
        ctx.fillText(`${side.score}/3`, contentX + contentW - 22, sy + 16);

        // Row 2: 3 mini chips + splits
        const edgeVal = side.edge_pts;
        const edgeFmt = formatEdgeValue(edgeVal, edgeUnit);
        const fairTone = side.pillars.fair_line
          ? pal.teal
          : edgeVal > 0.05
            ? pal.neutral
            : edgeVal < -0.05
              ? pal.rose
              : { bg: pal.neutralChipBg, border: pal.neutralChipBorder, text: pal.textMuted };
        const fairText = side.pillars.fair_line
          ? `✓ Ventaja (${edgeFmt})`
          : edgeVal > 0.05
            ? `~ Ventaja leve (${edgeFmt})`
            : edgeVal < -0.05
              ? `✗ En contra (${edgeFmt})`
              : '○ Sin ventaja';

        const chips = [
          { text: fairText, tone: fairTone },
          {
            text: `${side.pillars.sharp_money ? '✓' : '○'} Dinero pro`,
            tone: side.pillars.sharp_money
              ? pal.purple
              : { bg: pal.neutralChipBg, border: pal.neutralChipBorder, text: pal.textMuted },
          },
          {
            text: `${side.pillars.rlm ? '✓' : '○'} Línea a favor`,
            tone: side.pillars.rlm
              ? pal.teal
              : { bg: pal.neutralChipBg, border: pal.neutralChipBorder, text: pal.textMuted },
          },
        ];

        let cx = contentX + 22;
        const chipY = sy + 29;
        for (const chip of chips) {
          ctx.font = `600 9.5px ${MONO_FONT}`;
          const cw = ctx.measureText(chip.text).width + 12;
          fillStrokeRounded(ctx, cx, chipY, cw, 18, 5, chip.tone.bg, chip.tone.border, 1);
          ctx.fillStyle = chip.tone.text;
          ctx.textAlign = 'left';
          ctx.textBaseline = 'middle';
          ctx.fillText(chip.text, cx + 6, chipY + 9.5);
          cx += cw + 5;
        }

        if (side.bets_pct !== null && (signal.home_bets_pct ?? 0) + (signal.away_bets_pct ?? 0) > 0) {
          const moneyPct = (side.money_pct ?? side.bets_pct).toFixed(0);
          const tktsPart = `${side.bets_pct.toFixed(0)}% apuestas · `;
          const moneyPart = `${moneyPct}% $`;
          ctx.font = `700 10px ${MONO_FONT}`;
          const mW = ctx.measureText(moneyPart).width;
          ctx.fillStyle = side.pillars.sharp_money ? pal.purple.text : pal.textPrimary;
          ctx.textAlign = 'right';
          ctx.textBaseline = 'middle';
          // Splits sit on row 1 (left of the n/3 score) so the 3 chips never collide.
          ctx.font = `700 11px ${MONO_FONT}`;
          const scoreW = ctx.measureText(`${side.score}/3`).width;
          const splitsRight = contentX + contentW - 22 - scoreW - 14;
          ctx.font = `700 10px ${MONO_FONT}`;
          ctx.fillText(moneyPart, splitsRight, sy + 16);
          ctx.font = `500 10px ${MONO_FONT}`;
          ctx.fillStyle = pal.textMuted;
          ctx.fillText(tktsPart, splitsRight - mW, sy + 16);
        }

        sy += sideRowH + 8;
      });
    }

    y += boxH + 14;
  }

  // --- 8. Branded Footer Watermark ---
  if (!dryRun) {
    drawFooterWatermark(ctx, contentX, contentW, y, pal);
  }
  y += 30;

  return y + INNER_PAD + OUTER_PAD;
}

export async function renderSignalCardBlob(
  signal: ActiveSignal,
  options: ShareCardOptions = {}
): Promise<{
  blob: Blob;
  filename: string;
}> {
  const mode: ShareCardMode = options.mode === 'card' ? 'card' : 'full';
  const rank = options.rank;
  const targetWidth = mode === 'card' ? COMPACT_CARD_WIDTH : FULL_WIDTH;
  const theme = getActiveTheme();
  const palette = theme === 'light' ? LIGHT_PALETTE : DARK_PALETTE;

  // Explicitly trigger and await webfont weights used inside Canvas so Barlow Condensed renders reliably
  if (typeof document !== 'undefined' && 'fonts' in document) {
    const fontLoads = Promise.allSettled([
      document.fonts.load('800 36px "Barlow Condensed"'),
      document.fonts.load('700 24px "Barlow Condensed"'),
      document.fonts.load('600 18px "Barlow Condensed"'),
      document.fonts.load('700 16px "Space Grotesk"'),
      document.fonts.load('700 14px "JetBrains Mono"'),
      document.fonts.ready,
    ]);
    await Promise.race([
      fontLoads,
      new Promise<void>((resolve) => window.setTimeout(resolve, 1200)),
    ]);
  }

  // Fetch team logos + cached best-line history in parallel (bounded timeout so sharing stays snappy)
  const isSpreadOrMl =
    signal.market === 'spreads' || signal.market === 'spreads_1h' || signal.market === 'moneyline';
  const teamNames = Array.from(
    new Set([
      signal.away_team,
      signal.home_team,
      ...(isSpreadOrMl ? [signal.recommended_team] : []),
    ])
  );

  const [logoEntries, bestBook] = await Promise.all([
    Promise.all(
      teamNames.map(async (team) => [team, await loadTeamLogoImage(signal.sport, team, theme)] as const)
    ),
    Promise.race([
      fetchStaticGameHistory(signal.market, signal.game_id)
        .then((hist) => extractBookQuotes(hist, signal).bestBook)
        .catch(() => null),
      new Promise<null>((resolve) => window.setTimeout(() => resolve(null), 900)),
    ]),
  ]);
  const logos = new Map<string, HTMLImageElement | null>(logoEntries);

  // Measure pass to compute exact card height
  const measureCanvas = document.createElement('canvas');
  measureCanvas.width = targetWidth;
  measureCanvas.height = 100;
  const measureCtx = measureCanvas.getContext('2d');
  if (!measureCtx) {
    throw new Error('No se pudo inicializar el lienzo 2D');
  }
  const exactHeight = Math.ceil(
    mode === 'card'
      ? drawTopFiveCardLayout(measureCtx, signal, logos, bestBook, palette, true, rank)
      : drawFullSignalCardLayout(measureCtx, signal, logos, bestBook, palette, true)
  );

  // Retina 2x render pass
  const canvas = document.createElement('canvas');
  canvas.width = targetWidth * SCALE;
  canvas.height = exactHeight * SCALE;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('No se pudo inicializar el lienzo 2D');
  }
  ctx.scale(SCALE, SCALE);
  if (mode === 'card') {
    drawTopFiveCardLayout(ctx, signal, logos, bestBook, palette, false, rank, exactHeight);
  } else {
    drawFullSignalCardLayout(ctx, signal, logos, bestBook, palette, false, exactHeight);
  }

  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob(
      (result) => {
        if (result) resolve(result);
        else reject(new Error('No se pudo exportar la imagen PNG'));
      },
      'image/png',
      1
    );
  });

  const awaySlug = slugify(signal.away_team.split(' ').slice(-1)[0]);
  const homeSlug = slugify(signal.home_team.split(' ').slice(-1)[0]);
  const marketSlug =
    signal.market === 'moneyline'
      ? 'ml'
      : signal.market === 'totals_1h'
        ? 'ou-1h'
        : signal.market === 'spreads_1h'
          ? 'spread-1h'
          : signal.market === 'totals'
            ? 'ou'
            : 'spread';
  const modeSuffix = mode === 'card' ? '-card' : '';
  const filename = `oddslock-${signal.sport.toLowerCase()}-${awaySlug}-vs-${homeSlug}-${marketSlug}${modeSuffix}.png`;

  return { blob, filename };
}

function isMobileShareTarget(): boolean {
  if (typeof window === 'undefined' || typeof navigator === 'undefined') return false;
  const ua = navigator.userAgent || '';
  const coarsePointer = window.matchMedia?.('(pointer: coarse)').matches ?? false;
  const mobileUa = /Android|iPhone|iPad|iPod|Mobile/i.test(ua);
  return coarsePointer || mobileUa;
}

async function tryCopyPngBlob(blobOrPromise: Blob | Promise<Blob>): Promise<boolean> {
  if (
    typeof navigator === 'undefined' ||
    !navigator.clipboard ||
    typeof navigator.clipboard.write !== 'function' ||
    typeof ClipboardItem === 'undefined'
  ) {
    return false;
  }
  try {
    // Passing Promise<Blob> synchronously inside the click handler preserves user activation
    // in Safari & Chrome even while logos/fonts finish loading asynchronously.
    await navigator.clipboard.write([new ClipboardItem({ 'image/png': blobOrPromise })]);
    return true;
  } catch {
    // Older Chromium builds only accept a resolved Blob in ClipboardItem
    if (blobOrPromise instanceof Promise) {
      try {
        const resolved = await blobOrPromise;
        await navigator.clipboard.write([new ClipboardItem({ 'image/png': resolved })]);
        return true;
      } catch {
        return false;
      }
    }
    return false;
  }
}

function downloadPngBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.rel = 'noopener';
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  window.setTimeout(() => URL.revokeObjectURL(url), 1500);
}

export async function shareOrDownloadSignalCard(
  signal: ActiveSignal,
  options: ShareCardOptions = {}
): Promise<ShareCardOutcome> {
  // Kick off rendering immediately so desktop clipboard write can attach the Promise synchronously
  const renderPromise = renderSignalCardBlob(signal, options);
  const useNativeMobileShare = isMobileShareTarget();

  // Desktop (macOS/Windows/Linux): copy actual PNG pixels directly to clipboard (1-click Cmd+V).
  // Avoids macOS Chrome's WebShare temp-file sheet, whose "Copy" action copies a local file path.
  if (!useNativeMobileShare) {
    const copied = await tryCopyPngBlob(renderPromise.then((res) => res.blob));
    if (copied) {
      return 'copied';
    }
    const { blob, filename } = await renderPromise;
    downloadPngBlob(blob, filename);
    return 'downloaded';
  }

  // Mobile / touch devices: prefer native OS share sheet (WhatsApp, Messages, AirDrop, etc.)
  const { blob, filename } = await renderPromise;
  const file = new File([blob], filename, { type: 'image/png' });
  const nav = navigator as Navigator & { canShare?: (data: ShareData) => boolean };

  if (
    typeof nav.share === 'function' &&
    typeof nav.canShare === 'function' &&
    nav.canShare({ files: [file] })
  ) {
    try {
      await nav.share({
        files: [file],
        title: `ODDSLOCK · ${signal.recommended_side}`,
      });
      return 'shared';
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        return 'cancelled';
      }
      // Fall through to clipboard / PNG download if native share sheet isn't permitted
    }
  }

  if (await tryCopyPngBlob(blob)) {
    return 'copied';
  }

  downloadPngBlob(blob, filename);
  return 'downloaded';
}

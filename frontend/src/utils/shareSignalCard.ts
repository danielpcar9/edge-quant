import type { ActiveSignal } from '../types';
import { getTeamBranding } from './teamLogos';
import { formatGameSchedule } from './timeFormat';

export type ShareCardOutcome = 'shared' | 'downloaded' | 'cancelled';

const CARD_WIDTH = 560;
const SCALE = 2;
const OUTER_PAD = 18;
const INNER_PAD = 22;
const DISPLAY_FONT = '"Space Grotesk", system-ui, -apple-system, sans-serif';
const MONO_FONT = '"JetBrains Mono", ui-monospace, SFMono-Regular, monospace';
const SITE_LABEL = 'edge-quant.eldanypalomo.workers.dev';

interface BadgeSpec {
  text: string;
  bg: string;
  border: string;
  color: string;
  bold?: boolean;
}

function formatSpread(val: number): string {
  return val > 0 ? `+${val.toFixed(1)}` : val.toFixed(1);
}

function formatOdds(odds: number): string {
  const rounded = Math.round(odds);
  return rounded > 0 ? `+${rounded}` : `${rounded}`;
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
  if (stroke) {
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
  maxLines = 3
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

async function fetchCorsImage(url: string, timeoutMs = 1600): Promise<HTMLImageElement | null> {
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
  sport: 'NFL' | 'NBA',
  team: string
): Promise<HTMLImageElement | null> {
  const cacheKey = `${sport}:${team}`;
  if (logoImageCache.has(cacheKey)) {
    return logoImageCache.get(cacheKey) ?? null;
  }
  const branding = getTeamBranding(sport, team);
  if (!branding) return null;
  const primary = await fetchCorsImage(branding.logoUrl);
  const resolved = primary ?? (await fetchCorsImage(branding.fallbackUrl));
  if (resolved) {
    logoImageCache.set(cacheKey, resolved);
  }
  return resolved;
}

function drawTeamLogo(
  ctx: CanvasRenderingContext2D,
  sport: 'NFL' | 'NBA',
  team: string,
  img: HTMLImageElement | null | undefined,
  x: number,
  y: number,
  size: number,
  framed = false
) {
  const branding = getTeamBranding(sport, team);
  if (framed) {
    fillStrokeRounded(
      ctx,
      x,
      y,
      size,
      size,
      10,
      'rgba(255, 255, 255, 0.04)',
      'rgba(255, 255, 255, 0.10)',
      1
    );
  }

  const innerPad = framed ? 4 : 0;
  const drawSize = size - innerPad * 2;
  const drawX = x + innerPad;
  const drawY = y + innerPad;

  if (img && img.naturalWidth > 0 && img.naturalHeight > 0) {
    const ratio = Math.min(drawSize / img.naturalWidth, drawSize / img.naturalHeight);
    const w = img.naturalWidth * ratio;
    const h = img.naturalHeight * ratio;
    ctx.drawImage(img, drawX + (drawSize - w) / 2, drawY + (drawSize - h) / 2, w, h);
    return;
  }

  // Vector team monogram fallback
  const accent = branding?.color ?? '#6B7280';
  const abbr = branding?.abbr ?? team.slice(0, 3).toUpperCase();
  ctx.save();
  ctx.beginPath();
  ctx.arc(x + size / 2, y + size / 2, drawSize / 2, 0, Math.PI * 2);
  ctx.fillStyle = `${accent}30`;
  ctx.fill();
  ctx.strokeStyle = `${accent}AA`;
  ctx.lineWidth = 1.25;
  ctx.stroke();
  ctx.font = `700 ${Math.max(8, Math.round(drawSize * 0.36))}px ${MONO_FONT}`;
  ctx.fillStyle = '#F3F4F6';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(abbr.slice(0, 3), x + size / 2, y + size / 2 + 0.5);
  ctx.restore();
}

function drawBadgeRow(
  ctx: CanvasRenderingContext2D,
  badges: BadgeSpec[],
  startX: number,
  startY: number,
  maxWidth: number,
  dryRun: boolean
): number {
  if (badges.length === 0) return startY;
  const pillH = 22;
  const gapX = 6;
  const gapY = 6;
  let x = startX;
  let y = startY;

  ctx.save();
  for (const badge of badges) {
    ctx.font = `${badge.bold ? 700 : 600} 10.5px ${MONO_FONT}`;
    const textW = ctx.measureText(badge.text).width;
    const pillW = Math.min(maxWidth, textW + 18);

    if (x > startX && x + pillW > startX + maxWidth) {
      x = startX;
      y += pillH + gapY;
    }

    if (!dryRun) {
      fillStrokeRounded(ctx, x, y, pillW, pillH, pillH / 2, badge.bg, badge.border, 1);
      ctx.fillStyle = badge.color;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(truncateText(ctx, badge.text, pillW - 14), x + 9, y + pillH / 2 + 0.5);
    }

    x += pillW + gapX;
  }
  ctx.restore();

  return y + pillH;
}

function drawSignalCardLayout(
  ctx: CanvasRenderingContext2D,
  signal: ActiveSignal,
  logos: Map<string, HTMLImageElement | null>,
  dryRun: boolean,
  totalHeight = 900
): number {
  const isTotals = signal.market === 'totals';
  const formatLine = (val: number) => (isTotals ? val.toFixed(1) : formatSpread(val));
  const isTier1 = signal.tier === 1 && !signal.injury_shock;
  const isPrimarySide = signal.side_key === 'home' || signal.side_key === 'over';
  const sideBets = isPrimarySide ? signal.home_bets_pct : signal.away_bets_pct;
  const sideMoney = isPrimarySide ? signal.home_money_pct : signal.away_money_pct;
  const oppBets = isPrimarySide ? signal.away_bets_pct : signal.home_bets_pct;
  const oppMoney = isPrimarySide ? signal.away_money_pct : signal.home_money_pct;
  const opponentTeam = isTotals
    ? signal.side_key === 'over'
      ? 'UNDER'
      : 'OVER'
    : signal.side_key === 'home'
      ? signal.away_team
      : signal.home_team;

  const sideLabelFromKey = (key: string | null) => {
    if (!key) return null;
    if (key === 'over') return 'OVER';
    if (key === 'under') return 'UNDER';
    if (key === 'home') return signal.home_team.split(' ').slice(-1)[0];
    return signal.away_team.split(' ').slice(-1)[0];
  };

  const rlmTeam = sideLabelFromKey(signal.rlm_side);
  const sharpTeam = sideLabelFromKey(signal.sharp_side);
  const rlmConfirms = signal.rlm_detected && signal.rlm_side === signal.side_key;
  const sharpConfirms = signal.sharp_money_detected && signal.sharp_side === signal.side_key;
  const rlmOpposes =
    signal.rlm_detected && signal.rlm_side !== null && signal.rlm_side !== signal.side_key;
  const sharpOpposes =
    signal.sharp_money_detected &&
    signal.sharp_side !== null &&
    signal.sharp_side !== signal.side_key;
  const hasInjuryFlag = signal.home_injury_flag || signal.away_injury_flag;

  const cardX = OUTER_PAD;
  const cardY = OUTER_PAD;
  const cardW = CARD_WIDTH - OUTER_PAD * 2;
  const contentX = cardX + INNER_PAD;
  const contentW = cardW - INNER_PAD * 2;

  if (!dryRun) {
    // Deep carbon backdrop
    ctx.fillStyle = '#090A0D';
    ctx.fillRect(0, 0, CARD_WIDTH, totalHeight);

    // Subtle dot grid
    ctx.fillStyle = 'rgba(255, 255, 255, 0.05)';
    for (let gx = 14; gx < CARD_WIDTH; gx += 24) {
      for (let gy = 14; gy < totalHeight; gy += 24) {
        ctx.beginPath();
        ctx.arc(gx, gy, 0.8, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Restrained ambient glows
    const limeGlow = ctx.createRadialGradient(80, 60, 10, 80, 60, 280);
    limeGlow.addColorStop(0, 'rgba(200, 241, 53, 0.13)');
    limeGlow.addColorStop(1, 'rgba(200, 241, 53, 0)');
    ctx.fillStyle = limeGlow;
    ctx.fillRect(0, 0, CARD_WIDTH, totalHeight);

    const violetGlow = ctx.createRadialGradient(CARD_WIDTH - 60, totalHeight * 0.45, 10, CARD_WIDTH - 60, totalHeight * 0.45, 260);
    violetGlow.addColorStop(0, 'rgba(139, 92, 246, 0.12)');
    violetGlow.addColorStop(1, 'rgba(139, 92, 246, 0)');
    ctx.fillStyle = violetGlow;
    ctx.fillRect(0, 0, CARD_WIDTH, totalHeight);

    // Elevated card shell
    const cardH = totalHeight - OUTER_PAD * 2;
    fillStrokeRounded(
      ctx,
      cardX,
      cardY,
      cardW,
      cardH,
      24,
      'rgba(18, 20, 26, 0.94)',
      isTier1 ? 'rgba(200, 241, 53, 0.34)' : 'rgba(255, 255, 255, 0.09)',
      1.2
    );

    // Top accent hairline for Tier 1
    if (isTier1) {
      const topGrad = ctx.createLinearGradient(cardX + 32, cardY, cardX + cardW - 32, cardY);
      topGrad.addColorStop(0, 'rgba(200, 241, 53, 0)');
      topGrad.addColorStop(0.5, 'rgba(200, 241, 53, 0.85)');
      topGrad.addColorStop(1, 'rgba(200, 241, 53, 0)');
      ctx.fillStyle = topGrad;
      ctx.fillRect(cardX + 32, cardY, cardW - 64, 2);
    }
  }

  let y = cardY + INNER_PAD;

  // --- 1. Top Bar: Brand + Sport/Market + Kickoff ---
  if (!dryRun) {
    // Brand icon pill
    fillStrokeRounded(
      ctx,
      contentX,
      y,
      26,
      26,
      8,
      'rgba(200, 241, 53, 0.12)',
      'rgba(200, 241, 53, 0.40)',
      1
    );
    // Lightning bolt glyph
    ctx.save();
    ctx.fillStyle = '#C8F135';
    ctx.beginPath();
    ctx.moveTo(contentX + 14.5, y + 5.5);
    ctx.lineTo(contentX + 8.5, y + 14);
    ctx.lineTo(contentX + 13, y + 14);
    ctx.lineTo(contentX + 11.5, y + 20.5);
    ctx.lineTo(contentX + 17.5, y + 12);
    ctx.lineTo(contentX + 13, y + 12);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    // EDGE.QUANT wordmark
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.font = `700 15px ${DISPLAY_FONT}`;
    ctx.fillStyle = '#F3F4F6';
    const edgeW = ctx.measureText('EDGE').width;
    ctx.fillText('EDGE', contentX + 34, y + 13.5);
    ctx.fillStyle = '#C8F135';
    const dotW = ctx.measureText('.').width;
    ctx.fillText('.', contentX + 34 + edgeW, y + 13.5);
    ctx.fillStyle = '#F3F4F6';
    ctx.fillText('QUANT', contentX + 34 + edgeW + dotW, y + 13.5);

    // Right side meta: Sport · Market · Time
    const marketTag = isTotals ? 'O/U' : 'SPREAD';
    const timeText = formatCommenceTime(signal.commence_time);
    const metaText = `${signal.sport} · ${marketTag} · ${timeText}`;
    ctx.font = `600 11px ${MONO_FONT}`;
    const metaW = ctx.measureText(metaText).width;
    fillStrokeRounded(
      ctx,
      contentX + contentW - metaW - 18,
      y + 2,
      metaW + 18,
      22,
      8,
      'rgba(255, 255, 255, 0.04)',
      'rgba(255, 255, 255, 0.10)',
      1
    );
    ctx.fillStyle = '#D1D5DB';
    ctx.textAlign = 'right';
    ctx.fillText(metaText, contentX + contentW - 9, y + 13.5);
  }
  y += 38;

  // --- 2. Verdict & Signal Badges (no confidence %, 3 pillar dots + single stake below) ---
  const badges: BadgeSpec[] = [];
  const p = signal.confluence_pillars;
  const dotsGlyph = `${p.fair_line ? '●' : '○'}${p.sharp_money ? '●' : '○'}${p.rlm ? '●' : '○'} ${signal.confluence_score}/3 pilares`;

  if (signal.verdict === 'PICK') {
    badges.push({
      text: '✓ Pick',
      bg: '#C8F135',
      border: '#C8F135',
      color: '#090A0D',
      bold: true,
    });
  } else if (signal.verdict === 'MAYBE') {
    badges.push({
      text: 'Valor',
      bg: 'rgba(251, 191, 36, 0.16)',
      border: 'rgba(252, 211, 77, 0.45)',
      color: '#FDE68A',
      bold: true,
    });
  } else {
    badges.push({
      text: 'Skip',
      bg: 'rgba(255, 255, 255, 0.05)',
      border: 'rgba(255, 255, 255, 0.14)',
      color: '#D1D5DB',
    });
  }

  badges.push({
    text: dotsGlyph,
    bg: 'rgba(255, 255, 255, 0.05)',
    border: 'rgba(255, 255, 255, 0.14)',
    color: '#E5E7EB',
  });

  if (signal.injury_shock) {
    badges.push({
      text: 'Bloqueada · injury shock',
      bg: 'rgba(251, 191, 36, 0.14)',
      border: 'rgba(251, 191, 36, 0.40)',
      color: '#FCD34D',
    });
  }

  if (rlmConfirms && !signal.injury_shock && rlmTeam) {
    badges.push({
      text: `RLM · ${rlmTeam}`,
      bg: 'rgba(52, 211, 153, 0.14)',
      border: 'rgba(52, 211, 153, 0.40)',
      color: '#6EE7B7',
    });
  } else if (rlmOpposes && !signal.injury_shock && rlmTeam) {
    badges.push({
      text: `RLM en contra · ${rlmTeam}`,
      bg: 'rgba(244, 63, 94, 0.12)',
      border: 'rgba(251, 113, 133, 0.35)',
      color: '#FECDD3',
    });
  }

  if (sharpConfirms && !signal.injury_shock && sharpTeam) {
    badges.push({
      text: `Sharp · ${sharpTeam}`,
      bg: 'rgba(139, 92, 246, 0.20)',
      border: 'rgba(139, 92, 246, 0.50)',
      color: '#C4B5FD',
    });
  } else if (sharpOpposes && !signal.injury_shock && sharpTeam) {
    badges.push({
      text: `Sharp en contra · ${sharpTeam}`,
      bg: 'rgba(244, 63, 94, 0.12)',
      border: 'rgba(251, 113, 133, 0.35)',
      color: '#FECDD3',
    });
  }

  if (signal.sport === 'NBA' && (signal.home_rest_days === 0 || signal.away_rest_days === 0)) {
    badges.push({
      text: `B2B ${signal.away_rest_days === 0 ? 'visita' : 'local'}${signal.travel_adjustment > 0 ? ' + viaje' : ''}`,
      bg: 'rgba(255, 255, 255, 0.06)',
      border: 'rgba(255, 255, 255, 0.12)',
      color: '#E5E7EB',
    });
  }

  if (signal.weather_total_adjustment < 0) {
    badges.push({
      text: `Clima ${signal.weather_total_adjustment.toFixed(1)} pts`,
      bg: 'rgba(34, 211, 238, 0.12)',
      border: 'rgba(34, 211, 238, 0.35)',
      color: '#A5F3FC',
    });
  }

  y = drawBadgeRow(ctx, badges, contentX, y, contentW, dryRun) + 16;

  // --- 3. Matchup Line + Primary Pick Hero ---
  if (!dryRun) {
    const logoSize = 18;
    let mx = contentX;
    drawTeamLogo(ctx, signal.sport, signal.away_team, logos.get(signal.away_team), mx, y, logoSize);
    mx += logoSize + 6;
    ctx.font = `500 12.5px ${DISPLAY_FONT}`;
    ctx.fillStyle = '#9CA3AF';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    const awayW = ctx.measureText(signal.away_team).width;
    ctx.fillText(signal.away_team, mx, y + logoSize / 2 + 0.5);
    mx += awayW + 7;
    ctx.fillStyle = '#6B7280';
    ctx.fillText('@', mx, y + logoSize / 2 + 0.5);
    mx += ctx.measureText('@').width + 7;
    drawTeamLogo(ctx, signal.sport, signal.home_team, logos.get(signal.home_team), mx, y, logoSize);
    mx += logoSize + 6;
    ctx.fillStyle = '#9CA3AF';
    ctx.fillText(
      truncateText(ctx, signal.home_team, contentX + contentW - mx),
      mx,
      y + logoSize / 2 + 0.5
    );
  }
  y += 26;

  // Primary Pick Row
  const pickRowH = 38;
  if (!dryRun) {
    const edgeStr = `${signal.stat_edge >= 0 ? '+' : ''}${signal.stat_edge.toFixed(2)} pts edge`;
    ctx.font = `700 16px ${MONO_FONT}`;
    const edgeW = ctx.measureText(edgeStr).width;
    ctx.fillStyle = isTier1 ? '#C8F135' : signal.verdict === 'SKIP' ? '#9CA3AF' : '#F3F4F6';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(edgeStr, contentX + contentW, y + pickRowH / 2);

    let px = contentX;
    if (!isTotals) {
      drawTeamLogo(
        ctx,
        signal.sport,
        signal.recommended_team,
        logos.get(signal.recommended_team),
        px,
        y + 1,
        36,
        true
      );
      px += 46;
    }

    const maxPickW = contentX + contentW - edgeW - 14 - px;
    let pickFontSize = 23;
    ctx.font = `700 ${pickFontSize}px ${DISPLAY_FONT}`;
    while (pickFontSize > 16 && ctx.measureText(signal.recommended_side).width > maxPickW) {
      pickFontSize -= 1;
      ctx.font = `700 ${pickFontSize}px ${DISPLAY_FONT}`;
    }
    ctx.fillStyle = signal.verdict === 'SKIP' ? '#9CA3AF' : '#F3F4F6';
    ctx.textAlign = 'left';
    ctx.fillText(truncateText(ctx, signal.recommended_side, maxPickW), px, y + pickRowH / 2);
  }
  y += pickRowH + 6;

  // Contextual subtitle (conflict / pure sharp / skip reason)
  let subtitleText = '';
  let subtitleColor = '#9CA3AF';
  if (rlmOpposes || sharpOpposes) {
    subtitleText = signal.verdict_reason;
    subtitleColor = '#FDE68A';
  } else if (
    signal.confluence_score === 2 &&
    !signal.confluence_pillars.fair_line &&
    signal.verdict !== 'SKIP'
  ) {
    subtitleText = 'Jugada puramente basada en sharp money';
    subtitleColor = '#C4B5FD';
  } else if (signal.verdict === 'SKIP') {
    subtitleText = signal.injury_shock
      ? 'Bloqueada por Injury Shock · No apostar'
      : signal.stat_edge > 0
        ? 'Solo inclinación estadística · No apostar'
        : 'Sin ventaja estadística · No apostar';
    subtitleColor = '#9CA3AF';
  }

  if (subtitleText) {
    ctx.font = `500 12px ${DISPLAY_FONT}`;
    const subLines = wrapLines(ctx, subtitleText, contentW, 2);
    if (!dryRun) {
      ctx.fillStyle = subtitleColor;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      subLines.forEach((line, idx) => {
        ctx.fillText(line, contentX, y + idx * 16);
      });
    }
    y += subLines.length * 16 + 8;
  } else {
    y += 6;
  }

  // --- 4. Strip 1: Línea Real / Book / Mov. Línea ---
  const strip1H = 60;
  if (!dryRun) {
    fillStrokeRounded(
      ctx,
      contentX,
      y,
      contentW,
      strip1H,
      14,
      'rgba(255, 255, 255, 0.025)',
      'rgba(255, 255, 255, 0.07)',
      1
    );
    const colW = (contentW - 28) / 3;
    const items = [
      { label: 'LÍNEA REAL', value: formatLine(signal.side_fair_line), color: '#C8F135' },
      { label: signal.bookmaker.toUpperCase(), value: formatLine(signal.side_market_line), color: '#F3F4F6' },
      {
        label: 'MOV. LÍNEA',
        value: `${signal.line_move > 0 ? '+' : ''}${signal.line_move.toFixed(1)} pts`,
        color: '#F3F4F6',
      },
    ];
    items.forEach((item, i) => {
      const cx = contentX + 14 + i * colW;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.font = `600 9.5px ${MONO_FONT}`;
      ctx.fillStyle = '#9CA3AF';
      ctx.fillText(truncateText(ctx, item.label, colW - 8), cx, y + 12);
      ctx.font = `700 16px ${MONO_FONT}`;
      ctx.fillStyle = item.color;
      ctx.fillText(item.value, cx, y + 29);
    });
  }
  y += strip1H + 10;

  // --- 5. Primary Edge + Single Stake + Secondary Model Estimates ---
  const stakeLabel =
    signal.verdict !== 'SKIP' && signal.stake_units > 0
      ? `Stake ${formatStakeUnits(signal.stake_units)}`
      : 'Sin apuesta';
  const kellyNoteText =
    signal.verdict === 'SKIP' || signal.stake_units <= 0
      ? ''
      : signal.kelly_units > signal.stake_units + 0.005
        ? `¼ Kelly = ${signal.kelly_units.toFixed(2)}u, tope aplicado ${formatStakeUnits(signal.stake_units)}`
        : signal.kelly_units > 0
          ? `¼ Kelly = ${signal.kelly_units.toFixed(2)}u`
          : '';
  const strip2H = kellyNoteText ? 92 : 76;
  if (!dryRun) {
    fillStrokeRounded(
      ctx,
      contentX,
      y,
      contentW,
      strip2H,
      14,
      'rgba(9, 10, 13, 0.65)',
      'rgba(255, 255, 255, 0.08)',
      1
    );
    const evPositive = signal.ev_pct > 0 && signal.verdict !== 'SKIP';

    // Left: Single Stake
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.font = `500 10.5px ${DISPLAY_FONT}`;
    ctx.fillStyle = '#9CA3AF';
    ctx.fillText('Stake recomendado', contentX + 14, y + 11);
    ctx.font = `700 18px ${MONO_FONT}`;
    ctx.fillStyle = '#F3F4F6';
    ctx.fillText(stakeLabel, contentX + 14, y + 27);

    // Right: Prob & EV (estimado por el modelo)
    ctx.textAlign = 'right';
    ctx.font = `500 10.5px ${DISPLAY_FONT}`;
    ctx.fillStyle = '#9CA3AF';
    ctx.fillText('Estimado por el modelo', contentX + contentW - 14, y + 11);
    ctx.font = `600 12.5px ${MONO_FONT}`;
    ctx.fillStyle = evPositive ? '#34D399' : '#D1D5DB';
    ctx.fillText(
      `Prob. ${signal.cover_prob_pct.toFixed(1)}% · EV ${signal.ev_pct >= 0 ? '+' : ''}${signal.ev_pct.toFixed(1)}%`,
      contentX + contentW - 14,
      y + 29
    );
    ctx.font = `500 10.5px ${MONO_FONT}`;
    ctx.fillStyle = '#9CA3AF';
    ctx.fillText(
      `Impl. ${signal.implied_prob_pct.toFixed(1)}% · Momio ${formatOdds(signal.side_odds)}`,
      contentX + contentW - 14,
      y + 49
    );

    if (kellyNoteText) {
      ctx.textAlign = 'left';
      ctx.font = `500 10.5px ${MONO_FONT}`;
      ctx.fillStyle = '#9CA3AF';
      ctx.fillText(kellyNoteText, contentX + 14, y + 68);
    }
  }
  y += strip2H + 12;

  // --- 6. Comparativa 3 Pilares (Ambos lados) ---
  const sides = signal.sides ?? [];
  if (sides.length > 0) {
    const sideRowH = 60;
    const boxH = 36 + sides.length * sideRowH + (sides.length - 1) * 8 + 12;

    if (!dryRun) {
      fillStrokeRounded(
        ctx,
        contentX,
        y,
        contentW,
        boxH,
        16,
        'rgba(9, 10, 13, 0.65)',
        'rgba(255, 255, 255, 0.07)',
        1
      );

      ctx.textBaseline = 'top';
      ctx.textAlign = 'left';
      ctx.font = `600 10px ${MONO_FONT}`;
      ctx.fillStyle = '#9CA3AF';
      ctx.fillText('COMPARATIVA 3 PILARES (AMBOS LADOS)', contentX + 14, y + 12);

      ctx.textAlign = 'right';
      ctx.font = `700 11px ${MONO_FONT}`;
      ctx.fillStyle =
        signal.verdict === 'PICK'
          ? '#C8F135'
          : signal.verdict === 'MAYBE'
            ? '#FDE68A'
            : '#9CA3AF';
      ctx.fillText(signal.confluence_label, contentX + contentW - 14, y + 11);

      let sy = y + 34;
      sides.forEach((side, idx) => {
        const isLeader = idx === 0 && side.score > 0;
        const shortName = isTotals ? side.team : side.team.split(' ').slice(-1)[0];
        const rowBg =
          side.score === 3
            ? 'rgba(200, 241, 53, 0.08)'
            : side.score === 2
              ? 'rgba(139, 92, 246, 0.09)'
              : isLeader
                ? 'rgba(255, 255, 255, 0.03)'
                : 'rgba(255, 255, 255, 0.01)';
        const rowStroke =
          side.score === 3
            ? 'rgba(200, 241, 53, 0.42)'
            : side.score === 2
              ? 'rgba(139, 92, 246, 0.45)'
              : isLeader
                ? 'rgba(255, 255, 255, 0.11)'
                : 'rgba(255, 255, 255, 0.05)';

        fillStrokeRounded(ctx, contentX + 12, sy, contentW - 24, sideRowH, 11, rowBg, rowStroke, 1);

        // Side Row 1: logo + team line + fair line + score pill
        let sx = contentX + 22;
        if (!isTotals) {
          drawTeamLogo(ctx, signal.sport, side.team, logos.get(side.team), sx, sy + 8, 16);
          sx += 22;
        }
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.font = `700 12.5px ${DISPLAY_FONT}`;
        ctx.fillStyle = '#F3F4F6';
        const teamLine = `${shortName} ${formatLine(side.market_line)}`;
        ctx.fillText(teamLine, sx, sy + 16);
        sx += ctx.measureText(teamLine).width + 8;

        ctx.font = `500 10.5px ${MONO_FONT}`;
        ctx.fillStyle = '#9CA3AF';
        ctx.fillText(`Línea Real ${formatLine(side.fair_line)}`, sx, sy + 16);

        // Score pill
        const scoreStr = `${side.score}/3`;
        const scoreBg =
          side.score === 3
            ? '#C8F135'
            : side.score === 2
              ? 'rgba(139, 92, 246, 0.28)'
              : 'rgba(255, 255, 255, 0.06)';
        const scoreBorder =
          side.score === 2 ? 'rgba(139, 92, 246, 0.55)' : 'transparent';
        const scoreColor =
          side.score === 3 ? '#090A0D' : side.score === 2 ? '#DDD6FE' : '#9CA3AF';
        fillStrokeRounded(
          ctx,
          contentX + contentW - 50,
          sy + 7,
          30,
          18,
          6,
          scoreBg,
          scoreBorder,
          1
        );
        ctx.font = `700 10px ${MONO_FONT}`;
        ctx.fillStyle = scoreColor;
        ctx.textAlign = 'center';
        ctx.fillText(scoreStr, contentX + contentW - 35, sy + 16.5);

        // Side Row 2: 3 pillar mini-chips + % tkts / % $
        const edgeVal = side.edge_pts;
        const fairChip: BadgeSpec = side.pillars.fair_line
          ? {
              text: `✓ Línea Real (+${edgeVal.toFixed(1)})`,
              bg: 'rgba(200, 241, 53, 0.13)',
              border: 'rgba(200, 241, 53, 0.42)',
              color: '#C8F135',
            }
          : edgeVal > 0.05
            ? {
                text: `~ Leve (+${edgeVal.toFixed(1)})`,
                bg: 'rgba(255, 255, 255, 0.05)',
                border: 'rgba(255, 255, 255, 0.14)',
                color: '#D1D5DB',
              }
            : edgeVal < -0.05
              ? {
                  text: `✗ En contra (${edgeVal.toFixed(1)})`,
                  bg: 'rgba(244, 63, 94, 0.10)',
                  border: 'rgba(251, 113, 133, 0.30)',
                  color: '#FDA4AF',
                }
              : {
                  text: '○ Neutro',
                  bg: 'transparent',
                  border: 'rgba(255, 255, 255, 0.08)',
                  color: '#6B7280',
                };

        const miniChips: BadgeSpec[] = [
          fairChip,
          {
            text: `${side.pillars.sharp_money ? '✓' : '○'} Sharp`,
            bg: side.pillars.sharp_money ? 'rgba(139, 92, 246, 0.22)' : 'transparent',
            border: side.pillars.sharp_money
              ? 'rgba(139, 92, 246, 0.50)'
              : 'rgba(255, 255, 255, 0.08)',
            color: side.pillars.sharp_money ? '#C4B5FD' : '#6B7280',
          },
          {
            text: `${side.pillars.rlm ? '✓' : '○'} RLM`,
            bg: side.pillars.rlm ? 'rgba(200, 241, 53, 0.13)' : 'transparent',
            border: side.pillars.rlm
              ? 'rgba(200, 241, 53, 0.42)'
              : 'rgba(255, 255, 255, 0.08)',
            color: side.pillars.rlm ? '#C8F135' : '#6B7280',
          },
        ];

        let cx = contentX + 22;
        const chipY = sy + 33;
        for (const chip of miniChips) {
          ctx.font = `600 9.5px ${MONO_FONT}`;
          const cw = ctx.measureText(chip.text).width + 12;
          fillStrokeRounded(ctx, cx, chipY, cw, 18, 5, chip.bg, chip.border, 1);
          ctx.fillStyle = chip.color;
          ctx.textAlign = 'left';
          ctx.textBaseline = 'middle';
          ctx.fillText(chip.text, cx + 6, chipY + 9.5);
          cx += cw + 5;
        }

        if (side.bets_pct !== null) {
          const splitTxt = `${side.bets_pct.toFixed(0)}% tkts · ${(side.money_pct ?? side.bets_pct).toFixed(0)}% $`;
          ctx.font = `600 10px ${MONO_FONT}`;
          ctx.fillStyle = side.pillars.sharp_money ? '#C4B5FD' : '#9CA3AF';
          ctx.textAlign = 'right';
          ctx.textBaseline = 'middle';
          ctx.fillText(splitTxt, contentX + contentW - 22, chipY + 9.5);
        }

        sy += sideRowH + 8;
      });
    }

    y += boxH + 12;
  }

  // --- 7. Moneyline · Sim. Conjunta 10k ---
  if (signal.moneyline) {
    const ml = signal.moneyline;
    const mlH = 92;
    if (!dryRun) {
      fillStrokeRounded(
        ctx,
        contentX,
        y,
        contentW,
        mlH,
        16,
        'rgba(9, 10, 13, 0.60)',
        'rgba(255, 255, 255, 0.07)',
        1
      );

      ctx.textBaseline = 'top';
      ctx.textAlign = 'left';
      ctx.font = `600 10px ${MONO_FONT}`;
      ctx.fillStyle = '#9CA3AF';
      ctx.fillText('MONEYLINE · SIMULADO 10,000 VECES', contentX + 14, y + 11);

      ctx.textAlign = 'right';
      ctx.fillText(
        `Marcador est. ${ml.projected_away_pts.toFixed(0)}–${ml.projected_home_pts.toFixed(0)}`,
        contentX + contentW - 14,
        y + 11
      );

      // Away side (left)
      const awayShort = signal.away_team.split(' ').slice(-1)[0];
      drawTeamLogo(
        ctx,
        signal.sport,
        signal.away_team,
        logos.get(signal.away_team),
        contentX + 14,
        y + 30,
        18
      );
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.font = `600 12.5px ${DISPLAY_FONT}`;
      ctx.fillStyle = '#F3F4F6';
      ctx.fillText(awayShort, contentX + 38, y + 39);
      const awayShortW = ctx.measureText(awayShort).width;
      ctx.font = `700 12.5px ${MONO_FONT}`;
      ctx.fillStyle = '#38BDF8';
      ctx.fillText(`${ml.away_win_prob_pct.toFixed(0)}%`, contentX + 44 + awayShortW, y + 39);

      if (ml.away_market_odds !== null) {
        ctx.font = `500 10.5px ${MONO_FONT}`;
        ctx.fillStyle = '#9CA3AF';
        const mlTxt = `ML ${formatOdds(ml.away_market_odds)}`;
        ctx.fillText(mlTxt, contentX + 14, y + 58);
        if (ml.away_ev_pct !== null && ml.away_ev_pct > 2) {
          const mlTxtW = ctx.measureText(mlTxt).width;
          ctx.font = `600 10.5px ${MONO_FONT}`;
          ctx.fillStyle = '#D1D5DB';
          ctx.fillText(`+${ml.away_ev_pct.toFixed(1)}% EV`, contentX + 20 + mlTxtW, y + 58);
        }
      }

      // Home side (right)
      const homeShort = signal.home_team.split(' ').slice(-1)[0];
      drawTeamLogo(
        ctx,
        signal.sport,
        signal.home_team,
        logos.get(signal.home_team),
        contentX + contentW - 32,
        y + 30,
        18
      );
      ctx.textAlign = 'right';
      ctx.font = `600 12.5px ${DISPLAY_FONT}`;
      ctx.fillStyle = '#F3F4F6';
      ctx.fillText(homeShort, contentX + contentW - 38, y + 39);
      const homeShortW = ctx.measureText(homeShort).width;
      ctx.font = `700 12.5px ${MONO_FONT}`;
      ctx.fillStyle = '#FB923C';
      ctx.fillText(
        `${ml.home_win_prob_pct.toFixed(0)}%`,
        contentX + contentW - 44 - homeShortW,
        y + 39
      );

      if (ml.home_market_odds !== null) {
        ctx.font = `500 10.5px ${MONO_FONT}`;
        ctx.fillStyle = '#9CA3AF';
        const mlTxt = `ML ${formatOdds(ml.home_market_odds)}`;
        ctx.fillText(mlTxt, contentX + contentW - 14, y + 58);
        if (ml.home_ev_pct !== null && ml.home_ev_pct > 2) {
          const mlTxtW = ctx.measureText(mlTxt).width;
          ctx.font = `600 10.5px ${MONO_FONT}`;
          ctx.fillStyle = '#D1D5DB';
          ctx.fillText(
            `+${ml.home_ev_pct.toFixed(1)}% EV`,
            contentX + contentW - 20 - mlTxtW,
            y + 58
          );
        }
      }

      // Split bar (sky blue away vs coral orange home)
      const barX = contentX + 14;
      const barY = y + 74;
      const barW = contentW - 28;
      const barH = 8;
      fillStrokeRounded(ctx, barX, barY, barW, barH, 4, '#090A0D');
      const awayW = Math.max(0, Math.min(barW, (barW * ml.away_win_prob_pct) / 100));
      const awayLeads = ml.away_win_prob_pct >= ml.home_win_prob_pct;
      ctx.save();
      roundRectPath(ctx, barX, barY, barW, barH, 4);
      ctx.clip();
      ctx.fillStyle = awayLeads ? '#38BDF8' : 'rgba(56, 189, 248, 0.75)';
      ctx.fillRect(barX, barY, Math.max(0, awayW - 1), barH);
      ctx.fillStyle = !awayLeads ? '#FB923C' : 'rgba(251, 146, 60, 0.75)';
      ctx.fillRect(barX + awayW + 1, barY, Math.max(0, barW - awayW - 1), barH);
      ctx.restore();
    }
    y += mlH + 12;
  }

  // --- 8. Public vs Money Splits Bar ---
  if (sideBets !== null || sideMoney !== null) {
    const safeBets = sideBets ?? 50;
    const safeMoney = sideMoney ?? safeBets;
    const diff = Number((safeMoney - safeBets).toFixed(1));
    const oppShort = opponentTeam.split(' ').slice(-1)[0];
    const oppDiff =
      oppMoney !== null && oppBets !== null ? Number((oppMoney - oppBets).toFixed(0)) : null;
    const showOppLine = sharpOpposes && oppBets !== null && oppMoney !== null;
    const splitH = showOppLine ? 120 : 98;

    if (!dryRun) {
      fillStrokeRounded(
        ctx,
        contentX,
        y,
        contentW,
        splitH,
        16,
        'rgba(9, 10, 13, 0.60)',
        'rgba(255, 255, 255, 0.07)',
        1
      );

      ctx.textBaseline = 'top';
      ctx.textAlign = 'left';
      ctx.font = `600 10px ${MONO_FONT}`;
      ctx.fillStyle = '#9CA3AF';
      ctx.fillText(
        `CONSENSO EN ${signal.recommended_team.split(' ').slice(-1)[0].toUpperCase()}`,
        contentX + 14,
        y + 12
      );

      const statusText = sharpConfirms
        ? `+${diff.toFixed(0)}% Sharp a favor`
        : sharpOpposes
          ? `Sharp en ${oppShort} (${oppDiff !== null ? `+${oppDiff}%` : 'en contra'})`
          : `${diff > 0 ? '+' : ''}${diff.toFixed(0)}% Dinero vs Tickets`;
      ctx.textAlign = 'right';
      ctx.font = `700 10.5px ${MONO_FONT}`;
      ctx.fillStyle = sharpConfirms ? '#C4B5FD' : sharpOpposes ? '#FDE68A' : '#9CA3AF';
      ctx.fillText(statusText, contentX + contentW - 14, y + 11.5);

      const barX = contentX + 14;
      const barW = contentW - 28;

      // % Tickets
      ctx.textAlign = 'left';
      ctx.font = `500 11px ${DISPLAY_FONT}`;
      ctx.fillStyle = '#9CA3AF';
      ctx.fillText('% Tickets (Público)', barX, y + 33);
      ctx.textAlign = 'right';
      ctx.font = `600 11px ${MONO_FONT}`;
      ctx.fillStyle = '#F3F4F6';
      ctx.fillText(`${safeBets.toFixed(0)}%`, barX + barW, y + 33);
      fillStrokeRounded(ctx, barX, y + 49, barW, 7, 4, 'rgba(255, 255, 255, 0.08)');
      fillStrokeRounded(
        ctx,
        barX,
        y + 49,
        Math.max(6, (barW * Math.min(100, Math.max(0, safeBets))) / 100),
        7,
        4,
        '#6B7280'
      );

      // % Money
      ctx.textAlign = 'left';
      ctx.font = `500 11px ${DISPLAY_FONT}`;
      ctx.fillStyle = '#F3F4F6';
      ctx.fillText('% Dinero (Handle)', barX, y + 65);
      ctx.textAlign = 'right';
      ctx.font = `700 11px ${MONO_FONT}`;
      ctx.fillStyle = sharpConfirms ? '#C4B5FD' : '#F3F4F6';
      ctx.fillText(`${safeMoney.toFixed(0)}%`, barX + barW, y + 65);
      fillStrokeRounded(ctx, barX, y + 81, barW, 7, 4, 'rgba(255, 255, 255, 0.08)');
      const moneyFill = sharpConfirms ? '#8B5CF6' : 'rgba(243, 244, 246, 0.68)';
      fillStrokeRounded(
        ctx,
        barX,
        y + 81,
        Math.max(6, (barW * Math.min(100, Math.max(0, safeMoney))) / 100),
        7,
        4,
        moneyFill
      );

      if (showOppLine) {
        ctx.textAlign = 'left';
        ctx.font = `500 10.5px ${MONO_FONT}`;
        ctx.fillStyle = 'rgba(253, 230, 138, 0.9)';
        ctx.fillText(
          truncateText(
            ctx,
            `Dinero profesional en ${opponentTeam}: ${oppBets.toFixed(0)}% Tickets · ${oppMoney.toFixed(0)}% Dinero`,
            barW
          ),
          barX,
          y + 98
        );
      }
    }
    y += splitH + 12;
  }

  // --- 9. Key Injuries Grouped by Team (zero truncation) ---
  const awayKey = signal.away_injuries.filter((i) => i.impact_points >= 0.55).slice(0, 3);
  const homeKey = signal.home_injuries.filter((i) => i.impact_points >= 0.55).slice(0, 3);
  if (hasInjuryFlag && (awayKey.length > 0 || homeKey.length > 0)) {
    const awayAbbr =
      getTeamBranding(signal.sport, signal.away_team)?.abbr ?? signal.away_team.slice(0, 3).toUpperCase();
    const homeAbbr =
      getTeamBranding(signal.sport, signal.home_team)?.abbr ?? signal.home_team.slice(0, 3).toUpperCase();
    const injLines: string[] = [];
    ctx.font = `500 11px ${DISPLAY_FONT}`;
    if (awayKey.length > 0) {
      const txt = `${awayAbbr}: ${awayKey
        .map((inj) => `${inj.player_name} (${inj.position ? `${inj.position} · ` : ''}${inj.status})`)
        .join(', ')}`;
      injLines.push(...wrapLines(ctx, txt, contentW - 24, 2));
    }
    if (homeKey.length > 0) {
      const txt = `${homeAbbr}: ${homeKey
        .map((inj) => `${inj.player_name} (${inj.position ? `${inj.position} · ` : ''}${inj.status})`)
        .join(', ')}`;
      injLines.push(...wrapLines(ctx, txt, contentW - 24, 2));
    }
    const injH = 28 + injLines.length * 16 + 8;

    if (!dryRun) {
      fillStrokeRounded(
        ctx,
        contentX,
        y,
        contentW,
        injH,
        12,
        'rgba(244, 63, 94, 0.08)',
        'rgba(251, 113, 133, 0.28)',
        1
      );
      ctx.textBaseline = 'top';
      ctx.textAlign = 'left';
      ctx.font = `600 10.5px ${DISPLAY_FONT}`;
      ctx.fillStyle = '#FECDD3';
      ctx.fillText('Bajas clave por equipo', contentX + 12, y + 9);

      ctx.textAlign = 'right';
      ctx.font = `600 10.5px ${MONO_FONT}`;
      ctx.fillText(
        `Ajuste ${signal.injury_adjustment >= 0 ? '+' : ''}${signal.injury_adjustment.toFixed(1)} pts`,
        contentX + contentW - 12,
        y + 9
      );

      ctx.textAlign = 'left';
      ctx.font = `500 11px ${DISPLAY_FONT}`;
      ctx.fillStyle = '#E5E7EB';
      injLines.forEach((line, idx) => {
        ctx.fillText(line, contentX + 12, y + 28 + idx * 16);
      });
    }
    y += injH + 12;
  }

  // --- 10. Branded Footer Watermark ---
  if (!dryRun) {
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(contentX, y + 2);
    ctx.lineTo(contentX + contentW, y + 2);
    ctx.stroke();

    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.font = `700 11px ${MONO_FONT}`;
    ctx.fillStyle = '#C8F135';
    ctx.fillText('EDGE.QUANT', contentX, y + 20);

    ctx.textAlign = 'right';
    ctx.font = `500 10.5px ${MONO_FONT}`;
    ctx.fillStyle = '#9CA3AF';
    ctx.fillText(SITE_LABEL, contentX + contentW, y + 20);
  }
  y += 30;

  return y + INNER_PAD + OUTER_PAD;
}

export async function renderSignalCardBlob(signal: ActiveSignal): Promise<{
  blob: Blob;
  filename: string;
}> {
  // Wait briefly for web fonts so typography matches the live UI
  if (typeof document !== 'undefined' && 'fonts' in document) {
    await Promise.race([
      document.fonts.ready,
      new Promise<void>((resolve) => window.setTimeout(resolve, 450)),
    ]);
  }

  // Fetch unique team logos in parallel (CORS-safe, with graceful monogram fallback)
  const teamNames = Array.from(
    new Set([
      signal.away_team,
      signal.home_team,
      ...(signal.market === 'spreads' ? [signal.recommended_team] : []),
    ])
  );
  const logoEntries = await Promise.all(
    teamNames.map(async (team) => [team, await loadTeamLogoImage(signal.sport, team)] as const)
  );
  const logos = new Map<string, HTMLImageElement | null>(logoEntries);

  // Measure pass to compute exact card height
  const measureCanvas = document.createElement('canvas');
  measureCanvas.width = CARD_WIDTH;
  measureCanvas.height = 100;
  const measureCtx = measureCanvas.getContext('2d');
  if (!measureCtx) {
    throw new Error('No se pudo inicializar el lienzo 2D');
  }
  const exactHeight = Math.ceil(drawSignalCardLayout(measureCtx, signal, logos, true));

  // Retina 2x render pass
  const canvas = document.createElement('canvas');
  canvas.width = CARD_WIDTH * SCALE;
  canvas.height = exactHeight * SCALE;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('No se pudo inicializar el lienzo 2D');
  }
  ctx.scale(SCALE, SCALE);
  drawSignalCardLayout(ctx, signal, logos, false, exactHeight);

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
  const marketSlug = signal.market === 'totals' ? 'ou' : 'spread';
  const filename = `edge-quant-${signal.sport.toLowerCase()}-${awaySlug}-vs-${homeSlug}-${marketSlug}.png`;

  return { blob, filename };
}

export async function shareOrDownloadSignalCard(
  signal: ActiveSignal
): Promise<ShareCardOutcome> {
  const { blob, filename } = await renderSignalCardBlob(signal);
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
        title: `EDGE.QUANT · ${signal.recommended_side}`,
      });
      return 'shared';
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        return 'cancelled';
      }
      // Fall through to PNG download if native share sheet isn't permitted
    }
  }

  // Fallback (desktop or browsers without file sharing): download the PNG directly
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.rel = 'noopener';
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  window.setTimeout(() => URL.revokeObjectURL(url), 1500);

  return 'downloaded';
}

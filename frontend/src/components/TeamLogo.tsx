import { useState } from 'react';
import type { Sport } from '../types';
import { getTeamBranding } from '../utils/teamLogos';

interface TeamLogoProps {
  sport: Sport;
  team: string;
  size?: number;
  lazy?: boolean;
  priority?: 'high' | 'low';
  framed?: boolean;
  deferLoad?: boolean;
  className?: string;
}

type LogoStage = 'svg' | 'dark' | 'default' | 'fallback';

export function TeamLogo({
  sport,
  team,
  size = 24,
  lazy = false,
  priority,
  deferLoad = false,
  className = '',
}: TeamLogoProps) {
  const branding = getTeamBranding(sport, team);
  const [stageState, setStageState] = useState<{
    urlKey: string;
    stage: LogoStage;
  }>({ urlKey: '', stage: 'svg' });
  // Texto antes que assets: la insignia con la abreviatura se pinta al instante y el
  // logo aparece encima solo cuando terminó de cargar (nunca un hueco en blanco).
  const [loadedSrc, setLoadedSrc] = useState<string | null>(null);

  if (!branding) return null;

  const stage: LogoStage = stageState.urlKey === branding.svgUrl ? stageState.stage : 'svg';
  const src =
    stage === 'svg'
      ? branding.svgUrl
      : stage === 'dark'
        ? branding.logoUrl
        : branding.fallbackUrl;

  const handleError = () => {
    if (deferLoad) return;
    setStageState((prev) => {
      const current: LogoStage = prev.urlKey === branding.svgUrl ? prev.stage : 'svg';
      const next: LogoStage =
        current === 'svg' ? 'dark' : current === 'dark' ? 'default' : 'fallback';
      return {
        urlKey: branding.svgUrl,
        stage: next,
      };
    });
  };

  if (stage === 'fallback') {
    return (
      <span
        aria-hidden="true"
        style={{
          width: size,
          height: size,
          borderColor: `${branding.color}80`,
          backgroundColor: `${branding.color}26`,
        }}
        className={`team-logo-badge mono-nums inline-flex shrink-0 items-center justify-center rounded-full border text-caption font-bold ${className}`}
      >
        {branding.abbr.slice(0, 3)}
      </span>
    );
  }

  // Never combine fetchPriority="high" with loading="lazy" (optimize-image-priority)
  const useLazy = lazy && priority !== 'high';
  const fetchPriorityProp =
    priority === 'high' ? 'high' : priority === 'low' && !useLazy ? 'low' : undefined;

  // Crisp frameless official vector logo with theme-aware subtle shadow/halo
  const dropShadow = branding.darkEmblem
    ? 'var(--logo-shadow-dark)'
    : 'var(--logo-shadow)';

  const isLoaded = !deferLoad && loadedSrc === src;
  // Escala tipográfica del sistema (mín. 11 px): caption en logos chicos, small en grandes.
  const badgeTextClass = size >= 40 ? 'text-small' : 'text-caption';

  return (
    <span
      aria-hidden="true"
      style={{ width: size, height: size }}
      className={`team-logo relative inline-flex shrink-0 items-center justify-center ${className}`}
    >
      {!isLoaded && (
        <span
          style={{
            borderColor: `${branding.color}80`,
            backgroundColor: `${branding.color}26`,
          }}
          className={`team-logo-badge mono-nums absolute inset-0 inline-flex items-center justify-center rounded-full border leading-none font-bold ${badgeTextClass}`}
        >
          {/* Logos chicos (< 26 px, junto al nombre completo): inicial; grandes: abreviatura. */}
          {size < 26 ? branding.abbr.slice(0, 1) : branding.abbr.slice(0, 3)}
        </span>
      )}
      <img
        src={deferLoad ? undefined : src}
        alt=""
        aria-hidden="true"
        data-logo-sport={sport}
        data-logo-team={team}
        width={size}
        height={size}
        loading={useLazy ? 'lazy' : undefined}
        fetchPriority={fetchPriorityProp}
        decoding="async"
        onError={handleError}
        onLoad={() => setLoadedSrc(src)}
        data-loaded={isLoaded ? 'true' : 'false'}
        className="team-logo-img relative h-full w-full shrink-0 object-contain select-none"
        style={{ filter: dropShadow }}
      />
    </span>
  );
}

interface MatchupLogosProps {
  sport: Sport;
  awayTeam: string;
  homeTeam: string;
  size?: number;
  priority?: 'high' | 'low';
  deferLoad?: boolean;
}

export function MatchupLogos({
  sport,
  awayTeam,
  homeTeam,
  size = 28,
  priority,
  deferLoad = false,
}: MatchupLogosProps) {
  return (
    <span aria-hidden="true" className="inline-flex shrink-0 items-center gap-1.5">
      <TeamLogo sport={sport} team={awayTeam} size={size} priority={priority} deferLoad={deferLoad} />
      <span className="text-caption font-semibold text-[#6B7280]">@</span>
      <TeamLogo sport={sport} team={homeTeam} size={size} priority={priority} deferLoad={deferLoad} />
    </span>
  );
}

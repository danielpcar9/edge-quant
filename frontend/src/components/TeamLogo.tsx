import { useState } from 'react';
import { getTeamBranding } from '../utils/teamLogos';

interface TeamLogoProps {
  sport: 'NFL' | 'NBA';
  team: string;
  size?: number;
  lazy?: boolean;
  priority?: 'high' | 'low';
  framed?: boolean;
  className?: string;
}

type LogoStage = 'svg' | 'dark' | 'default' | 'fallback';

export function TeamLogo({
  sport,
  team,
  size = 24,
  lazy = false,
  priority,
  className = '',
}: TeamLogoProps) {
  const branding = getTeamBranding(sport, team);
  const [stageState, setStageState] = useState<{
    urlKey: string;
    stage: LogoStage;
  }>({ urlKey: '', stage: 'svg' });

  if (!branding) return null;

  const stage: LogoStage = stageState.urlKey === branding.svgUrl ? stageState.stage : 'svg';
  const src =
    stage === 'svg'
      ? branding.svgUrl
      : stage === 'dark'
        ? branding.logoUrl
        : branding.fallbackUrl;

  const handleError = () => {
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
        className={`mono-nums inline-flex shrink-0 items-center justify-center rounded-full border text-[10px] font-bold text-[#F3F4F6] ${className}`}
      >
        {branding.abbr.slice(0, 3)}
      </span>
    );
  }

  // Never combine fetchPriority="high" with loading="lazy" (optimize-image-priority)
  const useLazy = lazy && priority !== 'high';
  const fetchPriorityProp =
    priority === 'high' ? 'high' : priority === 'low' && !useLazy ? 'low' : undefined;

  // Crisp frameless official vector logo with subtle halo for dark-emblem teams
  const dropShadow = branding.darkEmblem
    ? 'drop-shadow(0 0 1px rgba(255, 255, 255, 0.55)) drop-shadow(0 2px 5px rgba(0, 0, 0, 0.45))'
    : 'drop-shadow(0 2px 5px rgba(0, 0, 0, 0.42))';

  return (
    <span
      aria-hidden="true"
      style={{ width: size, height: size }}
      className={`inline-flex shrink-0 items-center justify-center ${className}`}
    >
      <img
        src={src}
        alt=""
        aria-hidden="true"
        width={size}
        height={size}
        loading={useLazy ? 'lazy' : undefined}
        fetchPriority={fetchPriorityProp}
        decoding="async"
        onError={handleError}
        className="h-full w-full shrink-0 object-contain select-none"
        style={{ filter: dropShadow }}
      />
    </span>
  );
}

interface MatchupLogosProps {
  sport: 'NFL' | 'NBA';
  awayTeam: string;
  homeTeam: string;
  size?: number;
  priority?: 'high' | 'low';
}

export function MatchupLogos({
  sport,
  awayTeam,
  homeTeam,
  size = 28,
  priority,
}: MatchupLogosProps) {
  return (
    <span aria-hidden="true" className="inline-flex shrink-0 items-center gap-1.5">
      <TeamLogo sport={sport} team={awayTeam} size={size} priority={priority} />
      <span className="text-[10px] font-semibold text-[#6B7280]">@</span>
      <TeamLogo sport={sport} team={homeTeam} size={size} priority={priority} />
    </span>
  );
}

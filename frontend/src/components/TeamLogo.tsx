import { useState } from 'react';
import { getTeamBranding } from '../utils/teamLogos';

interface TeamLogoProps {
  sport: 'NFL' | 'NBA';
  team: string;
  size?: number;
  lazy?: boolean;
  framed?: boolean;
  className?: string;
}

export function TeamLogo({
  sport,
  team,
  size = 20,
  lazy = false,
  framed = false,
  className = '',
}: TeamLogoProps) {
  const branding = getTeamBranding(sport, team);
  const [stageState, setStageState] = useState<{
    urlKey: string;
    stage: 'dark' | 'default' | 'fallback';
  }>({ urlKey: '', stage: 'dark' });

  if (!branding) return null;

  const stage = stageState.urlKey === branding.logoUrl ? stageState.stage : 'dark';
  const imgSize = framed ? Math.max(14, size - 6) : size;
  const src = stage === 'dark' ? branding.logoUrl : branding.fallbackUrl;

  const handleError = () => {
    setStageState((prev) => {
      const current = prev.urlKey === branding.logoUrl ? prev.stage : 'dark';
      return {
        urlKey: branding.logoUrl,
        stage: current === 'dark' ? 'default' : 'fallback',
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
        className={`mono-nums inline-flex shrink-0 items-center justify-center rounded-full border text-[9px] font-bold text-[#F3F4F6] ${className}`}
      >
        {branding.abbr.slice(0, 3)}
      </span>
    );
  }

  const imgEl = (
    <img
      src={src}
      alt=""
      aria-hidden="true"
      width={imgSize}
      height={imgSize}
      loading={lazy ? 'lazy' : undefined}
      decoding="async"
      onError={handleError}
      className="shrink-0 object-contain select-none"
      style={{ width: imgSize, height: imgSize }}
    />
  );

  if (!framed) {
    return <span className={`inline-flex shrink-0 items-center justify-center ${className}`}>{imgEl}</span>;
  }

  return (
    <span
      aria-hidden="true"
      style={{ width: size, height: size }}
      className={`inline-flex shrink-0 items-center justify-center rounded-xl border border-white/[0.08] bg-white/[0.04] p-0.5 ${className}`}
    >
      {imgEl}
    </span>
  );
}

interface MatchupLogosProps {
  sport: 'NFL' | 'NBA';
  awayTeam: string;
  homeTeam: string;
  size?: number;
}

export function MatchupLogos({
  sport,
  awayTeam,
  homeTeam,
  size = 24,
}: MatchupLogosProps) {
  return (
    <span aria-hidden="true" className="inline-flex shrink-0 items-center -space-x-1.5">
      <TeamLogo
        sport={sport}
        team={awayTeam}
        size={size}
        framed
        className="bg-[#161922] ring-2 ring-[#12141A]"
      />
      <TeamLogo
        sport={sport}
        team={homeTeam}
        size={size}
        framed
        className="bg-[#161922] ring-2 ring-[#12141A]"
      />
    </span>
  );
}

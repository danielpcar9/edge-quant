import type { ActiveSignal, Sport, TeamMatchupStats } from '../types';

/** Display format of a matchup stat value. */
export type MatchupFormat = 'pct' | 'dec1' | 'dec2' | 'signed2';

export interface MatchupMetric {
  key: string;
  label: string;
  format: MatchupFormat;
}

export interface MatchupGroup {
  id: string;
  label: string;
  metrics: MatchupMetric[];
}

/**
 * Metric registry per sport (same keys as `ingestors/matchup_stats.py`). Purely informational:
 * none of these stats feeds the fair line, thresholds or guards.
 */
export const MATCHUP_GROUPS: Record<Sport, MatchupGroup[]> = {
  NFL: [
    {
      id: 'general',
      label: 'General',
      metrics: [
        { key: 'epa_play', label: 'EPA por jugada', format: 'signed2' },
        { key: 'success_rate', label: 'Tasa de éxito', format: 'pct' },
        { key: 'yards_per_play', label: 'Yardas por jugada', format: 'dec1' },
        { key: 'points_per_drive', label: 'Puntos por serie', format: 'dec2' },
        { key: 'explosive_rate', label: 'Jugadas explosivas', format: 'pct' },
        { key: 'points_pg', label: 'Puntos por partido', format: 'dec1' },
      ],
    },
    {
      id: 'pase',
      label: 'Pase',
      metrics: [
        { key: 'epa_dropback', label: 'EPA por dropback', format: 'signed2' },
        { key: 'pass_success_rate', label: 'Éxito en pase', format: 'pct' },
        { key: 'yards_per_dropback', label: 'Yardas por dropback', format: 'dec1' },
        { key: 'pass_yards_pg', label: 'Yardas por pase / partido', format: 'dec1' },
        { key: 'sack_rate', label: 'Tasa de capturas', format: 'pct' },
        { key: 'int_rate', label: 'Tasa de intercepción', format: 'pct' },
      ],
    },
    {
      id: 'carrera',
      label: 'Carrera',
      metrics: [
        { key: 'epa_carry', label: 'EPA por acarreo', format: 'signed2' },
        { key: 'rush_success_rate', label: 'Éxito por tierra', format: 'pct' },
        { key: 'yards_per_carry', label: 'Yardas por acarreo', format: 'dec1' },
        { key: 'rush_yards_pg', label: 'Yardas por tierra / partido', format: 'dec1' },
        { key: 'stuff_rate', label: 'Acarreos frenados (≤ 0 yd)', format: 'pct' },
      ],
    },
    {
      id: 'situacional',
      label: 'Situacional',
      metrics: [
        { key: 'third_down_rate', label: 'Conversión en 3.ª oportunidad', format: 'pct' },
        { key: 'rz_td_rate', label: 'TD en zona roja', format: 'pct' },
        { key: 'turnovers_pg', label: 'Balones perdidos / partido', format: 'dec1' },
        { key: 'penalty_yards_pg', label: 'Yardas de castigo / partido', format: 'dec1' },
        { key: 'st_epa_pg', label: 'EPA equipos especiales / partido', format: 'signed2' },
      ],
    },
  ],
  NBA: [
    {
      id: 'general',
      label: 'General',
      metrics: [
        { key: 'off_rtg', label: 'Puntos por 100 posesiones', format: 'dec1' },
        { key: 'pts_pg', label: 'Puntos por partido', format: 'dec1' },
        { key: 'efg_pct', label: 'Tiro efectivo (eFG%)', format: 'pct' },
        { key: 'ts_pct', label: 'Tiro real (TS%)', format: 'pct' },
      ],
    },
    {
      id: 'tiro',
      label: 'Tiro',
      metrics: [
        { key: 'fg3_pct', label: 'Triples %', format: 'pct' },
        { key: 'fg2_pct', label: 'Dobles %', format: 'pct' },
        { key: 'fg3m_pg', label: 'Triples anotados / partido', format: 'dec1' },
        { key: 'ft_rate', label: 'Libres anotados por tiro de campo', format: 'pct' },
      ],
    },
    {
      id: 'posesiones',
      label: 'Posesiones',
      metrics: [
        { key: 'tov_pct', label: 'Pérdidas por posesión', format: 'pct' },
        { key: 'oreb_pct', label: 'Rebote ofensivo %', format: 'pct' },
        { key: 'ast_rate', label: 'Canastas asistidas', format: 'pct' },
      ],
    },
  ],
  NHL: [
    {
      id: 'general',
      label: 'General',
      metrics: [
        { key: 'gf60', label: 'Goles / 60', format: 'dec2' },
        { key: 'xgf60', label: 'Goles esperados (xG) / 60', format: 'dec2' },
        { key: 'sog60', label: 'Tiros a puerta / 60', format: 'dec1' },
        { key: 'hd_shots60', label: 'Tiros de alto peligro / 60', format: 'dec1' },
        { key: 'shooting_pct', label: 'Efectividad de tiro', format: 'pct' },
      ],
    },
    {
      id: '5v5',
      label: '5 contra 5',
      metrics: [
        { key: 'xgf60_5v5', label: 'xG / 60 (5v5)', format: 'dec2' },
        { key: 'cf60_5v5', label: 'Intentos de tiro / 60 (5v5)', format: 'dec1' },
        { key: 'hdxg60_5v5', label: 'xG de alto peligro / 60 (5v5)', format: 'dec2' },
        { key: 'gf60_5v5', label: 'Goles / 60 (5v5)', format: 'dec2' },
      ],
    },
    {
      id: 'especiales',
      label: 'Power play vs penalty kill',
      metrics: [
        { key: 'pp_pct', label: 'Conversión en power play', format: 'pct' },
        { key: 'pp_xgf60', label: 'xG / 60 en power play', format: 'dec2' },
      ],
    },
  ],
};

/** Percentile gap under this is shown as "Parejo". */
export const MATCHUP_EVEN_GAP = 5;

export function formatMatchupValue(value: number, format: MatchupFormat): string {
  if (!Number.isFinite(value)) return '—';
  switch (format) {
    case 'pct':
      return `${(value * 100).toFixed(1)}%`;
    case 'dec1':
      return value.toFixed(1);
    case 'dec2':
      return value.toFixed(2);
    case 'signed2': {
      const v = Math.abs(value) < 0.005 ? 0 : value;
      return `${v > 0 ? '+' : ''}${v.toFixed(2)}`;
    }
  }
}

export interface MatchupRow {
  metric: MatchupMetric;
  offValue: number;
  offPct: number;
  defValue: number;
  defPct: number;
  /** offPct − defPct: > 0 favors the offense, < 0 the defense. */
  gap: number;
}

export interface MatchupGroupResult {
  group: MatchupGroup;
  rows: MatchupRow[];
  /** 50 = even; above 50 the offense is the better unit, below it the defense is. */
  score: number | null;
}

/** Score 0–100 from percentile gaps: 50 + mean(off − def) / 2. */
export function matchupScore(rows: MatchupRow[]): number | null {
  if (rows.length === 0) return null;
  const mean = rows.reduce((acc, r) => acc + r.gap, 0) / rows.length;
  return Math.round(Math.min(100, Math.max(0, 50 + mean / 2)));
}

/** Pair an offense with the opposing defense, group by group (metrics missing on either side are skipped). */
export function buildMatchup(sport: Sport, offense: TeamMatchupStats, defense: TeamMatchupStats): MatchupGroupResult[] {
  return MATCHUP_GROUPS[sport]
    .map((group) => {
      const rows: MatchupRow[] = [];
      for (const metric of group.metrics) {
        const o = offense.off?.[metric.key];
        const d = defense.def?.[metric.key];
        if (!o || !d) continue;
        rows.push({ metric, offValue: o[0], offPct: o[1], defValue: d[0], defPct: d[1], gap: o[1] - d[1] });
      }
      return { group, rows, score: matchupScore(rows) };
    })
    .filter((g) => g.rows.length > 0);
}

export function overallMatchupScore(groups: MatchupGroupResult[]): number | null {
  return matchupScore(groups.flatMap((g) => g.rows));
}

/** Model score (fair spread + fair total, no market) with fallback to the simulated, market-blended one. */
export function projectedScore(signal: ActiveSignal): { away: number | null; home: number | null; isModel: boolean } {
  const ml = signal.moneyline;
  if (ml && ml.model_home_pts != null && ml.model_away_pts != null) {
    return { away: ml.model_away_pts, home: ml.model_home_pts, isModel: true };
  }
  if (signal.sport === 'NHL') {
    return {
      away: signal.nhl_context?.projected_away_goals ?? ml?.projected_away_pts ?? null,
      home: signal.nhl_context?.projected_home_goals ?? ml?.projected_home_pts ?? null,
      isModel: false,
    };
  }
  return { away: ml?.projected_away_pts ?? null, home: ml?.projected_home_pts ?? null, isModel: false };
}

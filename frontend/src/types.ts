export type Sport = 'NFL' | 'NBA' | 'NHL';
export type SportFilter = 'ALL' | Sport;
export type BaseMarketFilter = 'moneyline' | 'spreads' | 'totals';
export type PeriodFilter = 'full' | '1h';
export type MarketFilter = 'moneyline' | 'spreads' | 'totals' | 'spreads_1h' | 'totals_1h';
export type EdgeUnit = 'pts' | 'goals' | 'prob_pct';

export interface InjuryItem {
  player_name: string;
  position: string;
  status: string;
  injury_type: string;
  short_comment: string;
  impact_points: number;
  is_recent: number;
}

export interface DefensiveContextItem {
  category: 'vulnerability' | 'strength';
  metric_key: string;
  rank: number;
  value: number;
  unit_label: string;
  label_es: string;
}

export interface RecentGameItem {
  d: string;
  opp: string;
  h: number;
  pf: number;
  pa: number;
  /** Exact 1H points for/against (team-oriented); absent when no 1H linescore was recorded. */
  pf1?: number;
  pa1?: number;
}

export interface SideComparison {
  key: 'home' | 'away' | 'over' | 'under';
  team: string;
  label: string;
  market_line: number;
  opening_line?: number;
  fair_line: number;
  market_prob?: number | null;
  opening_prob?: number | null;
  fair_prob?: number | null;
  odds: number;
  odds_missing?: boolean;
  edge_pts: number;
  bets_pct: number | null;
  money_pct: number | null;
  pillars: {
    fair_line: boolean;
    sharp_money: boolean;
    rlm: boolean;
  };
  score: number;
  cover_prob_pct: number;
  ev_pct: number;
  /** Moneyline only: the API's cross-market adverse-move guard for this side (blocks without RLM). */
  market_against?: boolean;
  /** Moneyline only: spread or ML injury shock (cross-market). */
  injury_shock?: boolean;
}

export interface NhlContextSummary {
  home_goalie: string | null;
  away_goalie: string | null;
  home_goalie_confirmed: boolean;
  away_goalie_confirmed: boolean;
  home_goalie_gsax: number | null;
  away_goalie_gsax: number | null;
  lambda_home?: number | null;
  lambda_away?: number | null;
  projected_home_goals?: number | null;
  projected_away_goals?: number | null;
}

export interface MoneylineSummary {
  projected_home_pts: number;
  projected_away_pts: number;
  home_win_prob_pct: number;
  away_win_prob_pct: number;
  home_fair_odds: number;
  away_fair_odds: number;
  home_market_odds: number | null;
  away_market_odds: number | null;
  home_ev_pct: number | null;
  away_ev_pct: number | null;
  /** Pure model score from the fair spread + fair total (no market prior). Absent in older exports. */
  model_home_pts?: number | null;
  model_away_pts?: number | null;
  /** Share of the live line blended into the simulated projection and win probabilities (e.g. 65). */
  market_weight_pct?: number | null;
}

/** `[value, percentile]`; percentile 0–100 where 100 is always the best unit of the league. */
export type MatchupStatEntry = [number, number];

/** Informational unit-vs-unit stats of one team: `off` = with the ball/puck, `def` = what its defense allows. */
export interface TeamMatchupStats {
  off: Record<string, MatchupStatEntry>;
  def: Record<string, MatchupStatEntry>;
  games: number | null;
}

export interface SparklinePoint {
  timestamp: string;
  home_line: number;
  is_opening: boolean;
  is_closing: boolean;
}

export interface ActiveSignal {
  game_id: string;
  market: MarketFilter;
  edge_unit?: EdgeUnit;
  sport: Sport;
  home_team: string;
  away_team: string;
  commence_time: string;
  status: string;
  bookmaker: string;
  opening_line: number;
  current_line: number;
  line_move: number;
  prob_move_pct?: number | null;
  fair_line: number;
  fair_total: number | null;
  moneyline?: MoneylineSummary;
  nhl_context?: NhlContextSummary | null;
  stat_edge: number;
  recommended_side: string;
  recommended_team: string;
  side_key: 'home' | 'away' | 'over' | 'under';
  side_fair_line: number;
  side_market_line: number;
  side_odds: number;
  odds_missing?: boolean;
  side_opening_odds?: number | null;
  simulations: number;
  cover_prob_pct: number;
  push_prob_pct: number;
  implied_prob_pct: number;
  ev_pct: number;
  kelly_units: number;
  confluence_score: number;
  confluence_pillars: {
    fair_line: boolean;
    sharp_money: boolean;
    rlm: boolean;
  };
  confluence_label: string;
  confidence_score: number;
  confidence_tier: 'very_high' | 'high' | 'medium' | 'low';
  confidence_label: string;
  sides: SideComparison[];
  verdict: 'PICK' | 'MAYBE' | 'SKIP';
  verdict_reason: string;
  tier: number;
  stake_units: number;
  rlm_detected: boolean;
  rlm_side: 'home' | 'away' | 'over' | 'under' | null;
  sharp_money_detected: boolean;
  sharp_side: 'home' | 'away' | 'over' | 'under' | null;
  money_diff_pct: number | null;
  injury_shock: boolean;
  /** The consensus lagged the books, so current_line is a live book quote (always SKIP). */
  stale_consensus?: boolean;
  key_number_crossed: number | null;
  home_bets_pct: number | null;
  away_bets_pct: number | null;
  home_money_pct: number | null;
  away_money_pct: number | null;
  home_rest_days: number | null;
  away_rest_days: number | null;
  rest_adjustment: number;
  is_neutral: boolean;
  is_indoor: boolean;
  weather_condition: string | null;
  travel_adjustment: number;
  weather_total_adjustment: number;
  home_injury_flag: boolean;
  away_injury_flag: boolean;
  home_injury_impact: number;
  away_injury_impact: number;
  injury_adjustment: number;
  home_injuries: InjuryItem[];
  away_injuries: InjuryItem[];
  home_defensive_context?: DefensiveContextItem[];
  away_defensive_context?: DefensiveContextItem[];
  home_recent_games?: RecentGameItem[];
  away_recent_games?: RecentGameItem[];
  home_matchup?: TeamMatchupStats | null;
  away_matchup?: TeamMatchupStats | null;
  notes: string;
  sparkline: SparklinePoint[];
  /** Frontend-only: Mis picks id for an alternate-line pick (`market:game_id:side:line`). */
  track_id?: string;
  /** Frontend-only: side_odds is a −110 placeholder because no book price exists for that alt line. */
  odds_estimated?: boolean;
}

export interface ActiveSignalsResponse {
  market: MarketFilter;
  count: number;
  summary: {
    tier1_count: number;
    tier2_count: number;
    blocked_count: number;
    pick_count: number;
    maybe_count: number;
    skip_count: number;
    confluence_3_count: number;
    confluence_2_count: number;
    max_edge: number;
    avg_signal_edge: number;
  };
  signals: ActiveSignal[];
}

export interface OddsSnapshotPoint {
  timestamp: string;
  bookmaker: string;
  home_line: number;
  home_odds: number | null;
  away_line: number | null;
  away_odds: number | null;
  is_opening: boolean;
  is_closing: boolean;
}

export interface OddsHistoryResponse {
  game: {
    game_id: string;
    sport: Sport;
    home_team: string;
    away_team: string;
    commence_time: string;
    status: string;
  };
  primary_bookmaker: string;
  fair_home_spread: number | null;
  fair_total: number | null;
  fair_components: Record<string, number>;
  opening_home_line: number | null;
  current_home_line: number | null;
  closing_home_line: number | null;
  history: OddsSnapshotPoint[];
  by_bookmaker: Record<string, OddsSnapshotPoint[]>;
}

/** CLV unit: 'pts' (points/goals), 'pp' (no-vig probability points: Moneyline, NHL puck line), or 'mixed'. */
export type ClvUnit = 'pts' | 'pp' | 'mixed';

export interface ClvBucket {
  count: number;
  clv_unit?: ClvUnit;
  positive_clv_pct: number;
  avg_clv_points: number;
  /** Average CLV of the probability-point (pp) rows when a bucket mixes units (NHL puck line + NFL/NBA). */
  avg_clv_prob_pct?: number | null;
  /** Decided picks without a real stored price (excluded from ROI instead of assuming -110). */
  graded_odds_missing?: number;
  win_rate_pct: number;
  roi_pct: number;
  net_units: number;
  mae_vs_opening?: number;
  mae_vs_closing?: number;
}

export interface FinishedGameResult {
  game_id: string;
  sport: Sport;
  home_team: string;
  away_team: string;
  commence_time: string;
  status: string;
  home_score: number;
  away_score: number;
  home_score_1h: number | null;
  away_score_1h: number | null;
}

export interface GameResultsResponse {
  count: number;
  games: FinishedGameResult[];
}

export interface AuditedSignalRow {
  id: number;
  sport: Sport;
  market?: MarketFilter;
  game_id: string;
  matchup: string;
  recommended_side: string;
  fair_line: number;
  market_line_at_signal: number;
  closing_line: number;
  clv_points: number;
  clv_unit?: ClvUnit;
  side_odds?: number | null;
  taken_novig_prob?: number | null;
  closing_novig_prob?: number | null;
  odds_missing?: boolean;
  rlm_detected: boolean;
  sharp_money_detected: boolean;
  tier: number;
  stake_units: number;
  bookmaker: string;
  home_score: number | null;
  away_score: number | null;
  outcome: 'win' | 'loss' | 'push' | null;
  profit_units: number;
  commence_time: string | null;
  timestamp: string;
  /** Cómo llegó esta primera señal al inicio; null = partido anterior a este registro. */
  at_start?: {
    state: 'same' | 'changed' | 'other_market' | 'skip';
    side?: string;
    outcome?: 'win' | 'loss' | 'push' | null;
  } | null;
  /** Solo en «Última al inicio»: minutos entre la captura de la tarjeta y el inicio. */
  minutes_before?: number;
}

/** Señal que mostraba la tarjeta justo antes de empezar (validation/last_signals.py); sin CLV. */
export interface LastSignalRow
  extends Omit<AuditedSignalRow, 'id' | 'closing_line' | 'clv_points' | 'at_start'> {
  minutes_before: number;
}

export interface LastSignalsRecord {
  count: number;
  wins: number;
  losses: number;
  pushes: number;
  net_units: number;
  roi_pct: number;
}

export interface ClvMarketReport {
  last_signals?: {
    record: Record<SportFilter, LastSignalsRecord>;
    rows: LastSignalRow[];
  };
  market?: MarketFilter;
  overall: ClvBucket;
  by_sport: {
    NFL: ClvBucket;
    NBA: ClvBucket;
    NHL?: ClvBucket;
  };
  breakdown: {
    stats_only: ClvBucket;
    stats_plus_market: ClvBucket;
  };
  targets: {
    min_sample_size: number;
    positive_clv_pct_target: number;
    nfl_avg_clv_target: number;
    nba_avg_clv_target: number;
    nhl_avg_clv_target?: number;
  };
  recent_signals: AuditedSignalRow[];
}

export interface ClvValidationResponse extends ClvMarketReport {
  by_market?: Partial<Record<MarketFilter, ClvMarketReport>>;
}

export interface QuinielaGameParams {
  eff_home_spread: number;
  eff_total: number;
  eff_home_spread_1h: number;
  eff_total_1h: number;
  market_home_spread?: number;
  opening_home_spread?: number | null;
  market_total?: number;
  opening_total?: number | null;
  projected_home_pts: number;
  projected_away_pts: number;
  projected_home_1h: number;
  projected_away_1h: number;
  home_win_prob_pct: number;
  away_win_prob_pct: number;
  expected_total_tds: number;
  expected_total_fgs?: number;
  home_td_drive_share: number;
  away_td_drive_share: number;
  home_first_score_prob: number;
  quarter_shares: [number, number, number, number];
  mc_simulations?: number;
  model_version?: string;
}

export interface QuinielaGamePmfs {
  margin_min: number;
  margin: number[];
  total: number[];
  total_1h: number[];
  tds: number[];
  fgs?: number[];
}

export interface QuinielaGameDefaults {
  winning_margin: number[];
  ht_ft: number[];
  total_tds: number[];
  total_fgs?: number[];
  total_points: number[];
  total_points_1h: number[];
  first_score: number[];
  highest_quarter: number[];
}

export interface QuinielaGame {
  game_id: string;
  sport: 'NFL';
  home_team: string;
  away_team: string;
  commence_time: string;
  params: QuinielaGameParams;
  defaults: QuinielaGameDefaults;
  pmfs?: QuinielaGamePmfs;
}

export interface QuinielaQuestionValidation {
  question_key: string;
  label_es: string;
  n_oos: number;
  logloss_v1: number;
  logloss_market: number;
  logloss_v2: number;
  logloss_delta_vs_v1: number;
  logloss_ci95_vs_v1: [number, number];
  brier_v1: number;
  brier_v2: number;
  hit_rate_v1_pct: number;
  hit_rate_v2_pct: number;
  winner_features: string;
  /** Nested walk-forward fields (absent in older reports) */
  evaluation?: 'nested_walk_forward';
  production_feature_set?: string;
  logloss_production?: number;
  brier_production?: number;
  hit_rate_production_pct?: number;
  brier_market?: number;
  hit_rate_market_pct?: number;
  production_delta_vs_market?: number;
  production_ci95_vs_market?: [number, number];
  logloss_v2_pooled_selection?: number;
  logloss_delta_vs_market?: number;
  logloss_ci95_vs_market?: [number, number];
  beats_market_significant?: boolean;
}

export interface QuinielaModelMeta {
  version: string;
  mc_simulations: number;
  trained_games: number;
  oos_games: number;
  seasons: string;
  oos_seasons?: string;
  joint_summary?: {
    core6_logloss_v1?: number;
    core6_logloss_market?: number;
    core6_logloss_v2?: number;
    joint_likelihood_gain_x?: number;
    joint_likelihood_gain_vs_market_x?: number;
  };
  validation_report?: Record<string, QuinielaQuestionValidation>;
}

export interface QuinielaResponse {
  sport: 'NFL';
  count: number;
  model_meta?: QuinielaModelMeta;
  games: QuinielaGame[];
}

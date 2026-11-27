export interface TeamBranding {
  abbr: string;
  espnSlug: string;
  color: string;
  svgUrl: string;
  logoUrl: string;
  fallbackUrl: string;
  darkEmblem?: boolean;
}

interface RawTeamMeta {
  abbr: string;
  espnSlug: string;
  color: string;
  nbaId?: number;
  darkEmblem?: boolean;
}

const NBA_TEAMS: Record<string, RawTeamMeta> = {
  'Atlanta Hawks': { abbr: 'ATL', espnSlug: 'atl', color: '#C8102E', nbaId: 1610612737 },
  'Boston Celtics': { abbr: 'BOS', espnSlug: 'bos', color: '#008348', nbaId: 1610612738 },
  'Brooklyn Nets': { abbr: 'BKN', espnSlug: 'bkn', color: '#6B7280', nbaId: 1610612751, darkEmblem: true },
  'Charlotte Hornets': { abbr: 'CHA', espnSlug: 'cha', color: '#008CA8', nbaId: 1610612766 },
  'Chicago Bulls': { abbr: 'CHI', espnSlug: 'chi', color: '#CE1141', nbaId: 1610612741 },
  'Cleveland Cavaliers': { abbr: 'CLE', espnSlug: 'cle', color: '#860038', nbaId: 1610612739 },
  'Dallas Mavericks': { abbr: 'DAL', espnSlug: 'dal', color: '#0064B1', nbaId: 1610612742 },
  'Denver Nuggets': { abbr: 'DEN', espnSlug: 'den', color: '#FEC524', nbaId: 1610612743 },
  'Detroit Pistons': { abbr: 'DET', espnSlug: 'det', color: '#1D428A', nbaId: 1610612765 },
  'Golden State Warriors': { abbr: 'GSW', espnSlug: 'gs', color: '#FDB927', nbaId: 1610612744 },
  'Houston Rockets': { abbr: 'HOU', espnSlug: 'hou', color: '#CE0E2D', nbaId: 1610612745 },
  'Indiana Pacers': { abbr: 'IND', espnSlug: 'ind', color: '#FDBB30', nbaId: 1610612754 },
  'Los Angeles Clippers': { abbr: 'LAC', espnSlug: 'lac', color: '#1D428A', nbaId: 1610612746 },
  'LA Clippers': { abbr: 'LAC', espnSlug: 'lac', color: '#1D428A', nbaId: 1610612746 },
  'Los Angeles Lakers': { abbr: 'LAL', espnSlug: 'lal', color: '#552583', nbaId: 1610612747 },
  'Memphis Grizzlies': { abbr: 'MEM', espnSlug: 'mem', color: '#5D76A9', nbaId: 1610612763 },
  'Miami Heat': { abbr: 'MIA', espnSlug: 'mia', color: '#98002E', nbaId: 1610612748 },
  'Milwaukee Bucks': { abbr: 'MIL', espnSlug: 'mil', color: '#00471B', nbaId: 1610612749 },
  'Minnesota Timberwolves': { abbr: 'MIN', espnSlug: 'min', color: '#266092', nbaId: 1610612750 },
  'New Orleans Pelicans': { abbr: 'NOP', espnSlug: 'no', color: '#C8102E', nbaId: 1610612740 },
  'New York Knicks': { abbr: 'NYK', espnSlug: 'ny', color: '#F58426', nbaId: 1610612752 },
  'Oklahoma City Thunder': { abbr: 'OKC', espnSlug: 'okc', color: '#007AC1', nbaId: 1610612760 },
  'Orlando Magic': { abbr: 'ORL', espnSlug: 'orl', color: '#0150B5', nbaId: 1610612753 },
  'Philadelphia 76ers': { abbr: 'PHI', espnSlug: 'phi', color: '#1D428A', nbaId: 1610612755 },
  'Phoenix Suns': { abbr: 'PHX', espnSlug: 'phx', color: '#E56020', nbaId: 1610612756 },
  'Portland Trail Blazers': { abbr: 'POR', espnSlug: 'por', color: '#E03A3E', nbaId: 1610612757 },
  'Sacramento Kings': { abbr: 'SAC', espnSlug: 'sac', color: '#5A2D81', nbaId: 1610612758 },
  'San Antonio Spurs': { abbr: 'SAS', espnSlug: 'sa', color: '#9CA3AF', nbaId: 1610612759, darkEmblem: true },
  'Toronto Raptors': { abbr: 'TOR', espnSlug: 'tor', color: '#D91244', nbaId: 1610612761 },
  'Utah Jazz': { abbr: 'UTA', espnSlug: 'utah', color: '#7C3AED', nbaId: 1610612762, darkEmblem: true },
  'Washington Wizards': { abbr: 'WAS', espnSlug: 'wsh', color: '#E31837', nbaId: 1610612764 },
};

const NFL_TEAMS: Record<string, RawTeamMeta> = {
  'Arizona Cardinals': { abbr: 'ARI', espnSlug: 'ari', color: '#A40227' },
  'Atlanta Falcons': { abbr: 'ATL', espnSlug: 'atl', color: '#A71930', darkEmblem: true },
  'Baltimore Ravens': { abbr: 'BAL', espnSlug: 'bal', color: '#6D28D9', darkEmblem: true },
  'Buffalo Bills': { abbr: 'BUF', espnSlug: 'buf', color: '#00338D' },
  'Carolina Panthers': { abbr: 'CAR', espnSlug: 'car', color: '#0085CA', darkEmblem: true },
  'Chicago Bears': { abbr: 'CHI', espnSlug: 'chi', color: '#C83803' },
  'Cincinnati Bengals': { abbr: 'CIN', espnSlug: 'cin', color: '#FB4F14' },
  'Cleveland Browns': { abbr: 'CLE', espnSlug: 'cle', color: '#FF3C00' },
  'Dallas Cowboys': { abbr: 'DAL', espnSlug: 'dal', color: '#60A5FA' },
  'Denver Broncos': { abbr: 'DEN', espnSlug: 'den', color: '#FB4F14' },
  'Detroit Lions': { abbr: 'DET', espnSlug: 'det', color: '#0076B6' },
  'Green Bay Packers': { abbr: 'GB', espnSlug: 'gb', color: '#204E32' },
  'Houston Texans': { abbr: 'HOU', espnSlug: 'hou', color: '#A71930' },
  'Indianapolis Colts': { abbr: 'IND', espnSlug: 'ind', color: '#003B75' },
  'Jacksonville Jaguars': { abbr: 'JAX', espnSlug: 'jax', color: '#007487', darkEmblem: true },
  'Kansas City Chiefs': { abbr: 'KC', espnSlug: 'kc', color: '#E31837' },
  'Las Vegas Raiders': { abbr: 'LV', espnSlug: 'lv', color: '#9CA3AF', darkEmblem: true },
  'Los Angeles Chargers': { abbr: 'LAC', espnSlug: 'lac', color: '#0080C6' },
  'Los Angeles Rams': { abbr: 'LAR', espnSlug: 'lar', color: '#003594' },
  'Miami Dolphins': { abbr: 'MIA', espnSlug: 'mia', color: '#008E97' },
  'Minnesota Vikings': { abbr: 'MIN', espnSlug: 'min', color: '#4F2683' },
  'New England Patriots': { abbr: 'NE', espnSlug: 'ne', color: '#002A5C' },
  'New Orleans Saints': { abbr: 'NO', espnSlug: 'no', color: '#D3BC8D', darkEmblem: true },
  'New York Giants': { abbr: 'NYG', espnSlug: 'nyg', color: '#0B2265' },
  'New York Jets': { abbr: 'NYJ', espnSlug: 'nyj', color: '#115740', darkEmblem: true },
  'Philadelphia Eagles': { abbr: 'PHI', espnSlug: 'phi', color: '#004C54', darkEmblem: true },
  'Pittsburgh Steelers': { abbr: 'PIT', espnSlug: 'pit', color: '#FFB612', darkEmblem: true },
  'San Francisco 49ers': { abbr: 'SF', espnSlug: 'sf', color: '#AA0000' },
  'Seattle Seahawks': { abbr: 'SEA', espnSlug: 'sea', color: '#69BE28' },
  'Tampa Bay Buccaneers': { abbr: 'TB', espnSlug: 'tb', color: '#BD1C36' },
  'Tennessee Titans': { abbr: 'TEN', espnSlug: 'ten', color: '#4495D2' },
  'Washington Commanders': { abbr: 'WAS', espnSlug: 'wsh', color: '#7A1C1C' },
};

function cleanKey(raw: string): string {
  return raw.toLowerCase().replace(/[^a-z0-9]/g, '');
}

function buildLookup(
  league: 'nba' | 'nfl',
  teams: Record<string, RawTeamMeta>
): Map<string, TeamBranding> {
  const map = new Map<string, TeamBranding>();
  for (const [fullName, meta] of Object.entries(teams)) {
    const svgUrl =
      league === 'nba' && meta.nbaId
        ? `https://cdn.nba.com/logos/nba/${meta.nbaId}/primary/L/logo.svg`
        : `https://static.www.nfl.com/t_q-best/league/api/clubs/logos/${meta.abbr}`;
    const branding: TeamBranding = {
      abbr: meta.abbr,
      espnSlug: meta.espnSlug,
      color: meta.color,
      svgUrl,
      logoUrl: `https://a.espncdn.com/i/teamlogos/${league}/500-dark/${meta.espnSlug}.png`,
      fallbackUrl: `https://a.espncdn.com/i/teamlogos/${league}/500/${meta.espnSlug}.png`,
      darkEmblem: meta.darkEmblem,
    };
    map.set(cleanKey(fullName), branding);
    map.set(cleanKey(meta.abbr), branding);
    map.set(cleanKey(meta.espnSlug), branding);
    const mascot = fullName.split(' ').slice(-1)[0];
    if (mascot) {
      map.set(cleanKey(mascot), branding);
    }
  }
  return map;
}

const NBA_LOOKUP = buildLookup('nba', NBA_TEAMS);
const NFL_LOOKUP = buildLookup('nfl', NFL_TEAMS);

/** Extract team name from a recommended side string like "Sacramento Kings +12.5" -> "Sacramento Kings". */
export function extractTeamFromPickLabel(recommendedSide: string): string {
  return recommendedSide.replace(/\s+[+-]?\d+(?:\.\d+)?$/, '').trim();
}

export function getTeamBranding(
  sport: 'NFL' | 'NBA',
  teamOrPick: string
): TeamBranding | null {
  if (!teamOrPick) return null;
  const trimmed = teamOrPick.trim();
  const upper = trimmed.toUpperCase();
  if (upper === 'OVER' || upper === 'UNDER' || upper.startsWith('OVER ') || upper.startsWith('UNDER ')) {
    return null;
  }

  const lookup = sport === 'NFL' ? NFL_LOOKUP : NBA_LOOKUP;
  const direct = lookup.get(cleanKey(trimmed));
  if (direct) return direct;

  const withoutSpread = extractTeamFromPickLabel(trimmed);
  const byTeam = lookup.get(cleanKey(withoutSpread));
  if (byTeam) return byTeam;

  const mascot = withoutSpread.split(' ').slice(-1)[0];
  return mascot ? (lookup.get(cleanKey(mascot)) ?? null) : null;
}

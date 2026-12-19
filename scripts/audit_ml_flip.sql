-- Read-only diagnosis: moneyline rows whose sign is opposite to consensus.
-- Usage: sqlite3 -readonly -header -column /path/to/sports_mvp.db < scripts/audit_ml_flip.sql
-- Nothing here writes. A "flip" = book and consensus (latest consensus row at or before the book row)
-- price opposite favourites, both |odds| > 120 on each side.

DROP VIEW IF EXISTS temp.ml_flip;
CREATE TEMP VIEW ml_flip AS
SELECT m.id, m.game_id, g.sport, m.bookmaker, m.timestamp, g.commence_time,
       m.home_odds, m.away_odds, m.is_opening, m.is_closing,
       c.home_odds AS c_home, c.away_odds AS c_away, c.timestamp AS c_ts,
       CASE
         WHEN m.is_opening = 1 THEN 'opening_seed'
         WHEN julianday(m.timestamp) >= julianday(g.commence_time) THEN 'post_tip'
         WHEN instr(m.timestamp, '.') = 0 AND m.is_closing = 1 THEN 'final_backfill'
         WHEN m.is_closing = 1 THEN 'live_close_window'
         ELSE 'live_pretip'
       END AS origin,
       ROUND((julianday(g.commence_time) - julianday(m.timestamp)) * 24, 2) AS hours_to_tip
FROM moneyline_odds m
JOIN games g ON g.game_id = m.game_id
JOIN moneyline_odds c ON c.id = (
    SELECT c2.id FROM moneyline_odds c2
    WHERE c2.game_id = m.game_id AND c2.bookmaker = 'consensus'
      AND julianday(c2.timestamp) <= julianday(m.timestamp)
      AND c2.home_odds IS NOT NULL AND c2.away_odds IS NOT NULL
    ORDER BY julianday(c2.timestamp) DESC, c2.id DESC LIMIT 1)
WHERE m.bookmaker <> 'consensus'
  AND m.home_odds IS NOT NULL AND m.away_odds IS NOT NULL
  AND abs(m.home_odds) > 120 AND abs(m.away_odds) > 120
  AND abs(c.home_odds) > 120 AND abs(c.away_odds) > 120
  AND (m.home_odds > 0) <> (c.home_odds > 0);

.print '== Q1 flips by sport / book / origin'
SELECT sport, bookmaker, origin, COUNT(*) AS n, COUNT(DISTINCT game_id) AS games,
       MIN(substr(timestamp,1,10)) AS first_day, MAX(substr(timestamp,1,10)) AS last_day
FROM ml_flip GROUP BY 1,2,3 ORDER BY 1,2,3;

.print '== Q2 flips by month (all books)'
SELECT substr(timestamp,1,7) AS month, sport, bookmaker, COUNT(*) AS n
FROM ml_flip GROUP BY 1,2,3 ORDER BY 1,2,3;

.print '== Q3 pre-tip live flips: does the ML row equal the same book puck line / spread price?'
SELECT f.sport, f.bookmaker,
       SUM(CASE WHEN s.home_odds = f.home_odds AND s.away_odds = f.away_odds THEN 1 ELSE 0 END) AS eq_spread_price,
       SUM(CASE WHEN s.home_odds = f.away_odds AND s.away_odds = f.home_odds THEN 1 ELSE 0 END) AS eq_spread_swapped,
       SUM(CASE WHEN s.id IS NOT NULL AND abs(s.home_odds - f.home_odds) <= 10 AND abs(s.away_odds - f.away_odds) <= 10 THEN 1 ELSE 0 END) AS near_spread_10c,
       SUM(CASE WHEN s.id IS NULL THEN 1 ELSE 0 END) AS no_spread_row,
       COUNT(*) AS n
FROM ml_flip f
LEFT JOIN odds_snapshots s ON s.id = (
    SELECT s2.id FROM odds_snapshots s2
    WHERE s2.game_id = f.game_id AND s2.bookmaker = f.bookmaker AND s2.market = 'spreads'
      AND julianday(s2.timestamp) <= julianday(f.timestamp)
    ORDER BY julianday(s2.timestamp) DESC, s2.id DESC LIMIT 1)
WHERE f.origin = 'live_pretip'
GROUP BY 1,2 ORDER BY 1,2;

.print '== Q4 sample of pre-tip live flips (with same-book spread row)'
SELECT f.game_id, f.bookmaker, f.timestamp, f.hours_to_tip, f.home_odds, f.away_odds, f.c_home, f.c_away,
       s.home_line AS sp_home_line, s.home_odds AS sp_home_odds, s.away_odds AS sp_away_odds, s.timestamp AS sp_ts
FROM ml_flip f
LEFT JOIN odds_snapshots s ON s.id = (
    SELECT s2.id FROM odds_snapshots s2
    WHERE s2.game_id = f.game_id AND s2.bookmaker = f.bookmaker AND s2.market = 'spreads'
      AND julianday(s2.timestamp) <= julianday(f.timestamp)
    ORDER BY julianday(s2.timestamp) DESC, s2.id DESC LIMIT 1)
WHERE f.origin = 'live_pretip'
ORDER BY f.timestamp DESC LIMIT 25;

.print '== Q5 consensus sanity (pre-tip only): consensus rows opposite to the majority of real books at the same timestamp'
SELECT g.sport, COUNT(*) AS consensus_rows_vs_majority
FROM moneyline_odds c JOIN games g ON g.game_id = c.game_id
WHERE c.bookmaker = 'consensus' AND abs(c.home_odds) > 120
  AND julianday(c.timestamp) < julianday(g.commence_time) AND c.is_opening = 0
  AND (SELECT COUNT(*) FROM moneyline_odds b WHERE b.game_id = c.game_id AND b.timestamp = c.timestamp
         AND b.bookmaker <> 'consensus' AND abs(b.home_odds) > 120 AND (b.home_odds > 0) <> (c.home_odds > 0))
    > (SELECT COUNT(*) FROM moneyline_odds b WHERE b.game_id = c.game_id AND b.timestamp = c.timestamp
         AND b.bookmaker <> 'consensus' AND abs(b.home_odds) > 120 AND (b.home_odds > 0) = (c.home_odds > 0))
GROUP BY 1;

.print '== Q6 closing rows used by CLV (priority pinnacle>circa>consensus>draftkings>fanduel) that are final backfills'
SELECT g.sport, m.bookmaker, COUNT(*) AS n_backfill_close,
       SUM(CASE WHEN abs(m.home_odds) >= 1000 OR abs(m.away_odds) >= 1000 THEN 1 ELSE 0 END) AS n_extreme_1000
FROM moneyline_odds m JOIN games g ON g.game_id = m.game_id
WHERE m.is_closing = 1 AND instr(m.timestamp, '.') = 0
  AND m.bookmaker IN ('pinnacle','circa','consensus','draftkings','fanduel')
GROUP BY 1,2 ORDER BY 1,2;

.print '== Q7 signals_log: moneyline + NHL puck-line signals in games with any flip'
SELECT g.sport, s.market, s.bookmaker AS signal_book,
       COUNT(*) AS signals,
       SUM(CASE WHEN EXISTS (SELECT 1 FROM ml_flip f WHERE f.game_id = s.game_id) THEN 1 ELSE 0 END) AS in_flip_game,
       SUM(CASE WHEN EXISTS (SELECT 1 FROM ml_flip f WHERE f.game_id = s.game_id AND f.bookmaker = s.bookmaker
                             AND julianday(f.timestamp) <= julianday(s.timestamp)) THEN 1 ELSE 0 END) AS signal_book_flipped_before
FROM signals_log s JOIN games g ON g.game_id = s.game_id
WHERE s.market = 'moneyline' OR (g.sport = 'NHL' AND s.market = 'spreads')
GROUP BY 1,2,3 ORDER BY 1,2,3;

.print '== Q8 model_predictions_log: same split'
SELECT p.sport, p.market, p.bookmaker AS pred_book, COUNT(*) AS rows,
       SUM(CASE WHEN EXISTS (SELECT 1 FROM ml_flip f WHERE f.game_id = p.game_id) THEN 1 ELSE 0 END) AS in_flip_game,
       SUM(CASE WHEN EXISTS (SELECT 1 FROM ml_flip f WHERE f.game_id = p.game_id AND f.bookmaker = p.bookmaker) THEN 1 ELSE 0 END) AS pred_book_flipped
FROM model_predictions_log p
WHERE p.market = 'moneyline' OR (p.sport = 'NHL' AND p.market = 'spreads')
GROUP BY 1,2,3 ORDER BY 1,2,3;

.print '== Q9 UI exposure: games where a flipped row was the latest pre-tip quote of that book (bestBook candidate)'
SELECT f.sport, f.bookmaker, COUNT(DISTINCT f.game_id) AS games_latest_pretip_flipped
FROM ml_flip f
WHERE f.origin IN ('live_pretip','live_close_window')
  AND f.id = (SELECT m.id FROM moneyline_odds m WHERE m.game_id = f.game_id AND m.bookmaker = f.bookmaker
                AND julianday(m.timestamp) < julianday(f.commence_time)
              ORDER BY julianday(m.timestamp) DESC, m.id DESC LIMIT 1)
GROUP BY 1,2 ORDER BY 1,2;

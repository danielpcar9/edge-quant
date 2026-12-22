"""Model version stored in signals_log.model_version when a signal is emitted (one string per sport and market).

Bump the matching constant on every change that moves which signals are emitted or their fair line (formula, weight,
prior, guard or edge threshold): tests/test_pipeline.py::test_signal_model_version_by_market_and_bump_guard pins the
numeric constants behind each version and fails if they change alone. The NBA totals and NBA injury versions keep living
next to their formulas (engine/fair_line.py, ingestors/injuries.py). Rows logged before the column existed stay NULL:
never infer a version from a date.
"""

from __future__ import annotations

from typing import Any

from engine.fair_line import NBA_TOTAL_MODEL_VERSION
from ingestors.injuries import NBA_INJURY_MODEL_VERSION

NFL_SIDE_MODEL_VERSION = "v1_points_ridge_rest_inj050"  # spreads + Moneyline (same fair margin)
NFL_TOTAL_MODEL_VERSION = "v2_ridge_passrush_rest_posinj"  # PROD_NFL_TOTAL_v2 in validation/gemini_audit_lote1.md
NBA_SIDE_MODEL_VERSION = "v1_cloud_ridge_live_anchor"  # spreads + Moneyline
NHL_MODEL_VERSION = "v1_sit5v5_s1prior_skill20_exactpmf"  # puck line, totals and Moneyline share the same lambdas
# 1H scales/profile blend on top of the full-game version. v2: NFL 1H spread inherits the full rest term (x 0.53)
FIRST_HALF_MODEL_VERSION = "v2_nfl_rest_full"


def signal_model_version(sport: str, market: str, components: dict[str, Any] | None = None) -> str | None:
    """
    Version of the model behind a signal of `market`. `components` are those of the full-game FairLineResult: an NFL
    fair line that fell back to the legacy EPA formula (ridge ratings missing) is tagged `|fallback_epa`.
    """
    sp = str(sport).upper()
    is_1h = market.endswith("_1h")
    is_total = market in ("totals", "totals_1h")
    if sp == "NHL":
        return None if is_1h else NHL_MODEL_VERSION
    if sp == "NFL":
        version = NFL_TOTAL_MODEL_VERSION if is_total else NFL_SIDE_MODEL_VERSION
    elif sp == "NBA":
        version = f"{NBA_TOTAL_MODEL_VERSION if is_total else NBA_SIDE_MODEL_VERSION}|inj:{NBA_INJURY_MODEL_VERSION}"
    else:
        return None
    if is_1h:
        version += f"|1h:{FIRST_HALF_MODEL_VERSION}"
    if sp == "NFL" and (components or {}).get("totals_ridge" if is_total else "points_ridge") == 0.0:
        version += "|fallback_epa"
    return version

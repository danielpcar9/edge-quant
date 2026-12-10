"""#5 leakage audit: NFL ML threshold T=6 vs production T=3 with entry/no-vig/trigger at the AN close (opener is a stale look-ahead line)."""
import json, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import scripts.eval_thresholds_oos as t
cap = {}
t.NFL_ML_ROWS_HOOK = lambda rows: cap.setdefault("rows", rows) and {}
t.run_nfl()
rows = cap["rows"]
cl = []
for r in rows:
    if r["ml_close_h"] is None or r["sp_close_h"] is None:
        continue
    cl.append(dict(r, ml_open_h=r["ml_close_h"], ml_open_a=r["ml_close_a"], p_home=t.p_home_win(r["fair_hs"], r["sp_close_h"], "NFL")))
test = [r for r in cl if r["season"] in (2025, 2026)]
ev = t._ml_eval_factory("NFL")
dates = [r["date"] for r in test]
c, b = ev(test, 6.0), ev(test, 3.0)
out = {"n_rows_close": len(test), "summary_T6_vs_T3_close_entry": t._summ(c, b, dates)}
for s in (2025, 2026):
    ts = [r for r in test if r["season"] == s]
    out[f"season_{s}"] = t._summ(ev(ts, 6.0), ev(ts, 3.0), [r["date"] for r in ts])
print(json.dumps(out, indent=1, default=str))
json.dump(out, open("validation/thresholds_nfl_ml_close_entry.json", "w"), default=str)

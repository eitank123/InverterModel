"""Experiment 66: the unemployment gate on the recovery+ sleeve too (alone, and with the gated
valuation sleeve of Exp 49). Variants counted: 2 (iteration 29).

    python scripts/experiments/exp66_gated_recovery.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import algotrading as at  # noqa: E402
import loop as L  # noqa: E402

for fin in (0.005, 0.015):
    ctx = at.research.Context.default(fin)
    champ = ctx.run(L.ensemble_unemployment()).returns
    cands = {c.name: ctx.run(c.build()).returns for c in L.iteration_29()}
    print(f"\nfinancing +{fin:.1%}")
    for name, r in [("champion (unemployment gate)", champ), *cands.items()]:
        b = at.research.beats_everywhere(r, champ)
        e = [v[0] for k, v in b.items() if k != "passes"]
        w = (1 + r["1959":]).cumprod()
        print(f"{name:62s} " + "  ".join(f"{v:5.1%}" for v in e) + f"   worst {min(e):5.1%}"
              f"   DD 1959+ {float((w / w.cummax() - 1).min()):5.0%}   beats champion: {b['passes']}")
    if fin == 0.005:
        allr = pd.DataFrame({"champion": champ, **cands}).dropna()
        wf = at.research.walk_forward_selection(allr)
        print(f"walk-forward over these 3 (1957+): {(1 + wf).prod() ** (12 / len(wf)) - 1:.1%}")

# --- Part 2: out of sample, 12 other markets (setup of Exp 52; checks, not new variants) -----------
# Valuation stand-in abroad = 1x trend-filtered stocks (no CAPE); gated stand-in = same rule as the
# trend sleeve at 1x. Recovery+ holds cash when out (no bond series abroad).
from loop import MacroGatedTrend, _monthly, filtered  # noqa: E402

COUNTRIES = {"DE": "Germany", "GB": "UK", "FR": "France", "IT": "Italy", "CA": "Canada",
             "AU": "Australia", "NL": "Netherlands", "SE": "Sweden", "ES": "Spain", "KR": "Korea", "JP": "Japan"}
tb = at.data.load_fred("DTB3") / 100
tbm = tb.groupby(tb.index.to_period("M")).mean()
tbm.index = tbm.index.to_timestamp()
rec = at.RecoveryLeverage(2.0, 3.0, 0.15, signal="either")
rows = []
for cc, name in COUNTRIES.items():
    s = at.data.load_fred(f"SPASTT01{cc}M661N")
    s.index = s.index.to_period("M").to_timestamp()
    tr = s * (1 + 0.03 / 12) ** np.arange(len(s))
    px = pd.DataFrame({"stocks": tr, "bonds": tr})
    cash = tbm.reindex(px.index).ffill().fillna(0.015)
    for series in (f"LRHUTTTT{cc}M156S", f"LRUNTTTT{cc}M156S"):
        try:
            u = _monthly(series)
            break
        except Exception:
            continue
    weak = u > u.rolling(12).mean()
    start = max(px.index[12], u.index[12])
    strats = {"champion-like (trend gated)": at.Blend({MacroGatedTrend(weak): 1 / 3, filtered(1.0): 1 / 3, rec: 1 / 3}),
              "trend + recovery gated": at.Blend({MacroGatedTrend(weak): 1 / 3, filtered(1.0): 1 / 3,
                                                  L.GatedRecovery(weak, off_lev=0.0): 1 / 3}),
              "all three gated": at.Blend({MacroGatedTrend(weak): 1 / 3, MacroGatedTrend(weak, lev=1.0): 1 / 3,
                                           L.GatedRecovery(weak, off_lev=0.0): 1 / 3})}
    row = {"country": name}
    for k, st in strats.items():
        r = at.run_backtest(px, st, cost_bps=10, execution_lag=1, cash_rate=cash, borrow_spread=0.005).returns[start:]
        row[f"{k} growth"] = at.metrics.cagr(r, 12)
        row[f"{k} DD"] = at.metrics.max_drawdown(r)
    rows.append(row)
T = pd.DataFrame(rows).set_index("country")
pd.set_option("display.width", 250)
print("\n11 other markets (each from when its unemployment gate exists), all costs:")
print(T.to_string(float_format=lambda v: f"{v:.1%}"))
g = [c for c in T if c.endswith("growth")]
d = [c for c in T if c.endswith("DD")]
print("median growth:", T[g].median().map("{:.1%}".format).to_dict())
print("worst DD:", T[d].min().map("{:.0%}".format).to_dict())
for k in ("trend + recovery gated", "all three gated"):
    print(f"{k}: beats champion-like in {int((T[k + ' growth'] > T['champion-like (trend gated) growth']).sum())} of "
          f"{len(T)}; deeper DD in {int((T[k + ' DD'] < T['champion-like (trend gated) DD']).sum())}")

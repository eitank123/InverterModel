"""Experiment 71: a deep-bear guard on the all-gated champion (W49 idea): the gate reads 'weak'
also while the market is more than 30% below its 12-month high (a deep bear market without rising
unemployment, e.g. Japan 1990s, Germany 2000-03). Tested abroad first (Exp 52 setup), then in the US.
Exp 53's -20% override on the trend sleeve alone failed in the US. The guard uses month-end prices
lagged one month like the gate. Variants counted: 1.

    python scripts/experiments/exp71_deep_bear_guard.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import algotrading as at  # noqa: E402
import loop as L  # noqa: E402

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
    bear = (tr / tr.rolling(12, min_periods=1).max() < 0.70).reindex(weak.index).fillna(False)
    gw = weak | bear

    def allg(w):
        return at.Blend({MacroGatedTrend(w): 1 / 3, MacroGatedTrend(w, lev=1.0): 1 / 3,
                         L.GatedRecovery(w, off_lev=0.0): 1 / 3})
    plain = at.Blend({at.Levered(filtered(1.0), 3.0): 1 / 3, filtered(1.0): 1 / 3, rec: 1 / 3})
    strats = {"all three gated": allg(weak), "with deep-bear guard": allg(gw), "ungated mix": plain}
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
print(f"guard: shallower DD than all-gated in {int((T['with deep-bear guard DD'] > T['all three gated DD']).sum())} of {len(T)}; "
      f"growth >= all-gated in {int((T['with deep-bear guard growth'] >= T['all three gated growth']).sum())}")
print("worst market growth:", T[g].min().map("{:.1%}".format).to_dict())

# --- Part 3: the US (Shiller 1871-2026, all costs) ---------------------------------------------
for fin in (0.005, 0.015):
    ctx = at.research.Context.default(fin)
    s_us = ctx.px["stocks"]
    u = L.unemployment_rising()
    bear_us = (s_us / s_us.rolling(12, min_periods=1).max() < 0.70)
    w_us = u.reindex(s_us.index).fillna(True).astype(bool) | bear_us
    w_us = w_us.where(s_us.index >= u.index[0], True)          # before UNRATE: plain exits, as the champion
    champ = ctx.run(L.ensemble_all_gated()).returns
    guard = ctx.run(at.Blend({L.MacroGatedTrend(w_us): 1 / 3, L.GatedValuationLeverage(w_us): 1 / 3,
                              L.GatedRecovery(w_us): 1 / 3})).returns
    print(f"\nUS, financing +{fin:.1%}")
    for name, r in (("champion", champ), ("with deep-bear guard", guard)):
        b = at.research.beats_everywhere(r, champ)
        e = [v[0] for k, v in b.items() if k != "passes"]
        w = (1 + r["1948":]).cumprod()
        print(f"{name:24s} " + "  ".join(f"{v:5.1%}" for v in e) + f"   worst {min(e):5.1%}   DD 1948+ "
              f"{float((w / w.cummax() - 1).min()):5.0%}   beats champion: {b['passes']}")
    print("months the guard fires 1948+:", f"{bear_us['1948':].mean():.0%}")

"""Experiment 63: two other published DAILY trend rules for the 3x trend sleeve, against the live
200-day rule with a +-2% band (Gayed & Bilello 2016; Exp 58):
  D  golden cross: 50-day average above the 200-day average (Brock, Lakonishok & LeBaron 1992
     test the 50/200 crossover; the classic practitioner rule)
  E  12-month time-series momentum checked daily: 252-day total return above the T-bill return
     over the same 252 days (Moskowitz, Ooi & Pedersen 2012, applied daily)
Daily CRSP 1928-2026 (Ken French), 3x while on, cash otherwise, T-bill + 0.5% financing, 10bp per
unit traded, trades at the next close. Then each inside the champion's ensemble (valuation and
recovery+ sleeves monthly, as Exp 58 part 2). Variants counted: 2 (D, E).

    python scripts/experiments/exp63_daily_rule_alternatives.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import algotrading as at  # noqa: E402
import loop as L  # noqa: E402

ff = at.data.load_ff_factors(daily=True)
r, rf = ff["Mkt-RF"] + ff["RF"], ff["RF"]
lvl = (1 + r).cumprod()
month = r.index.to_period("M")

sma200 = lvl.rolling(200).mean()
state, g = 1.0, []
for p, s in zip(lvl, sma200):
    if not np.isnan(s):
        if state and p < s * 0.98:
            state = 0.0
        elif not state and p > s * 1.02:
            state = 1.0
    g.append(state)
band200 = pd.Series(g, index=r.index)
cross = (lvl.rolling(50).mean() > sma200).where(sma200.notna(), True).astype(float)
cash_lvl = (1 + rf).cumprod()
tsmom = ((lvl / lvl.shift(252)) > (cash_lvl / cash_lvl.shift(252))).where(lvl.shift(252).notna(), True).astype(float)
SIG = {"C 200-day +-2% band (live)": band200, "D golden cross 50/200": cross, "E 12-month momentum, daily": tsmom}
SIG = {k: v.shift(1).fillna(1.0) for k, v in SIG.items()}

ctx = at.research.Context.default(0.005)


def monthly_to_daily(w):
    w = w.copy()
    w.index = pd.PeriodIndex(w.index, freq="M") + 1
    return pd.Series(w.reindex(month).values, index=r.index).ffill().fillna(0.0)


val = monthly_to_daily(L.CappedValuationLeverage(1.0, 2.0, 0.5, 3.0).weights(ctx.px)["stocks"])
rec = monthly_to_daily(at.RecoveryLeverage(2.0, 3.0, 0.15, signal="either", off_lev=2.0).weights(ctx.px)["stocks"])
ERAS = {"1930-1956": ("1930", "1956"), "1957-1990": ("1957", "1990"), "1991-2026": ("1991", "2026")}


def run_exposure(E, fin):
    net = E * r - (E - 1).clip(lower=0) * (rf + fin / 252) + (1 - E).clip(lower=0) * rf \
        - E.diff().abs().fillna(0) * 0.001
    return net["1930":]


def row(x, on=None):
    out = {e: at.metrics.cagr(x[a:b], 252) for e, (a, b) in ERAS.items()}
    out["worst era"] = min(out.values())
    w = (1 + x["1940":]).cumprod()
    out["max DD 1940+"] = float((w / w.cummax() - 1).min())
    out["2022"] = float((1 + x["2022"]).prod() - 1)
    if on is not None:
        out["switches/yr"] = float(on.diff().abs().sum() / (len(on) / 252))
    return out


pd.set_option("display.width", 220)
fmt = lambda v: f"{v:.1%}" if abs(v) < 5 else f"{v:.1f}"  # noqa: E731
print("3x trend sleeve alone, daily CRSP 1930-2026, all costs:\n")
print(pd.DataFrame({k: row(run_exposure(3 * on, 0.005), on) for k, on in SIG.items()}).T.to_string(float_format=fmt))
for fin in (0.005, 0.015):
    rows = {k: row(run_exposure((3 * on + val + rec) / 3, fin)) for k, on in SIG.items()}
    print(f"\nWhole ensemble (other sleeves monthly), financing +{fin:.1%}:\n")
    print(pd.DataFrame(rows).T.to_string(float_format=fmt))
    if fin == 0.005:
        rets = pd.DataFrame({k: run_exposure((3 * on + val + rec) / 3, fin) for k, on in SIG.items()})
        mret = (1 + rets).groupby(rets.index.to_period("M")).prod() - 1
        mret.index = mret.index.to_timestamp()
        wf = at.research.walk_forward_selection(mret)
        print(f"walk-forward over these 3 (1957+): {(1 + wf).prod() ** (12 / len(wf)) - 1:.1%}")

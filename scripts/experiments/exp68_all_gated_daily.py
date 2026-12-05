"""Experiment 68: the new champion (all three sleeves gated by unemployment, checkpoint 58) on DAILY
CRSP 1930-2026, against the daily-trend challenger (Exp 58: 200-day rule with a +-2% band as the trend
sleeve), and one hybrid: the daily 200-day trend sleeve with the gated valuation and recovery+ sleeves.
Setup as Exp 58 part 2: valuation and recovery+ decided monthly (execution lag 1) and held daily;
Treasuries when out held as cash (no daily bond series); trend gate from NBER 1930-47 + UNRATE;
valuation/recovery gates from UNRATE (1948+). All costs. Variants counted: 1 (the hybrid).

    python scripts/experiments/exp68_all_gated_daily.py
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
is_me = r.groupby(month).cumcount(ascending=False) == 0
me = lvl[is_me]
m_on = (me > me.rolling(10).mean()).astype(float)
sys.argv = sys.argv[:1]
from exp48_unemployment_1929 import gate as unemp_gate  # noqa: E402
weak = unemp_gate.shift(1).reindex(pd.PeriodIndex(me.index, freq="M").to_timestamp()).fillna(True).astype(bool).values
gm_on = pd.Series(np.where(~weak, 1.0, m_on.values), index=me.index)


def daily(sig_monthly):
    return sig_monthly.reindex(r.index).ffill().shift(1).fillna(1.0)


sma200 = lvl.rolling(200).mean()
state, g = 1.0, []
for p, s in zip(lvl, sma200):
    if not np.isnan(s):
        if state and p < s * 0.98:
            state = 0.0
        elif not state and p > s * 1.02:
            state = 1.0
    g.append(state)
guard = pd.Series(g, index=r.index).shift(1).fillna(1.0)

ctx = at.research.Context.default(0.005)


def monthly_to_daily(w):
    w = w.copy()
    w.index = pd.PeriodIndex(w.index, freq="M") + 1
    return pd.Series(w.reindex(month).values, index=r.index).ffill().fillna(0.0)


u = L.unemployment_rising()
val = monthly_to_daily(L.CappedValuationLeverage(1.0, 2.0, 0.5, 3.0).weights(ctx.px)["stocks"])
rec = monthly_to_daily(at.RecoveryLeverage(2.0, 3.0, 0.15, signal="either", off_lev=2.0).weights(ctx.px)["stocks"])
gval = monthly_to_daily(L.GatedValuationLeverage(u).weights(ctx.px)["stocks"])
grec = monthly_to_daily(L.GatedRecovery(u).weights(ctx.px)["stocks"])
ERAS = {"1930-1956": ("1930", "1956"), "1957-1990": ("1957", "1990"), "1991-2026": ("1991", "2026")}


def run_exposure(E, fin):
    net = E * r - (E - 1).clip(lower=0) * (rf + fin / 252) + (1 - E).clip(lower=0) * rf \
        - E.diff().abs().fillna(0) * 0.001
    return net["1930":]


V = {"previous champion (trend gated)": (3 * daily(gm_on) + val + rec) / 3,
     "daily-trend challenger (Exp 58)": (3 * guard + val + rec) / 3,
     "NEW champion (all three gated)": (3 * daily(gm_on) + gval + grec) / 3,
     "hybrid: daily trend + gated val/rec": (3 * guard + gval + grec) / 3}
pd.set_option("display.width", 220)
for fin in (0.005, 0.015):
    rows, rets = {}, {}
    for k, E in V.items():
        x = run_exposure(E, fin)
        rets[k] = x
        row = {e: at.metrics.cagr(x[a:b], 252) for e, (a, b) in ERAS.items()}
        row["worst era"] = min(row.values())
        w = (1 + x["1940":]).cumprod()
        row["max DD 1940+"] = float((w / w.cummax() - 1).min())
        row["worst year"] = float(((1 + x).groupby(x.index.year).prod() - 1).min())
        row["2022"] = float((1 + x["2022"]).prod() - 1)
        rows[k] = row
    print(f"\nWhole ensemble on daily CRSP 1930-2026, financing +{fin:.1%}, all costs:\n")
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.1%}"))
    if fin == 0.005:
        df = pd.DataFrame(rets)
        mret = (1 + df).groupby(df.index.to_period("M")).prod() - 1
        mret.index = mret.index.to_timestamp()
        wf = at.research.walk_forward_selection(mret)
        print(f"walk-forward over these 4 (1957+): {(1 + wf).prod() ** (12 / len(wf)) - 1:.1%}")

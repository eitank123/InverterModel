"""Experiment 65: a 4th sleeve of trend-following Treasuries (2x, 3x) in equal quarters with the
champion's sleeves (Hurst, Ooi & Pedersen 2017). Variants counted: 2 (iteration 28).

    python scripts/experiments/exp65_bond_trend_sleeve.py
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
    cands = {c.name: ctx.run(c.build()).returns for c in L.iteration_28()}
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
        b = ctx.run(L.BondTrend(1.0)).returns
        print(f"  correlation of the 1x bond-trend sleeve with the champion (monthly): {b.corr(champ):.2f}")

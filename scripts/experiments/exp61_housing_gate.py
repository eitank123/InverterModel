"""Experiment 61: housing starts as the growth gate on the trend sleeve (Leamer 2007, 'Housing IS
the Business Cycle', NBER w13428). Weak = HOUST below its 12-month average (the champion's own test,
applied to a different, earlier-leading series); before 1959 the unemployment gate is used.
Variants counted: 2 (iteration 25: housing alone; fixed 50/50 unemployment + housing).

    python scripts/experiments/exp61_housing_gate.py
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
    cands = {c.name: ctx.run(c.build()).returns for c in L.iteration_25()}
    print(f"\nfinancing +{fin:.1%}")
    for name, r in [("champion (unemployment gate)", champ), *cands.items()]:
        b = at.research.beats_everywhere(r, champ)
        e = [v[0] for k, v in b.items() if k != "passes"]
        w = (1 + r["1959":]).cumprod()
        print(f"{name:62s} " + "  ".join(f"{v:5.1%}" for v in e) + f"   worst {min(e):5.1%}"
              f"   DD 1959+ {float((w / w.cummax() - 1).min()):5.0%}   beats champion: {b['passes']}")
    if fin == 0.005:
        gate_h, gate_u = L.housing_falling()["1960":], L.unemployment_rising()["1960":]
        print(f"months weak: housing {gate_h.mean():.0%}, unemployment {gate_u.mean():.0%}, "
              f"agreement {(gate_h == gate_u.reindex(gate_h.index)).mean():.0%}")
        allr = pd.DataFrame({"champion": champ, **cands, "old champion": ctx.run(L.ensemble(3.0)).returns}).dropna()
        wf = at.research.walk_forward_selection(allr)
        print(f"walk-forward over these 4 (1957+): {(1 + wf).prod() ** (12 / len(wf)) - 1:.1%}")

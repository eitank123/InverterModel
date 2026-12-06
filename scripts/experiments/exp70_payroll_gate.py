"""Experiment 70: fixed 50/50 of the all-gated champion on unemployment and on payrolls (PAYEMS
below its 12-month average; Chen et al. NBER w15219). US only. Variants counted: 1 (iteration 31).

    python scripts/experiments/exp70_payroll_gate.py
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
    champ = ctx.run(L.ensemble_all_gated()).returns
    cands = {c.name: ctx.run(c.build()).returns for c in L.iteration_31()}
    print(f"\nfinancing +{fin:.1%}")
    for name, r in [("champion (all sleeves gated)", champ), *cands.items()]:
        b = at.research.beats_everywhere(r, champ)
        e = [v[0] for k, v in b.items() if k != "passes"]
        w = (1 + r["1959":]).cumprod()
        print(f"{name:62s} " + "  ".join(f"{v:5.1%}" for v in e) + f"   worst {min(e):5.1%}"
              f"   DD 1959+ {float((w / w.cummax() - 1).min()):5.0%}   beats champion: {b['passes']}")
    if fin == 0.005:
        allr = pd.DataFrame({"champion": champ, **cands}).dropna()
        wf = at.research.walk_forward_selection(allr)
        print(f"walk-forward over these 2 (1957+): {(1 + wf).prod() ** (12 / len(wf)) - 1:.1%}")


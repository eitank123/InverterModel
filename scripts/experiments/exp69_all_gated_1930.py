"""Experiment 69: the checkpoint-58 champion (unemployment gate on all three sleeves) over 1930-1947
with the NBER unemployment series of Exp 48 on every sleeve, not just the trend sleeve.
A check of the champion (W49 idea), not a new variant. Variants counted: 0.

    python scripts/experiments/exp69_all_gated_1930.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.argv = sys.argv[:1]
import algotrading as at  # noqa: E402
import loop as L  # noqa: E402
from exp48_unemployment_1929 import ERAS, ctx, dd, era, gate, rets  # noqa: E402

print("\n--- Exp 69: every sleeve gated, NBER unemployment from 1930 ---")


def all_gated(w):
    return at.Blend({L.MacroGatedTrend(w): 1 / 3, L.GatedValuationLeverage(w): 1 / 3, L.GatedRecovery(w): 1 / 3})


rows = {"previous champion, NBER gate (trend only)": rets(ctx.run(L.ensemble_trend_sleeve(L.MacroGatedTrend(gate)))),
        "champion, gate from 1948 (as promoted)": rets(ctx.run(L.ensemble_all_gated())),
        "champion, NBER gate from 1930": rets(ctx.run(all_gated(gate)))}
print("eras: " + ", ".join(f"{a_}-{b_}" for a_, b_ in ERAS))
for k, r in rows.items():
    yrs = (1 + r["1930":"1947"]).groupby(r["1930":"1947"].index.year).prod() - 1
    print(f"{k:44s} " + "  ".join(f"{v:6.1%}" for v in era(r)) + f"   max DD 1930-1947 {dd(r, '1930', '1947'):.0%}"
          f"   worst year 1930-47 {yrs.min():.0%} ({yrs.idxmin()})")
print("NBER all-gated beats NBER trend-only everywhere:",
      at.research.beats_everywhere(rows["champion, NBER gate from 1930"],
                                   rows["previous champion, NBER gate (trend only)"])["passes"])

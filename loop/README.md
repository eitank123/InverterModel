# The improvement loop

Goal: the highest **expected long-run growth**. Lower confidence and bigger swings are
acceptable; ruin is not.

## One round
1. **Checkpoint review** (every round): read `leaderboard.csv`, `checkpoints.json` and the
   research log. Search the literature for an approach the loop has *not* tried yet. Write a
   checkpoint entry: what was found and what the next round tries, and why.
2. **New candidates**: add an `iteration_N()` to `scripts/loop.py`. Each candidate is a
   strategy builder plus a parameter grid.
3. **Evaluate** (`python scripts/loop.py --iter N --report --frontier`):
   * parameters chosen on 1957–1990 only, by highest growth;
   * judged on the untouched 1991–2026 test;
   * crash stress: the worst historical one-day falls applied to the exposure held at the time
     (a loss of 100% or more is ruin);
   * forward view: 10-year simulations at today's valuations (median, average wealth, chance of loss);
   * two financing levels (cash + 0.5% futures-like, cash + 1.5% margin) and a "fits a 2× margin
     account" flag.
4. **Real-time simulation** (`python scripts/live_sim.py`): play-money accounts that started
   2026-10-23 advance by every new real trading day (FRED data), with every cost charged.
   Nothing is backfilled. (`scripts/paper_trade.py` keeps the older monthly ledger.)
   Also run `python scripts/forward_kf.py`: a delayed forward test (Ken French CRSP data, about a
   month late) of the Exp 31 candidates whose ETFs have no free real-time feed here.
   `live_sim.py` also runs the Polymarket forward paper ledger (`scripts/polymarket_paper.py`, Exp 32).
   Meta-allocation research loop: `scripts/experiments/exp37_meta.py` (rounds logged to `loop/meta_rounds.json`).
5. **Dashboard** (`python scripts/export_dashboard.py`): writes `loop/dashboard/*.json`, which are
   uploaded to the Algo Trading Lab dashboard.
6. Commit and push.

## Rules that stop the loop from fooling itself
The strategy will trade data nobody has seen, so it must not be fitted to particular past years.
* Parameters are chosen on 1957–1990 only, and only from short grids of round, published values
  (10-month average, 12-month momentum, 2×/3×).
* **Champion rule (since checkpoint 7): best WORST era.** A strategy is judged in four eras:
  1880–1929 and 1930–1956 (never used to choose anything), 1957–1990 (train) and 1991–2026
  (test, which has been looked at by many rounds and is now partly "used"). A challenger must not
  lose to the incumbent in any era (`research.beats_everywhere`) and must not raise the chance of
  ruin.
* Prefer combining independent effects with fixed equal weights over picking the single best fit.
* Count every variant tried. The walk-forward selection return (`research.walk_forward_selection`:
  each year pick the best strategy on data known then) is the honest estimate of what the loop
  itself delivers. Backtest numbers of the hand-picked champion are an upper bound.
* The only truly unseen data is the forward paper record (from 2026-09).
* **Out-of-sample market check (since checkpoint 10):** report each champion candidate's testable
  sleeves on Japan 1950–2026 (`scripts/experiments/exp19_japan_out_of_sample.py`). The trend
  filter worked there; 3× leverage came close to ruin (−94%).
* **12-market check (since checkpoint 11):** `scripts/experiments/exp20_twelve_markets.py` runs the
  US rules on 12 other markets. Candidates report median growth, worst-country growth and worst
  drawdown there, and anything that goes to zero in any market is excluded.
* Directions already explored (see checkpoints) are not re-run unless something changed (new data,
  a new constraint, a bug fix).

## Directions explored so far
Leverage on trend-filtered portfolios · stock/bond mixes · Gayed-Bilello levered S&P ·
volatility targeting · trend-strength leverage · valuation-scaled Kelly · leveraged bonds ·
≤2× deployable variants · drawdown brake · levered dual momentum · Sell-in-May seasonality (watch list; on the champion Exp 64: rejected, worst era 10.8%) · 4th sleeve of trend-following Treasuries 2x/3x (Exp 65: rejected, worst era 12.0%/11.7%; correlation 0.03 but low return) ·
recovery leverage · exit signals (SMA10 / 12-month momentum / either / both) · bonds as the risk-off asset ·
bond-trend gate · equal-weight ensembles · growth-trend timing (earnings) · multi-horizon (1/3/12-month) trend · daily 200-day exits (Exp 18, one era only; live account) · Japan out-of-sample test (Exp 19) · 12-market test (Exp 20) · global 13-market trend sleeve (Exp 21) · leverage frontier across 13 markets (Exp 22) · country momentum rotation (Exp 23) · risk-parity sleeve weights, 4th variance-managed sleeve (round 10) · synthetic no-trend world (Exp 24) · whipsaw monitor (weekly report) · tax-aware rebalancing bands (Exp 25) · 'either' signal on the trend sleeve (round 11).

## Open directions (candidates for coming rounds)
Turn-of-month leverage tilt (McConnell & Xu 2008 FAJ: the four-day window from the last trading day of a month through the third of the next carried the whole 1926-2005 premium; Han, Han & Tian 2025 FRL say it is fading, so test 1957-2026 daily with costs and require the 1991-2026 era to hold) · Daily-band whipsaw diagnostic (exits near lows then late re-entry; cost per whipsaw vs crash losses avoided, 1950-2026) · asymmetric buffer on the daily 3x sleeve: exit below 200d-2%, re-enter above the plain 200d (Morningstar buffer logic) · Zakamulin's 3.5% envelope as a fixed published band (low prior: Clare et al. 2013 find no daily-vs-monthly edge beyond ~100-day averages) ·
Diagnostic: forward S&P returns after "trend out, gate healthy" month-ends vs "trend out, gate weak" (1948-2026; the cost of the gate's bet) · intramonth 10% stop-loss on the 3x trend sleeve, daily CRSP (low prior: Clare et al. 2013 find stops add no value on the S&P) ·
Live earnings data for the valuation sleeve ·
deployable 2x global sleeve via country ETFs, momentum-ranked (Exp 23; needs ETF data) ·
synthetic-market tests (does the ensemble earn on markets with no trend / no mean reversion?) ·
turn-of-month leverage overlay (Exp 26: rejected, loses to constant leverage) ·
news tone at 1 day to 3 months (Exp 28-29: rejected) · neural-net industry picking daily/weekly/monthly (Exp 30: rejected) ·
short side, volatility-managed overlay, short-term reversal (Exp 31: rejected) ·
weekly tranching of the monthly trade (Exp 39: helps the plain rule, but the 2% band alone is better) ·
equal-weight stock leg (Exp 40: +0.5-1 point unlevered, worse once levered) ·
lifecycle de-leveraging (Ayres-Nalebuff) ·
inflation-regime leverage cut, CPI >= 5% and rising (Exp 41: rejected, worst era 13.0% vs 13.1%) ·
yield-curve inversion and credit-spread warnings (Exp 42: rejected; inversion ties the worst era, -1.8 points 1991-2026) ·
52-week-high / all-time-high anchors as a 4th sleeve (Exp 43: rejected, worst era 12.2-12.3%, correlation 0.9 with the champion) ·
sleeve reset monthly vs yearly vs never (Exp 44: yearly ties, never is worse; keep monthly) ·
12-7 month (Novy-Marx) momentum for the trend sleeve, alone or in a 3-horizon vote (Exp 45: rejected, worst era 12.2% / 11.4%) ·
growth-trend gate on the trend sleeve with unemployment (Exp 46: PROMOTED, worst era 13.9%) and industrial production (13.0%, rejected) ·
real-time (Philadelphia Fed vintage) check of the unemployment gate (Exp 47: holds, worst era 14.2%) ·
unemployment gate on NBER data 1930-1947 (Exp 48: helps, 3.1% vs 1.9%/yr; 1880-1929 still untested) ·
unemployment gate on the valuation sleeve too (Exp 49: +0.2 worst era, tie at margin rates, deeper bad years; watch list) ·
unemployment gate on the recovery+ sleeve too / on all three sleeves (Exp 66: PROMOTED all three, worst era 14.9%, real-time 15.2%; deeper drawdowns abroad) ·
50/50 all-gated champion + ungated ensemble (Exp 67: US worst era 14.1%, fails; abroad worst market 9.1% vs 5.9% and shallower drawdowns in 9 of 11; watch list, read off two live accounts) ·
Sahm rule and jobless-claims gates instead of the 12-month average (Exp 50: rejected, 11.9% / 13.6%) ·
housing starts as the growth gate, alone or 50/50 with unemployment (Exp 61: rejected, worst era 13.8% / 13.9% tie, -0.5 to -1.0 points 1991-2026) ·
world trend breadth (12 OECD markets) AND/OR the unemployment gate (Exp 62: rejected, worst era 13.3% / 13.1%) ·
unemployment gate on Japan and 11 other markets (Exp 51-52: growth about neutral, deeper drawdowns in most; champion kept, evidence downgraded) ·
bear-market override (-20%) on the gate (Exp 53: rejected, fires too late; Japan -83%) ·
50/50 plain and gated trend sleeve (Exp 54: US 13.6%, most robust abroad; new account champion_half_half) ·
Fed-tightening leverage cut (Exp 55: rejected, -3.7 points 1930-56, -5.6 since 1991) ·
daily 200-day trend sleeve / crash guard (Exp 58: daily CRSP 1930-2026 worst era 15.6% vs 14.2% for the ensemble, smaller drawdowns, but lower 1991-2026 and slightly worse in Japan; new account champion_daily_trend) ·
50/50 daily + monthly trend sleeve (Exp 59: worst era 15.1%, fails 1991-2026 by 0.6; no new account) ·
golden cross 50/200 and daily-checked 12-month momentum instead of the 200-day band (Exp 63: rejected, ensemble worst era 12.5% / 13.9% vs 15.6%) ·
daily 200-day trend sleeve + gated valuation/recovery (Exp 68: daily-data worst era 16.9% vs 15.5%, -58% vs -67% DD, but 1991-2026 21.2% vs 22.1%; new account hybrid_daily_gated) ·
payroll gate (PAYEMS) 50/50 with the unemployment gate (Exp 70: rejected, worst era 13.1%, DD -63%; payrolls weaken too late) ·
all-gated champion over 1930-47 with NBER unemployment on every sleeve (Exp 69: holds, 5.0% vs 3.1%/yr 1930-47; 1937 -57% vs -49%) ·
deep-bear (-30%) guard for the all-gated champion (Exp 71: rejected; no help abroad, inactive in the US) ·
next: a pre-1930 daily index for the daily trend sleeve (Stooq Dow 1896+ blocked by the proxy here) ·
one-week confirmation of daily-rule re-entries/exits (Exp 60: rejected, worst era 14.8%/14.2% vs 15.6%) ·
presidential-cycle (midterm-year) leverage cut (Exp 56: rejected, worse in every era) ·
trending Treasuries instead of cash in the valuation sleeve (Exp 57: tie in the worst era; watch list) · combining valuation and trend leverage ·
sector momentum as the stock leg (Exp 27: worst era +3.6 points 1927-2026; needs a sector-ETF daily price feed for a live account, and a pre-1926 proxy) ·
diversified stock leg x2/3 (Exp 31: worst era 16.1% vs 13.6%, drawdown since 1940 -50% vs -68%, max 2x
so a margin account holds it; needs sector/momentum/value ETF prices for a live account) ·
second news-tone source (GDELT blocked here) ·
more markets once data access is allowed.

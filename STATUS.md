# Project status

_Last updated: 2026-11-03 (Exp 26-31: sectors, news, neural nets, combinations)_

> **Lead challenger (Exp 31, 2026-11-03): same three sleeves, but the stock part is an equal-thirds mix of
> industry momentum, stock momentum and value, at 2/3 of the champion's leverage (never above 2x).**
> CRSP 1927-2026: worst era 16.1% vs 13.6%, whole period 17.1% vs 17.4%, drawdown since 1940 -50% vs -68%,
> months more than 30% under water 15% vs 25%. More growth where it matters and much less pain. Not yet
> the champion: no 1880-1929 data and no free real-time ETF feed; forward-tested by `scripts/forward_kf.py`.
> Rejected the same day: neural-net industry picking (daily -9.5%/yr after costs and tax), news timing at
> any horizon, shorting in downtrends, volatility timing, short-term reversal.

> **Champion (checkpoint 58, 2026-12-04):** the same unemployment gate on all three sleeves (3× trend,
> valuation, recovery+): each obeys its trend exit only while US unemployment is above its 12-month average.
> Eras 15.4% / 15.9% / 14.9% / 23.7% (worst 14.9% vs 13.9%); real-time vintages 15.2% vs 14.2%; passes
> beats_everywhere at both financing levels. Caveats: no gate before 1948 (1880–1929 unchanged); worst year
> −39.5% vs −34.3%; last 5 years on real ETFs $207.2k vs $212.9k; abroad growth about neutral with deeper
> drawdowns in 10 of 11 markets (Germany −89%). Walk-forward over the 20 ensemble variants of iterations
> 17–29: 18.8%/yr 1957–2026, 13.8% in 1957–1990. New play-money account `champion_all_gated`. On daily CRSP 1930–2026 (Exp 68) it beats the previous champion (15.5% vs 14.2% worst era) but loses most in 2022 (−43%); on NBER unemployment 1930–47 (Exp 69) gating every sleeve also helps (5.0% vs 3.1%/yr; 1937 −57% vs −49%); a hybrid with the daily 200-day trend sleeve runs as `hybrid_daily_gated` (worst era 16.9% on daily data, fails only 1991–2026).
>
> **Previous champion (checkpoint 38, 2026-11-18):** the same three sleeves, but the 3× trend sleeve obeys its
> 10-month exit only while US unemployment is above its 12-month average (growth-trend timing,
> Philosophical Economics 2016). Eras 15.4% / 15.0% / 13.9% / 22.6% (worst 13.9% vs 13.1%); passes
> beats_everywhere at both financing levels; same max drawdown since 1948 (−53%). Caveats: no
> unemployment data before 1948, so 1880–1947 is just the old champion; bad years can be worse
> (2022 −30% vs −21%, 1973 −34% vs −30%); last 5 years on real ETFs $219.8k vs $244.8k; 1 of 3
> growth-trend variants passed (earnings and industrial production did not). Real-time check (Exp 47, unemployment as first published): worst era 14.2%, still passes. On NBER
> unemployment data for 1930-1947 (Exp 48) it also helps: 3.1% vs 1.9%/yr. **Outside the US (Exp 51-52)
> it is about growth-neutral and deepens drawdowns in most markets (Japan -80% vs -72% for the mix)**:
> treat the gain as an upper bound and the tail risk as higher than the old champion's. A 50/50 hedge of the
> two trend rules (Exp 54) is the most robust version abroad and runs as account `champion_half_half`. Walk-forward over the
> 18 ensemble variants of 17-20 Nov: 17.3%/yr 1957–2026, but only 11.1% in 1957–1990 (vs 13.9% hand-picked). New play-money account `champion_unemployment`.
>
> **Strongest open challenger (Exp 58, 2026-11-21):** the same ensemble with its trend sleeve decided daily
> (200-day rule): best worst era on daily CRSP 1930-2026 (15.6% vs 14.2%) and smaller drawdowns, but lower
> growth since 1991 and untested before 1930. Runs as account `champion_daily_trend`.
>
> **Previous champion (round 8):** equal thirds of 3× S&P trend, valuation-scaled leverage and recovery+.
> It is chosen by its worst era across 1880–2026, not by the best backtest:
> - eras: 15.4% / 14.6% / 13.1% / 21.3%;
> - 5-year full-cost: 19.6%/yr with a −26% max drawdown (after the 2023+ data fix); 15.7%/yr after 25% capital-gains tax (S&P 500: 13.1% / 10.4%);
> - 1957–2026 after 25% tax: 12.1–12.5%/yr vs 10.2% for the S&P. In a taxable account the long-run edge is about 2 points a year; trade only beyond a 10% band (Exp 25);
> - forward 10-year median about 4.7%/yr.
>
> Real-time selection would have earned about 15%/yr on 1991–2026, not the champion's 21%. Treat backtest numbers as upper bounds.
>
> **Out-of-sample warning (Exp 19, Japan 1950–2026):** the trend filter worked there, but 3× leverage came close to ruin (−94%). A champion-like mix fell −87%.
> A lower-leverage ensemble fell −61% in Japan. On US history it has a worst era of 11.7% vs 13.1% and a max drawdown of −39% vs −53%. It runs in the real-time simulation for comparison.

> **Reality check on returns.** The stock market's long-run average is about 10%/yr (9.4% since 1871, 10.7% since 1957).
> The 18–20% figures in this repo are **2–3× leveraged** results from unusually strong periods (1991–2026, 2021–2026).
> They come with −45 to −50% drawdowns. At today's valuations the expected 10-year return is about 4–5%/yr for every candidate,
> including the champion. Taxes are not included.

## Where we are
**Roadmap:** Phase 1 (simulator) ✅ · Phase 2 (research hygiene) ✅ · Phase 3 (real data) mostly ✅ ·
Phase 4 (math / signal processing) started.

| Area | State |
|---|---|
| Backtester | Single asset + portfolios, costs, cash interest, leverage with borrow spread, any bar frequency |
| Statistics | Variance ratio, Hurst, Newey-West OLS, out-of-sample R², block bootstrap, Kelly, Probabilistic/Deflated Sharpe |
| Data | S&P 500 + 10y bonds monthly 1871–2026 (bonds reliable only from 1953) · CAPE/earnings to 2023 · DJIA daily 2007–16 · 50k headlines |
| Experiments | 15, all reproducible (`scripts/experiments/`); `scripts/today.py` prints current signals |
| Tests | 50 passing |
| Trading | `broker.py`: paper broker, Alpaca adapter, safety limits; `scripts/rebalance.py` (offline demo works; live needs keys + network) |

## The honest bottom line
1. **Markets are close to a random walk.** The only structure that survived testing is a weak trend at
   about 12 months and valuation mean reversion at about 10 years (Exp 6, 7).
2. **The trend filter (hold each asset only above its 10-month average) is crash insurance, not alpha.**
   Since 1957: drawdown −15% vs −27% for 60/40 (robust: 100% of bootstrap resamples), excess Sharpe
   0.63 vs 0.59 (not significant). It wins in slow bear markets and loses in V-shaped rebounds.
   Against a vol-matched constant-exposure control it still has smaller drawdowns (≈90% bootstrap
   probability), and synthetic tests show that happens only when markets trend (Exp 12).
   Implement it on month-end closes, or with a daily SMA-200 and a ±2% band (Exp 13).
   Its risk-adjusted edge is era-dependent: absent in 1957–1990, present in 1991–2026 (Exp 14).
3. **At today's valuations (CAPE ≈ 41) every candidate is expected to earn about 4–5%/yr nominal over 10
   years.** The candidates differ in downside: P(10-year loss) is 23% for the S&P 500 and 2.7% for the filtered 60/40.
4. **Leverage is a dial, not an edge.** Kelly says 3.6× on stocks; history says 4× is ruin.
   60/40+SMA10 at 1.5× → 9.5%/yr since 1957 (10.9% on the untouched 1991–2026 test), max DD −23%.
   Kelly sizing, ridge regression and a neural net added nothing (negative out-of-sample R², Exp 15).
   Leverage only pays with cheap financing (futures, or about 1–1.5% over cash).

## Annual profits (simulated, monthly data)
| | 2024 | 2025 | 2026 YTD | last 12m | 10y p.a. |
|---|---|---|---|---|---|
| S&P 500 | +30.3% | +15.8% | +13.2% | +18.3% | 15.5% |
| 60/40 | +19.3% | +11.2% | +9.2% | +12.6% | 9.6% |
| 60/40 + SMA-10 (frozen) | +19.1% | +3.6% | +9.2% | +12.6% | 8.0% |
| 60/40 + SMA-10 ×1.5 | +27.6% | +3.6% | +12.4% | +17.2% | 11.0% |
| Professional trend funds (SG Trend Index) | ≈ +2.6% | ≈ +2.4% | n/a | n/a | n/a |

## Current signal (2026-09)
Stocks and bonds are both above their 10-month averages, so the frozen rule holds 60% stocks / 40% bonds (`python scripts/today.py`).

## Corrections made this round
* "P(trend filter beats 60/40) = 99.5%" was withdrawn. It was inflated by fake-smooth pre-1953 bond data and by
  counting cash interest in Sharpe. See research log, Exp 11.
* Bond "momentum" was carry (Exp 6).

## Blockers
* **Network:** Yahoo/Stooq/FRED/news sites are blocked; only GitHub and PyPI work. Without more markets
  (commodities, currencies, international) we can't test where trend following really earns.
* **Anthropic API key:** for `news.ClaudeScorer`.

## Next steps
1. Paper trading the frozen rule via Alpaca or IBKR (docs/AUTOMATION.md).
2. Breadth: 20+ markets (needs data access).
3. Firm-level news + LLM scoring.

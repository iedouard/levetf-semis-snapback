# Pre-specified extensions (written 27 Nov 2026, before any QQQ intraday data was downloaded)

These tests are fixed in advance and will be reported whatever they show. No parameter below
will be changed after seeing results; any deviation will be stated in the manuscript.

## E1. Nasdaq-100 replication
- Funds: TQQQ (+3), SQQQ (−3), QLD (+2), QID (−2), PSQ (−1); index NDX; traded ETF QQQ; hedge SPY.
- Same code, features, LightGBM settings, walk-forward years (2018–2026), decision time (15:50),
  targets, cost grid and robustness tests as the semiconductor study. Liquidity = NDX reported turnover.
- Questions, answered with the same statistics as the main study:
  1. Is the 15:30–close move reversed by 10:00 the next day (slope of snapback on late return), by period?
  2. Do flow features raise the out-of-sample IC of the market-neutral snapback (QQQ − beta × SPY)?
  3. Does the real model beat the across-year and within-year placebos?
  4. **The only trading rule carried over:** fade the QQQ-vs-SPY move on days with flow intensity
     above 10% of reported turnover (the ex-post lead from the semiconductor study), at 1 and 2 bp per side.
     This is its out-of-sample check on a second market.

## E2. Flow net of creations and redemptions (semiconductors)
- Ivanov and Lenkey (2018): capital flows offset rebalancing. Proxy known at t: yesterday's net creations,
  ΔShares(t−1) × NAV(t−1) × L, added to the rebalancing estimate with its sign.
- Test: replace the three flow features by their net versions; compare out-of-sample IC with the gross version.

## E3. Unsupervised regime detection (semiconductors)
- Two-state Gaussian hidden Markov model on daily SOXX realized volatility and the VIX, fitted each
  walk-forward year on training data only; the filtered state probability (no smoothing, no look-ahead)
  is added as a feature, and the model is evaluated by regime.
- Test: out-of-sample IC and Sharpe overall and in the high-volatility state, with and without the regime feature.

## Deviation log
- 27 Nov 2026, after downloading QQQ but before running any model: QQQ's closing-minute bar mixes the
  auction with after-hours prints. A closing-price sensitivity (auction-minute VWAP) was added for
  BOTH markets. The pre-specified definition remains the primary result.

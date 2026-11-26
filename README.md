# Yield Curve Factors, Rate Regimes and Interest-Rate Forecasting

What drives the US Treasury curve, which "rate regimes" has it moved through since 2000, and can next month's change in the 10-year yield be forecast? This project extracts level/slope/curvature factors with PCA, finds regimes with K-means, relates them to the macro backdrop, and tests linear and gradient-boosting forecasts against a no-change benchmark on 2022–2026 data, with explicit checks against look-ahead leakage.

## Key results

| | |
|---|---|
| Factors | PC1 explains **92.1%** of the variance of six standardized yields; PC1–PC3 together 99.9% (level, slope, curvature) |
| Curve dynamics | monthly 3M and 10Y changes correlate only 0.22 and move in opposite directions in 40% of months |
| Regimes | four K-means regimes that are mostly rate-level states: zero bound, low rate, mid-rate transition, high rate/inverted |
| Forecasting | **no model beats no-change** for next-month 10Y moves: test RMSE 29.2 bp (no change) vs 30.0–32.1 bp; directional accuracy 43–49% |

## Data

All inputs are **public [FRED](https://fred.stlouisfed.org/) series**, sampled to calendar month-ends from January 2000 to August 2026 (320 months). The file isn't included. Build `data/treasury_macro_monthly_2000_2026.csv` with these columns:

| Column | FRED series | Monthly treatment |
|---|---|---|
| `DGS3MO`, `DGS1`, `DGS2`, `DGS5`, `DGS10`, `DGS30` | same IDs (constant-maturity Treasury yields, daily) | last non-missing observation in the month |
| `FEDFUNDS` | FEDFUNDS | monthly average |
| `CPI_YOY` | CPIAUCSL | 100 × (CPI<sub>t</sub> / CPI<sub>t−12</sub> − 1) |
| `UNRATE` | UNRATE | as published |
| `USREC` | USREC | NBER recession flag |

Known gaps are kept as missing, never filled: the 30-year bond was suspended (DGS30 missing March 2002 to January 2006), and CPI and unemployment are missing for October 2025 (BLS shutdown).

**Splits:** train 2000–2018, validation 2019–2021, test 2022 onward. Forecasting rows: 179 / 35 / 53. The scaler, PCA and K-means are fit on complete-yield training months only. Macro predictors are lagged one month, and October and November 2025 are excluded as forecast origins (September's jobs data was released late, and October's macro data is missing). The data are revised (not point-in-time vintages), so this is a retrospective out-of-sample test, not a real-time backtest.

## Method

1. **Curve and spreads:** yields, 10Y–2Y and 10Y–3M spreads, inversions, and co-movement of the short and long ends.
2. **PCA** on standardized yields: explained variance, loadings and factor scores.
3. **Regimes:** K-means (K = 4) on PC scores, fit on training months and applied unchanged afterwards.
4. **Macro by regime:** Fed funds, inflation, unemployment and recession frequency in each regime.
5. **Forecasting** the next-month 10Y change (bp) from PCs, spreads, the trailing 10Y change and lagged macro variables, with and without regime dummies:
   - Model 0: no-change benchmark
   - Model 1: linear regression
   - Model 2: gradient boosting (18-setting grid chosen on validation RMSE)
6. **Leakage checks:** eight asserts, including a truncation test that deletes all data after each forecast origin, rebuilds the features with the fitted scaler, PCA and K-means, and confirms that nothing changes.

## Findings

- **Three factors describe the curve, and one dominates.** PC1 (92.1%), PC2 (7.2%) and PC3 (0.6%) have the classic level, slope and curvature loadings, with a hump at 5 years.
- **The curve's ends often disagree.** The 10Y–2Y curve was inverted in 47 months and the 10Y–3M curve in 56.
- **Regimes are descriptive, not causal.** They line up with distinct macro conditions (e.g. unemployment 8.7% and Fed funds 0.14% in the zero-bound regime vs 4.2% and 5.0% in the high-rate regime). Some episodes (COVID, the 2021 inflation surge, the 2023–24 inversion without a recession) don't fit their regime's average.
- **Next-month 10Y changes aren't predictable here.** On the 53 test months, out-of-sample R² against no change ranges from −0.05 to −0.20, and directional accuracy is at coin-flip level. The regime dummies add nothing: gradient boosting never uses them, because the regimes are thresholds on PC1–PC3, which are already inputs.

![Loadings](figures/loadings.png)

![Regimes over time](figures/regimes_time.png)

![Cumulative gain vs no change](figures/cum_gain.png)

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# build data/treasury_macro_monthly_2000_2026.csv from FRED as described above
python build_notebook.py          # assembles cells/step*.py into yield_curve.ipynb, executes it, exports HTML
```

## Repo layout

```
yield_curve.ipynb      full analysis with outputs
cells/step01–08_*.py   notebook source, one file per step (# %% cell markers)
build_notebook.py      builds and executes the notebook from cells/
figures/               figures produced by the notebook
```

## License

MIT. See [LICENSE](LICENSE).

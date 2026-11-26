# %% [markdown]
# # Yield Curve Factors, Rate Regimes, and Interest-Rate Forecasting
#
# **Author:** Harpreet Singh Anand  |  **Data:** FRED Treasury and macro series, not included (see README)
#
# Data: `Treasury_Macro_Monthly_2000_2026.csv` (FRED, frozen Sep 25, 2026 download). 320 month-end rows, Jan 2000 - Aug 2026.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)
plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

FIG = "figures/"   # saved copies of plots

YIELDS = ["DGS3MO", "DGS1", "DGS2", "DGS5", "DGS10", "DGS30"]
LABELS = ["3M", "1Y", "2Y", "5Y", "10Y", "30Y"]
MAT = [0.25, 1, 2, 5, 10, 30]   # maturity in years, used for the x-axis of curve plots
MACRO = ["FEDFUNDS", "CPI_YOY", "UNRATE", "USREC"]

# one color per maturity, short (light) to long (dark), since maturity is ordered
COLS = plt.cm.viridis(np.linspace(0.85, 0.05, 6))

# %% [markdown]
# ## 1. Examine and clean the data

# %%
df = pd.read_csv("data/treasury_macro_monthly_2000_2026.csv", parse_dates=["date"])
df = df.sort_values("date").set_index("date")
print(df.shape)
print("first month:", df.index.min().date(), " last month:", df.index.max().date())
df.head()

# %%
# basic calendar checks: one row per month and no missing months
full_cal = pd.period_range(df.index.min(), df.index.max(), freq="M")
print("duplicate months:", df.index.to_period("M").duplicated().sum())
print("missing calendar months:", len(full_cal) - len(df))
print("all dates are month ends:", (df.index == df.index + pd.offsets.MonthEnd(0)).all())

# %% [markdown]
# ### Missing observations

# %%
miss = pd.DataFrame({"n_missing": df.isna().sum(), "n_available": df.notna().sum()})
miss["first_missing"] = [df.index[df[c].isna()].min().strftime("%Y-%m") if df[c].isna().any() else "" for c in df.columns]
miss["last_missing"] = [df.index[df[c].isna()].max().strftime("%Y-%m") if df[c].isna().any() else "" for c in df.columns]
miss

# %%
# is the DGS30 gap one contiguous block? (47 months Mar 2002 - Jan 2006 expected)
gap = df.index[df["DGS30"].isna()]
expected = pd.date_range("2002-03-31", "2006-01-31", freq="ME")
print("DGS30 missing months:", len(gap), "| contiguous Mar 2002 - Jan 2006:", gap.equals(expected))
print("CPI_YOY / UNRATE missing:", list(df.index[df["CPI_YOY"].isna()].strftime("%Y-%m")),
      list(df.index[df["UNRATE"].isna()].strftime("%Y-%m")))

# months with all six yields observed
complete6 = df[YIELDS].notna().all(axis=1)
print("complete six-yield months:", complete6.sum(), "of", len(df))
print("complete six-yield months in training (2000-2018):", complete6[:"2018"].sum())

# %% [markdown]
# ### How missing observations are handled
#
# - **Keep the full monthly calendar.** No rows are dropped from `df`. All lags and the forecast target (Section 6) are built on this full 320-month calendar first, and rows are filtered only afterwards.
# - **DGS30 (47 months, Mar 2002 - Jan 2006):** Treasury stopped issuing the 30-year bond, so FRED has no constant-maturity value. I do **not** interpolate or fill it. The gap is left blank in the plots. PCA, K-means and forecasting use only the 273 months where all six yields are observed, so PC scores and regimes are also missing during the gap.
# - **CPI_YOY and UNRATE (Oct 2025):** BLS did not collect these during the shutdown. They stay blank. Macro means by regime (Section 5) use available months and I report the counts. In forecasting, Oct 2025 and Nov 2025 are excluded as forecast origins (Section 6).
# - All other columns (the five other yields, FEDFUNDS, USREC) are complete.

# %% [markdown]
# ### Plot of the six Treasury yields

# %%
fig, ax = plt.subplots(figsize=(11, 4.8))
for c, lab, col in zip(YIELDS, LABELS, COLS):
    ax.plot(df.index, df[c], color=col, lw=1.6, label=lab)
ax.axvspan(gap.min() - pd.offsets.MonthEnd(1), gap.max(), color="grey", alpha=0.15,
           label="30Y not published (Mar 2002 - Jan 2006)")
# shade NBER recessions lightly for context
rec = df["USREC"] == 1
for start, grp in df[rec].groupby((~rec).cumsum()[rec]):
    ax.axvspan(grp.index.min() - pd.offsets.MonthEnd(1), grp.index.max(), color="tab:red", alpha=0.07)
ax.set_title("U.S. Treasury yields, month-end, Jan 2000 - Aug 2026 (red shading = NBER recessions)")
ax.set_ylabel("Yield (%)")
ax.legend(ncol=4, fontsize=8, loc="upper right")
plt.tight_layout()
plt.savefig(FIG + "yields.png", dpi=200)
plt.show()

# %% [markdown]
# ### Descriptive statistics for the six yields

# %%
desc = df[YIELDS].describe().T
desc["skew"] = df[YIELDS].skew()
desc["monthly_change_sd"] = df[YIELDS].diff().std()   # sd of month-to-month change (pp)
desc.index = LABELS
desc.round(2)

# %%
# correlation of yield levels across maturities (complete months)
corr = df.loc[complete6, YIELDS].corr()
corr.index = LABELS
corr.columns = LABELS
corr.round(2)

# %% [markdown]
# **Observations**
#
# - The data is clean apart from the documented gaps: 320 month-end rows, no duplicates, no missing calendar months. Only DGS30 (47 months), CPI_YOY (1) and UNRATE (1) have blanks, exactly as the README describes.
# - Average yields rise with maturity (3M 1.99% up to 30Y 3.72%), so on average the curve is upward sloping.
# - Short rates are much more volatile in level (sd 1.99 for 3M vs 1.15 for 30Y). They sit near zero in 2009-2015 and 2020-2021, when the Fed held policy rates at the floor, and then jump above 5% in 2023. This is why the short-end distribution is right-skewed (skew 0.65) while the 10Y and 30Y are nearly symmetric.
# - Month-to-month changes are similar across maturities (sd about 0.21-0.27 pp). The long end moves about as much per month as the short end even though its level varies less over the full sample.
# - All yields are highly correlated, but the correlation falls with the distance between maturities (3M vs 30Y is 0.68). The curve mostly moves together, but not perfectly, which is what the PCA in Section 3 picks up.

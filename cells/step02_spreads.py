# %% [markdown]
# ## 2. Yield-curve slope measures
#
# $Slope_{10Y-2Y,t} = y_{10Y,t} - y_{2Y,t}$ and $Slope_{10Y-3M,t} = y_{10Y,t} - y_{3M,t}$ (percentage points).

# %%
df["S10_2"] = df["DGS10"] - df["DGS2"]
df["S10_3M"] = df["DGS10"] - df["DGS3MO"]
df[["S10_2", "S10_3M"]].describe().round(2)

# %%
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.plot(df.index, df["S10_2"], color="tab:blue", lw=1.6, label="10Y - 2Y")
ax.plot(df.index, df["S10_3M"], color="tab:orange", lw=1.6, label="10Y - 3M")
ax.axhline(0, color="black", lw=0.8)
for start, grp in df[rec].groupby((~rec).cumsum()[rec]):
    ax.axvspan(grp.index.min() - pd.offsets.MonthEnd(1), grp.index.max(), color="tab:red", alpha=0.07)
ax.set_title("Yield-curve slopes (below zero = inverted; red shading = NBER recessions)")
ax.set_ylabel("Spread (pp)")
ax.legend(loc="upper left")
plt.tight_layout()
plt.savefig(FIG + "spreads.png", dpi=200)
plt.show()

# %%
# inversion episodes: runs of consecutive months with a negative spread
def neg_runs(s):
    neg = s < 0
    run_id = (neg != neg.shift()).cumsum()
    out = []
    for _, g in s[neg].groupby(run_id[neg]):
        out.append([g.index.min().strftime("%Y-%m"), g.index.max().strftime("%Y-%m"), len(g), round(g.min(), 2)])
    return pd.DataFrame(out, columns=["start", "end", "months", "min_spread"])

print("months inverted  10Y-2Y:", (df["S10_2"] < 0).sum(), "  10Y-3M:", (df["S10_3M"] < 0).sum())
print("\n10Y-2Y inversion episodes")
print(neg_runs(df["S10_2"]).to_string(index=False))
print("\n10Y-3M inversion episodes")
print(neg_runs(df["S10_3M"]).to_string(index=False))

# %% [markdown]
# ### Four different yield-curve environments
#
# I picked the months from the spread series above so that they look clearly different:
#
# - **Mar 2010, steep / normal:** short rates at the zero bound after the financial crisis; this is the steepest 10Y-3M spread in the sample (3.68 pp).
# - **Jul 2006, flat:** end of the 2004-06 hiking cycle; all six yields are between 4.9% and 5.1%.
# - **Jun 2023, deeply inverted:** peak of the 2022-23 hiking cycle; this is the most negative 10Y-2Y spread (-1.06 pp).
# - **Aug 2019, mixed / U-shaped:** the front end is inverted (3M above 2Y-10Y), but the 30Y is still higher than the 5Y and 10Y.

# %%
snap = {"2010-03-31": "Mar 2010 (steep)", "2006-07-31": "Jul 2006 (flat)",
        "2023-06-30": "Jun 2023 (inverted)", "2019-08-31": "Aug 2019 (U-shaped)"}
snap_cols = ["tab:blue", "tab:green", "tab:red", "tab:purple"]

fig, ax = plt.subplots(figsize=(8, 4.6))
for (d, lab), col in zip(snap.items(), snap_cols):
    ax.plot(MAT, df.loc[d, YIELDS].values, marker="o", ms=6, lw=1.8, color=col, label=lab)
ax.set_xscale("log")
ax.set_xticks(MAT)
ax.set_xticklabels(LABELS)
ax.minorticks_off()
ax.set_xlabel("Maturity (log scale)")
ax.set_ylabel("Yield (%)")
ax.set_title("Treasury yield curve in four selected months")
ax.legend(loc="center left")
plt.tight_layout()
plt.savefig(FIG + "curves.png", dpi=200)
plt.show()

tab = df.loc[list(snap.keys()), YIELDS + ["S10_2", "S10_3M", "FEDFUNDS"]]
tab.index = list(snap.values())
tab.columns = LABELS + ["10Y-2Y", "10Y-3M", "FEDFUNDS"]
tab.round(2)

# %% [markdown]
# ### Do the short and long ends always move together?

# %%
chg = df[["DGS3MO", "DGS2", "DGS10", "DGS30"]].diff()
print("correlation of monthly yield changes")
print(chg.corr().round(2))
print("\nshare of months where 3M and 10Y move in opposite directions:",
      round(((chg["DGS3MO"] * chg["DGS10"]) < 0).mean(), 2))
print("share of months where 2Y and 10Y move in opposite directions:",
      round(((chg["DGS2"] * chg["DGS10"]) < 0).mean(), 2))

# %%
# two policy episodes: how much the short and long ends moved
episodes = {"2004-05-31 to 2006-06-30 (Fed hikes)": ("2004-05-31", "2006-06-30"),
            "2007-07-31 to 2008-12-31 (Fed cuts)": ("2007-07-31", "2008-12-31"),
            "2024-08-31 to 2025-01-31 (Fed cuts)": ("2024-08-31", "2025-01-31"),
            "2021-12-31 to 2023-10-31 (Fed hikes)": ("2021-12-31", "2023-10-31")}
rows = []
for name, (a, b) in episodes.items():
    rows.append([name] + list((df.loc[b, ["DGS3MO", "DGS2", "DGS10", "FEDFUNDS"]] - df.loc[a, ["DGS3MO", "DGS2", "DGS10", "FEDFUNDS"]]).round(2)))
pd.DataFrame(rows, columns=["episode", "chg 3M", "chg 2Y", "chg 10Y", "chg FEDFUNDS"]).set_index("episode")

# %% [markdown]
# **Discussion**
#
# - **Normal (upward sloping):** yields rise with maturity and both spreads are positive. This is the usual case: the median 10Y-2Y spread is 1.00 pp and the median 10Y-3M spread is 1.48 pp. The steepest curves (Mar 2010, 10Y-3M of 3.68 pp) come right after recessions, when the Fed has pushed short rates to near zero but long yields stay at 3-4%.
# - **Flat:** all maturities are roughly the same and the spreads are near zero. In Jul 2006 every yield is between 4.9% and 5.1%. Flat curves show up at the end of hiking cycles (2006-07, 2019).
# - **Inverted:** short yields are above long yields and the spreads are negative. The 10Y-2Y spread is negative in 47 months and the 10Y-3M in 56. The main episodes are 2000, 2006-07, 2019 (10Y-3M only) and the long, deep 2022-24 inversion (Jun 2023: 3M 5.43% vs 10Y 3.81%). The 2000, 2006-07 and 2019 inversions were followed by the 2001, 2008-09 and 2020 recessions. The 2022-24 inversion was the deepest and longest, but no NBER recession is recorded through Aug 2026, so it is not a perfect signal.
# - **Not all curves fit these three labels.** Aug 2019 is U-shaped: inverted from 3M to 5Y and upward sloping from 5Y to 30Y. Because of shapes like this, one spread does not describe the whole curve.
# - **The short and long ends do not always move together.** Monthly changes in the 3M and 10Y yields have a correlation of only 0.22, and they move in opposite directions in 40% of months. Neighbouring maturities are much closer (10Y vs 30Y has a correlation of 0.93; 2Y vs 10Y move in opposite directions in only 16% of months). The short end follows Fed policy, while the long end also reflects inflation expectations and term premia. For example, in the 2004-06 hiking cycle the 3M yield rose 3.93 pp but the 10Y yield rose only 0.49 pp (the "conundrum"). In the Aug 2024 - Jan 2025 cutting period the 3M yield fell 0.90 pp while the 10Y yield *rose* 0.67 pp. In big moves like 2007-08 and 2022-23 the whole curve did move in the same direction, but by different amounts, which is why the slope changes.

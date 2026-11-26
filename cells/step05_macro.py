# %% [markdown]
# ## 5. Regimes and macroeconomic conditions
#
# I use the **same-month** macro values here because this is a description, not a forecast. Means use the months that are available. The only gap is CPI_YOY / UNRATE in Oct 2025, so I report the count used for each variable. Months in the 30Y gap have no regime and are not included.

# %%
macro_vars = ["CPI_YOY", "UNRATE", "FEDFUNDS", "USREC"]
g = df.dropna(subset=["regime"]).groupby("regime")

macro_tab = pd.DataFrame({
    "n_months": g.size(),
    "CPI_YOY_mean": g["CPI_YOY"].mean(), "CPI_n": g["CPI_YOY"].count(),
    "UNRATE_mean": g["UNRATE"].mean(), "UNRATE_n": g["UNRATE"].count(),
    "FEDFUNDS_mean": g["FEDFUNDS"].mean(), "FEDFUNDS_n": g["FEDFUNDS"].count(),
    "frac_USREC": g["USREC"].mean(), "n_recession_months": g["USREC"].sum(),
})
macro_tab.index = [f"Regime {int(i)}" for i in macro_tab.index]
print("Oct 2025 (missing CPI/UNRATE) is in regime:", df.loc["2025-10-31", "regime"])
macro_tab.round(2)

# %%
# spread of the macro variables inside each regime (to see how much the groups overlap)
spread_tab = g[["CPI_YOY", "UNRATE", "FEDFUNDS"]].agg(["std", "min", "max"]).round(2)
spread_tab.index = [f"Regime {int(i)}" for i in spread_tab.index]
spread_tab

# %%
# whole-sample averages for comparison (all 320 months, available values)
print(df[["CPI_YOY", "UNRATE", "FEDFUNDS", "USREC"]].agg(["mean", "count"]).round(2))

# %%
# visual comparison: one small panel per variable (each has its own units, so no shared axis)
reg_names = {1: "R1 zero-bound\nsteep", 2: "R2 low-rate\nmod. steep", 3: "R3 mid-rate\ntransition", 4: "R4 high-rate\nflat/inverted"}
order = [1, 2, 3, 4]
dd = df.dropna(subset=["regime"])

fig, axes = plt.subplots(1, 4, figsize=(13, 4))
for ax, v, title in zip(axes[:3], ["CPI_YOY", "UNRATE", "FEDFUNDS"],
                        ["CPI inflation, YoY (%)", "Unemployment rate (%)", "Fed funds rate (%)"]):
    data = [dd.loc[dd["regime"] == r, v].dropna() for r in order]
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, medianprops={"color": "black"})
    for patch, r in zip(bp["boxes"], order):
        patch.set_facecolor(REG_COLS[r])
        patch.set_alpha(0.6)
    ax.scatter(range(1, 5), [d.mean() for d in data], color="black", marker="D", s=22, zorder=3, label="mean")
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels([f"R{r}" for r in order])
    ax.set_title(title, fontsize=10)
axes[0].legend(fontsize=8, loc="upper left")
ax = axes[3]
fr = [dd.loc[dd["regime"] == r, "USREC"].mean() for r in order]
ax.bar(range(1, 5), fr, color=[REG_COLS[r] for r in order], alpha=0.8)
for i, v in enumerate(fr):
    ax.text(i + 1, v + 0.005, f"{v:.0%}", ha="center", fontsize=9)
ax.set_xticks(range(1, 5))
ax.set_xticklabels([f"R{r}" for r in order])
ax.set_title("Share of months in NBER recession", fontsize=10)
ax.set_ylim(0, max(fr) * 1.25)
fig.suptitle("Macroeconomic conditions by yield-curve regime (box = interquartile range, diamond = mean)")
plt.tight_layout()
plt.savefig(FIG + "macro_by_regime.png", dpi=200)
plt.show()

# %% [markdown]
# ### Periods that may not fit the average description
#
# The same table, but for each continuous run of a regime (runs of 6+ months), to see which episodes look different from their regime's average.

# %%
dd = df.dropna(subset=["regime"]).copy()
dd["run"] = (dd["regime"] != dd["regime"].shift()).cumsum()
ep = dd.groupby("run").agg(regime=("regime", "first"),
                           start=("regime", lambda x: x.index.min().strftime("%Y-%m")),
                           end=("regime", lambda x: x.index.max().strftime("%Y-%m")),
                           months=("regime", "size"),
                           CPI=("CPI_YOY", "mean"), UNRATE=("UNRATE", "mean"),
                           FEDFUNDS=("FEDFUNDS", "mean"), rec_months=("USREC", "sum"),
                           S10_2=("S10_2", "mean"))
ep["regime"] = ep["regime"].astype(int)
ep[ep["months"] >= 6].round(2).set_index(["regime", "start", "end"]).sort_index()

# %% [markdown]
# **Discussion**
#
# **Do the regimes match different macro environments?** Mostly yes, and the differences are large compared with the full-sample averages (CPI 2.60%, unemployment 5.61%, Fed funds 2.05%, recession 9% of months):
#
# - **Regime 1 (zero-bound / very steep):** the weak-economy / recovery state. It has the highest unemployment (8.68%), the lowest inflation (1.23%, with some negative CPI months in 2009), Fed funds at 0.14%, and 17% recession months (the tail of the 2008-09 recession). The steep curve fits markets expecting rates to rise again as the economy recovers.
# - **Regime 2 (low-rate / moderately steep):** a slow-growth, low-inflation, easy-policy period. Fed funds 0.43%, CPI 2.10%, unemployment 6.03% (falling from 8% in 2011-13 to about 4-5% in 2014-19), and only 3% recession months.
# - **Regime 3 (mid-rate / transition):** the most mixed group. It has the highest share of recession months (26%; 10 of the 12 months from Nov 2007 to Oct 2008 and 3 of 6 in 2001-02) and the highest average inflation (3.72%), but it also contains the calm 2018 hiking cycle. It is the "policy is turning" regime, not one stable macro state.
# - **Regime 4 (high-rate / flat-to-inverted):** tight policy in a strong labour market. Fed funds 4.99%, the lowest unemployment (4.18%), above-target inflation (3.30%), and only 6% recession months. These months tend to come at the end of expansions: 2006-07 came right before the 2008-09 recession, and the 2000-01 run continued into the first 5 months of the 2001 recession (its only recession months). This matches the idea that a flat or inverted curve warns of a slowdown.
#
# The groups still overlap a lot. The CPI and unemployment boxes for Regimes 3 and 4 overlap, and Regime 2 has a very wide range (unemployment from 3.5% to 14.8%).
#
# **Causal states or statistical descriptions?** They should be read as **statistical descriptions of the yield curve's shape**. K-means only grouped months by PC1-PC3; it never saw any macro data, and the labels were added afterwards by looking at averages. Yields and macro variables are both driven by the same things (Fed policy, the business cycle, inflation expectations), so the links are associations, not cause and effect. The regimes are also not a forecast of recessions: Regime 4 had no recession in 2023-26 despite the deep inversion. USREC is decided later by NBER, so it can only be used for description.
#
# **Periods that do not fit the average description well:**
# - **2020 COVID (Regime 2):** the 14.8% unemployment peak and the 2-month recession happen inside the "calm low-rate" regime. The curve already looked like Regime 2 before COVID (rates were low after the 2019 cuts), so the shock did not change the cluster.
# - **2021 - Mar 2022 (Regime 2):** inflation was above 4% from Apr 2021 and reached 8.6% while the curve stayed in the low-rate regime, because the Fed had not raised rates yet. These are the high-CPI outliers in Regime 2.
# - **Apr - Sep 2022 (Regime 3):** CPI averaged 8.44%, far above any other Regime 3 period, during the fastest hiking cycle in the sample.
# - **2023-24 (Regime 4):** the curve was more inverted than any training month (10Y-2Y -0.45 pp on average for May 2023 - Aug 2024), yet unemployment stayed at or below 4.2% and no recession followed. This does not fit the "inversion leads to recession" pattern of 2000 and 2006-07.
# - **2018 (Regime 3):** shares a regime with the 2001 and 2008 recession onsets, but unemployment was 3.9% and there was no recession.

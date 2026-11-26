# %% [markdown]
# ## 4. Interest-rate regimes (K-means, K = 4)
#
# K-means is fit on the PC1-PC3 scores of the 181 complete **training** months only. Validation and test months get a regime from `kmeans.predict`, with no refitting. Months in the 30Y gap have no PC scores, so their regime stays missing.
#
# I use the PC scores as they come out of the PCA (no extra scaling), the common default. Note that PC1 has a much bigger spread than PC2 and PC3 (training sd 2.36 vs 0.66 and 0.20), so the distances, and therefore the clusters, are driven mostly by the level factor and then by the slope.

# %%
from sklearn.cluster import KMeans

PCS = ["PC1", "PC2", "PC3"]
pc_train = df.loc[train_mask, PCS].values

kmeans = KMeans(n_clusters=4, random_state=42, n_init=20)
kmeans.fit(pc_train)

# K-means cluster numbers are arbitrary. I renumber them 1-4 from the lowest to the highest
# average 3M yield in training, so the regime numbers are easier to talk about.
raw_train = kmeans.labels_
order = pd.Series(df.loc[train_mask, "DGS3MO"].values).groupby(raw_train).mean().sort_values().index
relabel = {old: new + 1 for new, old in enumerate(order)}
print("raw K-means label -> regime number:", relabel)

df["regime"] = np.nan
df.loc[complete6, "regime"] = [relabel[k] for k in kmeans.predict(df.loc[complete6, PCS].values)]

# check: predict() on the training months gives back the fitted labels
print("predict() matches fitted labels on training:", (kmeans.predict(pc_train) == raw_train).all())
print("\nmonths per regime and split:")
print(pd.crosstab(df["regime"], df["split"])[["train", "valid", "test"]])

# %% [markdown]
# ### Regime assignments over time

# %%
REG_COLS = {1: "tab:blue", 2: "tab:green", 3: "tab:orange", 4: "tab:red"}

fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
ax = axes[0]
ax.plot(df.index, df["DGS10"], color="black", lw=1.2, label="10Y yield")
ax.plot(df.index, df["DGS3MO"], color="grey", lw=1.0, label="3M yield")
for r, col in REG_COLS.items():
    m = df["regime"] == r
    ax.scatter(df.index[m], df.loc[m, "DGS10"], color=col, s=14, zorder=3, label=f"Regime {r}")
ax.axvspan(gap.min() - pd.offsets.MonthEnd(1), gap.max(), color="grey", alpha=0.15)
for a in axes:
    a.axvline(pd.Timestamp("2019-01-01"), color="black", ls="--", lw=0.9)
    a.axvline(pd.Timestamp("2022-01-01"), color="black", ls="--", lw=0.9)
ax.set_ylabel("Yield (%)")
ax.set_title("K-means regimes (fit on 2000-2018 only); dashed = train | valid | test, grey = 30Y gap")
ax.legend(ncol=3, fontsize=8, loc="upper right")

ax = axes[1]
for r, col in REG_COLS.items():
    m = df["regime"] == r
    ax.bar(df.index[m], 1, width=31, color=col)
ax.set_yticks([])
ax.set_ylabel("Regime")
plt.tight_layout()
plt.savefig(FIG + "regimes_time.png", dpi=200)
plt.show()

# %%
# regimes in PC space (training points as dots, validation/test as crosses)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, (a, b) in zip(axes, [("PC1", "PC2"), ("PC1", "PC3")]):
    for r, col in REG_COLS.items():
        m_tr = (df["regime"] == r) & (df["split"] == "train")
        m_out = (df["regime"] == r) & (df["split"] != "train")
        ax.scatter(df.loc[m_tr, a], df.loc[m_tr, b], color=col, s=14, alpha=0.7, label=f"Regime {r} (train)")
        ax.scatter(df.loc[m_out, a], df.loc[m_out, b], color=col, s=22, marker="x", label=f"Regime {r} (valid/test)")
    ax.set_xlabel(a)
    ax.set_ylabel(b)
axes[0].legend(fontsize=7, ncol=2)
fig.suptitle("Regimes in PC space")
plt.tight_layout()
plt.savefig(FIG + "regimes_pcspace.png", dpi=200)
plt.show()

# %%
# periods of each regime: consecutive runs (complete months only)
r = df["regime"].dropna()
run_id = (r != r.shift()).cumsum()
runs = r.groupby(run_id).agg(regime="first", start=lambda x: x.index.min().strftime("%Y-%m"),
                             end=lambda x: x.index.max().strftime("%Y-%m"), months="size")
runs["regime"] = runs["regime"].astype(int)
print(runs[runs["months"] >= 3].to_string(index=False))   # runs of 3+ months
print("\nnumber of regime switches (complete months):", len(runs) - 1)

# %% [markdown]
# ### Mean of the yield-curve variables by regime (all complete months, train + valid + test)

# %%
regime_vars = ["DGS3MO", "DGS2", "DGS10", "DGS30", "S10_2", "PC1", "PC2", "PC3"]
reg_mean = df.groupby("regime")[regime_vars].mean()
reg_mean.insert(0, "n_months", df.groupby("regime").size())
reg_mean.index = [f"Regime {int(i)}" for i in reg_mean.index]
reg_mean.columns = ["n_months", "3M", "2Y", "10Y", "30Y", "10Y-2Y", "PC1", "PC2", "PC3"]
reg_mean.round(2)

# %%
# same table on the training months only (what K-means actually saw)
reg_mean_tr = df[df["split"] == "train"].groupby("regime")[regime_vars].mean()
reg_mean_tr.insert(0, "n_months", df[df["split"] == "train"].groupby("regime").size())
reg_mean_tr.index = [f"Regime {int(i)}" for i in reg_mean_tr.index]
reg_mean_tr.columns = reg_mean.columns
reg_mean_tr.round(2)

# %%
# test-period version: how the predicted regimes look out of sample
reg_mean_te = df[df["split"] == "test"].groupby("regime")[regime_vars + ["S10_3M"]].mean()
reg_mean_te.insert(0, "n_months", df[df["split"] == "test"].groupby("regime").size())
reg_mean_te["n_inverted_10Y2Y"] = df[df["split"] == "test"].groupby("regime")["S10_2"].apply(lambda s: (s < 0).sum())
reg_mean_te.index = [f"Regime {int(i)}" for i in reg_mean_te.index]
reg_mean_te.round(2)

# %%
# stability check: refit K-means with other random seeds and compare with the main fit.
# adjusted Rand index = 1 means exactly the same grouping (label numbers do not matter).
from sklearn.metrics import adjusted_rand_score
base_lab = kmeans.predict(df.loc[complete6, PCS].values)
ari = []
for seed in range(10):
    km = KMeans(n_clusters=4, random_state=seed, n_init=20).fit(pc_train)
    ari.append(adjusted_rand_score(base_lab, km.predict(df.loc[complete6, PCS].values)))
print("ARI vs main fit across 10 seeds:", np.round(ari, 3))

# with only one start (n_init=1) the result depends more on the seed
ari1 = [adjusted_rand_score(base_lab, KMeans(n_clusters=4, random_state=s, n_init=1).fit(pc_train)
                            .predict(df.loc[complete6, PCS].values)) for s in range(10)]
print("ARI with n_init=1:", np.round(ari1, 3))

# %% [markdown]
# **Discussion: economic description of each regime**
#
# The regimes are numbered from the lowest to the highest average 3M yield. All the numbers below are means over all complete months unless stated otherwise.
#
# | Regime | Short name | Evidence | Main periods |
# |---|---|---|---|
# | 1 | **Zero-bound / very steep** | 3M 0.11%, 10Y 3.11%, 10Y-2Y +2.44 pp (the steepest), highest PC2 (+0.80) | 2009-11, 2013-14 (taper tantrum). Training only |
# | 2 | **Low-rate / moderately steep** | 3M 0.37%, 10Y 1.83% (lowest long yields), 10Y-2Y +1.14 pp, lowest PC1 (-2.10) | 2011-13, 2014-17, May 2019 - Mar 2022 (incl. COVID) |
# | 3 | **Mid-rate / transition, flattening** | 3M 2.43%, 10Y 3.54%, 10Y-2Y +0.73 pp, PC1 near 0 | 2001-02, Nov 2007 - Oct 2008, 2018 - Apr 2019, mid-2022, late 2025 |
# | 4 | **High-rate / flat-to-inverted** | 3M 4.89%, 10Y 4.74%, 10Y-2Y +0.04 pp, highest PC1 (+3.31) | 2000-01, 2006-07, late 2022 - 2026 |
#
# - Because PC1 has the largest spread, the clusters split mainly by **rate level**. Slope (PC2) then separates Regimes 1 and 2: both have near-zero short rates, but Regime 1 has much higher long yields, so its curve is much steeper.
# - Regime 3 appears at **turning points**: as the Fed starts cutting (2001, 2007-08), near the end of a hiking cycle (2018), during fast hikes (mid-2022), and as cuts start again (late 2025). It is a mid-level curve that is flattening or steepening, not a stable state.
# - **Out of sample:** validation is almost all Regime 2 (32 of 36 months, the near-zero 2020-21 rates). Test is mostly Regime 4 (37 of 56) and Regime 3 (16). In the test period Regime 4 is **more inverted** than in training (10Y-2Y -0.08 pp and 10Y-3M -0.51 pp, inverted 10Y-2Y in 19 of 37 months, vs +0.16 pp in training). The 2023-24 inversion was deeper than anything in 2000-2018, so K-means assigns it to the nearest cluster, the high-rate one. Regime 1 never appears after 2018.
# - **Stability:** with `n_init=20` the clusters are the same for 10 different seeds (adjusted Rand index = 1.0). With a single start (`n_init=1`) about half the seeds converge to a different grouping (ARI around 0.64-0.67), so the boundaries are not unique and depend on the initialization.

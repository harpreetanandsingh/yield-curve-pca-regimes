# %% [markdown]
# ## 3. Principal Component Analysis
#
# ### Chronological split (no shuffling)
#
# - Training: Jan 2000 - Dec 2018
# - Validation: Jan 2019 - Dec 2021
# - Test: Jan 2022 - Aug 2026 (last month in the data)
#
# The scaler and PCA are fit only on the **complete six-yield training months** (181 months, because the 30Y gap is inside training). Validation and test months are only transformed with the fitted objects.

# %%
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

df["split"] = "train"
df.loc["2019-01-01":"2021-12-31", "split"] = "valid"
df.loc["2022-01-01":, "split"] = "test"

print(pd.crosstab(df["split"], complete6.rename("complete 6 yields")).loc[["train", "valid", "test"]])

train_mask = (df["split"] == "train") & complete6
X_train = df.loc[train_mask, YIELDS]
X_all = df.loc[complete6, YIELDS]      # all complete months (train + valid + test)
print("\nPCA training months:", len(X_train), "|", X_train.index.min().strftime("%Y-%m"), "-", X_train.index.max().strftime("%Y-%m"))

# %%
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)     # fit on training only

print("training means used by the scaler:", dict(zip(LABELS, scaler.mean_.round(2))))
print("training sds used by the scaler:  ", dict(zip(LABELS, scaler.scale_.round(2))))

pca = PCA()
pca.fit(X_train_scaled)                            # fit on training only

# The sign of a principal component is arbitrary. To make the plots easier to read, I flip:
#  PC1 so that its average loading is positive (higher PC1 = higher yields),
#  PC2 so that the 30Y loading is above the 3M loading (higher PC2 = steeper curve),
#  PC3 so that the 2Y/5Y (middle) loading is positive.
# Flipping a sign does not change the variance explained or the K-means clusters.
signs = np.ones(6)
if pca.components_[0].mean() < 0:
    signs[0] = -1
if pca.components_[1][5] < pca.components_[1][0]:
    signs[1] = -1
if pca.components_[2][2:4].mean() < 0:
    signs[2] = -1
pca.components_ = pca.components_ * signs[:, None]

# %% [markdown]
# ### Explained variance

# %%
ev = pd.DataFrame({"explained_var_ratio": pca.explained_variance_ratio_,
                   "cumulative": np.cumsum(pca.explained_variance_ratio_)},
                  index=[f"PC{i+1}" for i in range(6)])
print(ev.round(4))
n90 = int(np.argmax(ev["cumulative"].values >= 0.90) + 1)
print(f"\nNumber of components needed for at least 90% of the variance: {n90}")
print(f"First three PCs together explain {ev['cumulative'].iloc[2]:.2%}")

# %%
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.bar(ev.index, ev["explained_var_ratio"], color="tab:blue", label="individual")
ax.plot(ev.index, ev["cumulative"], color="black", marker="o", label="cumulative")
ax.axhline(0.9, color="grey", ls="--", lw=1, label="90%")
for i, v in enumerate(ev["explained_var_ratio"]):
    if v > 0.5:   # big bar: put the label inside so it does not hit the cumulative line
        ax.text(i, v / 2, f"{v:.1%}", ha="center", fontsize=9, color="white")
    else:
        ax.text(i, v + 0.02, f"{v:.1%}", ha="center", fontsize=8)
ax.set_ylim(0, 1.08)
ax.set_ylabel("Share of variance")
ax.set_title("PCA explained variance (training months, standardized yields)")
ax.legend(loc="center right")
plt.tight_layout()
plt.savefig(FIG + "explained_var.png", dpi=200)
plt.show()

# %% [markdown]
# ### PCA loadings across maturity

# %%
load = pd.DataFrame(pca.components_[:3].T, index=LABELS, columns=["PC1", "PC2", "PC3"])
print(load.round(3))

fig, ax = plt.subplots(figsize=(7.5, 4))
for pc, col in zip(["PC1", "PC2", "PC3"], ["tab:blue", "tab:orange", "tab:green"]):
    ax.plot(MAT, load[pc], marker="o", ms=6, lw=1.8, color=col,
            label=f"{pc} ({ev.loc[pc, 'explained_var_ratio']:.1%})")
ax.axhline(0, color="black", lw=0.8)
ax.set_xscale("log")
ax.set_xticks(MAT)
ax.set_xticklabels(LABELS)
ax.minorticks_off()
ax.set_xlabel("Maturity (log scale)")
ax.set_ylabel("Loading")
ax.set_title("PCA loadings of the first three components")
ax.legend()
plt.tight_layout()
plt.savefig(FIG + "loadings.png", dpi=200)
plt.show()

# %% [markdown]
# ### PC scores over time
#
# All complete six-yield months are transformed with the **training** scaler and PCA. PC scores stay missing (NaN) during the 30Y gap; nothing is filled in.

# %%
scores = pca.transform(scaler.transform(X_all))
for i in range(3):
    df[f"PC{i+1}"] = np.nan
    df.loc[complete6, f"PC{i+1}"] = scores[:, i]

print("months with PC scores:", df["PC1"].notna().sum(), " (missing in the 30Y gap:", df["PC1"].isna().sum(), ")")
print(df.groupby("split")[["PC1", "PC2", "PC3"]].agg(["count", "mean", "std"]).round(2).loc[["train", "valid", "test"]])

# %%
fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
for ax, pc, col in zip(axes, ["PC1", "PC2", "PC3"], ["tab:blue", "tab:orange", "tab:green"]):
    ax.plot(df.index, df[pc], color=col, lw=1.4)
    ax.axhline(0, color="black", lw=0.6)
    ax.axvspan(gap.min() - pd.offsets.MonthEnd(1), gap.max(), color="grey", alpha=0.15)
    ax.axvline(pd.Timestamp("2019-01-01"), color="black", ls="--", lw=0.9)
    ax.axvline(pd.Timestamp("2022-01-01"), color="black", ls="--", lw=0.9)
    ax.set_ylabel(pc)
axes[0].set_title("PC scores (training-fit scaler + PCA); grey = 30Y gap, dashed = train | valid | test")
axes[0].text(pd.Timestamp("2019-03-01"), axes[0].get_ylim()[1] * 0.8, "valid", fontsize=8)
axes[0].text(pd.Timestamp("2022-03-01"), axes[0].get_ylim()[1] * 0.8, "test", fontsize=8)
plt.tight_layout()
plt.savefig(FIG + "scores.png", dpi=200)
plt.show()

# %%
# quick check of the interpretation: correlation of each PC with simple curve measures (complete months)
check = pd.DataFrame({"avg_level": df[YIELDS].mean(axis=1),
                      "slope_30Y_3M": df["DGS30"] - df["DGS3MO"],
                      "S10_2": df["S10_2"],
                      "curvature_2*5Y-3M-30Y": 2 * df["DGS5"] - df["DGS3MO"] - df["DGS30"]})
pd.concat([df[["PC1", "PC2", "PC3"]], check], axis=1).dropna().corr().loc[["PC1", "PC2", "PC3"], check.columns].round(2)

# %%
# how far outside the training range do the validation / test scores go?
rng = df.loc[train_mask, ["PC1", "PC2", "PC3"]].agg(["min", "max"])
print("training range of the scores:\n", rng.round(2))
for s in ["valid", "test"]:
    sub = df.loc[df["split"] == s, ["PC1", "PC2", "PC3"]]
    print(f"{s}: months outside the training range ->",
          {pc: int(((sub[pc] < rng.loc['min', pc]) | (sub[pc] > rng.loc['max', pc])).sum()) for pc in sub.columns})

# %% [markdown]
# **Discussion**
#
# - **Variance explained:** PC1 explains 92.1% of the variance of the standardized training yields, PC2 7.2% and PC3 0.6%, so the first three together explain 99.9%. **One component is enough to pass 90%**, and the yield curve is close to a three-factor (even two-factor) object.
# - **PC1 = level.** All six loadings are positive and almost equal (0.38 to 0.42). A rise in PC1 moves every yield up by about the same number of standard deviations, i.e. a parallel shift. PC1 has a correlation of 1.00 with the simple average of the six yields. Over time it is high in 2000 and 2006-07, falls after 2008, reaches its lowest in 2020-21, and jumps in 2022-23.
# - **PC2 = slope.** The loadings go from about -0.38 at 3M/1Y, to about 0 at 5Y, to +0.70 at 30Y, so PC2 is long yields minus short yields. Its correlation with the 10Y-2Y spread is 0.77 and with 30Y-3M is 0.72. It is highest after recessions (2002, 2009-11, steep curves) and lowest in 2019-20 and 2023 (flat or inverted curves). The slope is not a clean straight line: 3M and 1Y load almost the same, so PC2 mostly separates the front end from the 10Y/30Y.
# - **PC3 = curvature.** The loadings are negative at both ends (3M -0.54, 30Y -0.44) and positive in the middle (5Y +0.61), which is a hump shape. PC3 has a correlation of 0.93 with the butterfly 2x5Y - 3M - 30Y. A high PC3 means the middle of the curve is high relative to the ends. The 2022 spike happened when 2Y-5Y yields jumped on expected hikes before the 3M rate caught up.
# - These labels come from the loadings, not from assumptions, and they match the classic level / slope / curvature pattern. PC3 explains only 0.6%, so it is the weakest and noisiest factor.
# - **Caution for later steps:** the scaler and PCA are fit on 2000-2018, and later data goes outside that range. In validation, PC1 is below the training minimum in 20 of 36 months (2020-21 had the lowest yields in the sample) and PC2 in 24 of 36 (flatter than any training month). In test, PC2 is out of range in 14 of 56 months and PC3 in 11 (the 2022 hump and the 2023-24 inversion). So the regimes (Section 4) and forecasts (Sections 6-7) partly use factor values the training fit never saw.


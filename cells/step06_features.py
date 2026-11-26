# %% [markdown]
# ## 6. One-month-ahead forecasting problem
#
# **Target:** $\Delta y_{10Y,t+1} = y_{10Y,t+1} - y_{10Y,t}$, reported in **basis points** (1 bp = 0.01 pp), so a value of 25 means the 10Y yield rises by 0.25 percentage points next month.
#
# **Timing:** every feature is known at the end of month $t$ (the forecast origin). Yields are month-end values, so the PCs, spreads, level and trailing change at $t$ are known at $t$. CPI, unemployment and Fed funds are lagged one month because the month-$t$ values are released later (Fed funds is a monthly average that is only final after the month ends).
#
# **Important:** all lags and the target are built on the full 320-month calendar **before** any rows are dropped, so a shift never jumps over the 30Y gap or the missing Oct 2025 month.

# %%
# ---- built on the full calendar (320 rows) ----
# yields have 2 decimals, so the bp changes are whole numbers; rounding removes float noise
# (e.g. 1.9999999 -> 2) so that exact zero changes are counted correctly later
df["target_bp"] = ((df["DGS10"].shift(-1) - df["DGS10"]) * 100).round(6)      # next month change, bp
df["dy10_lag_bp"] = ((df["DGS10"] - df["DGS10"].shift(1)) * 100).round(6)     # trailing 1-month change, bp
df["CPI_lag1"] = df["CPI_YOY"].shift(1)
df["UNRATE_lag1"] = df["UNRATE"].shift(1)
df["FEDFUNDS_lag1"] = df["FEDFUNDS"].shift(1)
df["target_split"] = df["split"].shift(-1)                        # split of the month being predicted

# regime dummies: three columns with Regime 1 as the omitted reference (the models have an intercept)
for r in [2, 3, 4]:
    df[f"reg_{r}"] = np.where(df["regime"].isna(), np.nan, (df["regime"] == r).astype(float))

BASE_FEATS = ["PC1", "PC2", "PC3", "S10_2", "S10_3M", "DGS10", "dy10_lag_bp",
              "CPI_lag1", "UNRATE_lag1", "FEDFUNDS_lag1"]
REG_FEATS = ["reg_2", "reg_3", "reg_4"]
print("rows:", len(df))
df[["DGS10", "target_bp", "dy10_lag_bp", "CPI_YOY", "CPI_lag1", "FEDFUNDS", "FEDFUNDS_lag1", "split", "target_split"]].head(4)

# %% [markdown]
# ### Forecast sample rules (applied after all shifts)
#
# A month $t$ is a usable forecast origin only if:
# 1. it is not Jan 2000 (no $t-1$ value for the trailing change and the lagged macro variables);
# 2. all six yields are observed (so the PCs and regime exist), which drops the 47 months of the 30Y gap;
# 3. it is not Aug 2026 (no Sep 2026 yield, so no target);
# 4. it is not Oct 2025 (September unemployment was only released on Nov 20, 2025, so it was not known at the end of October) or Nov 2025 (the lagged October CPI and unemployment are missing);
# 5. the origin and the target month are in the same split, which drops Dec 2018 (target in Jan 2019) and Dec 2021 (target in Jan 2022).
#
# Missing predictors are **not** filled with any value.

# %%
reasons = pd.DataFrame(index=df.index)
reasons["jan2000_warmup"] = df.index == pd.Timestamp("2000-01-31")
reasons["30Y_gap"] = ~complete6
reasons["no_target_aug2026"] = df["target_bp"].isna()
reasons["oct_nov_2025"] = df.index.isin(pd.to_datetime(["2025-10-31", "2025-11-30"]))
reasons["crosses_split"] = df["split"] != df["target_split"]
reasons["crosses_split"] = reasons["crosses_split"] & ~reasons["no_target_aug2026"]

df["in_sample"] = ~reasons.any(axis=1)
print("months removed by each rule (a month can fail more than one):")
print(reasons.sum())
print("\nmonths failing a rule, by split:")
print(pd.crosstab(df["split"], df["in_sample"]).loc[["train", "valid", "test"]])

# %%
# after the rules, no feature or target should be missing (nothing is filled in)
fs = df[df["in_sample"]]
print("missing values in the final sample:", int(fs[BASE_FEATS + REG_FEATS + ["target_bp"]].isna().sum().sum()))

n_tr, n_va, n_te = [(fs["split"] == s).sum() for s in ["train", "valid", "test"]]
print(f"forecast sample sizes -> train {n_tr}, valid {n_va}, test {n_te}")
assert (n_tr, n_va, n_te) == (179, 35, 53), "sample sizes do not match the expected split"
for s in ["train", "valid", "test"]:
    idx = fs.index[fs["split"] == s]
    print(f"{s:5s}: origins {idx.min():%Y-%m} to {idx.max():%Y-%m}")
print("test origins skip:", [m.strftime("%Y-%m") for m in pd.date_range("2022-01-31", "2026-07-31", freq="ME")
                             if m not in fs.index])

# %%
# design matrices used for the forecasting models
train = fs[fs["split"] == "train"]
valid = fs[fs["split"] == "valid"]
test = fs[fs["split"] == "test"]
y_tr, y_va, y_te = train["target_bp"], valid["target_bp"], test["target_bp"]
print("regime counts in each forecast sample:")
print(pd.crosstab(fs["split"], fs["regime"]).loc[["train", "valid", "test"]])

# %% [markdown]
# ### Time-series / leakage checks
#
# These are the timing checks, written as asserts so the notebook stops if any of them fails.

# %%
nxt = df["DGS10"].shift(-1)
# 1. target is the change from t to t+1, using the next calendar month
assert np.allclose(fs["target_bp"], (nxt.loc[fs.index] - fs["DGS10"]) * 100)
assert ((fs.index + pd.offsets.MonthEnd(1)).isin(df.index)).all()
# 2. trailing change uses t-1 and t only
assert np.allclose(fs["dy10_lag_bp"], (fs["DGS10"] - df["DGS10"].shift(1).loc[fs.index]) * 100)
# 3. CPI, unemployment and FEDFUNDS are the previous month's values
lag_names = {"CPI_YOY": "CPI_lag1", "UNRATE": "UNRATE_lag1", "FEDFUNDS": "FEDFUNDS_lag1"}
for v, lag in lag_names.items():
    prev = df[v].reindex(fs.index - pd.offsets.MonthEnd(1)).values
    assert np.allclose(fs[lag], prev)
# 4. no feature is dated after the origin: USREC and same-month CPI/UNRATE are not in the feature list
assert not set(["USREC", "CPI_YOY", "UNRATE", "FEDFUNDS", "target_bp"]) & set(BASE_FEATS + REG_FEATS)
# 5. scaler, PCA and K-means were fit on the 181 complete training months only (all dated <= Dec 2018)
assert scaler.n_samples_seen_ == 181 and X_train.index.max() <= pd.Timestamp("2018-12-31")
assert pca.n_samples_ == 181 and len(kmeans.labels_) == 181
# 6. origin and target month always in the same split, and the target month of the last train / valid row stays in the split
assert (fs["split"] == fs["target_split"]).all()
assert train.index.max() + pd.offsets.MonthEnd(1) <= pd.Timestamp("2018-12-31")
assert valid.index.max() + pd.offsets.MonthEnd(1) <= pd.Timestamp("2021-12-31")
# 7. the sample was chosen after shifting: Feb 2006 (first month after the gap) keeps its Jan 2006 trailing change
print("Feb 2006 trailing change (bp):", df.loc["2006-02-28", "dy10_lag_bp"],
      "| DGS10 Jan/Feb 2006:", df.loc["2006-01-31", "DGS10"], df.loc["2006-02-28", "DGS10"])
print("all leakage checks passed")

# %% [markdown]
# ### The target in each sample

# %%
tdesc = fs.groupby("split")["target_bp"].describe().loc[["train", "valid", "test"]]
tdesc["n_zero_change"] = fs.groupby("split")["target_bp"].apply(lambda s: (s == 0).sum())
tdesc["share_up"] = fs.groupby("split")["target_bp"].apply(lambda s: (s > 0).mean())
tdesc.round(2)

# %%
fig, ax = plt.subplots(figsize=(11, 3.8))
for s, col in zip(["train", "valid", "test"], ["tab:blue", "tab:green", "tab:red"]):
    sub = fs[fs["split"] == s]
    ax.bar(sub.index, sub["target_bp"], width=25, color=col, label=f"{s} (n={len(sub)})")
ax.axhline(0, color="black", lw=0.8)
ax.set_ylabel("Next-month change in 10Y yield (bp)")
ax.set_title("Forecast target by forecast origin (30Y-gap months and excluded origins left out)")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG + "target.png", dpi=200)
plt.show()

# %%
# simple in-sample correlations with the target (training rows only), just to see what might help
train[BASE_FEATS + ["target_bp"]].corr()["target_bp"].drop("target_bp").round(3).sort_values()

# %% [markdown]
# **Notes**
#
# - **Units:** the target and the trailing change are in **basis points**. All other features keep their original units (%, pp, or PC score).
# - **Features (10 base):** PC1, PC2, PC3, 10Y-2Y, 10Y-3M, current 10Y yield, trailing 1-month 10Y change, and the one-month lags of CPI inflation, unemployment and Fed funds. The regime-augmented specification adds 3 regime dummies (Regime 1 is the omitted reference, and the models have an intercept).
# - **Final samples:** 179 train (Feb 2000 - Nov 2018), 35 validation (Jan 2019 - Nov 2021), and 53 test (Jan 2022 - Jul 2026, without Oct/Nov 2025). The counts are checked with an `assert`.
# - **All leakage checks pass:** the target is the next calendar month's change, macro variables are lagged one month, USREC and same-month CPI/UNRATE/FEDFUNDS are not used as features, the scaler/PCA/K-means were fit on the 181 training months only, and no row's target month crosses into the next split.
# - **The target is noisy and has close to zero mean** (train mean -1.6 bp, sd 24.5 bp; up in 49% of months). The test period is more volatile (sd 29 bp) and has an upward drift (mean +5.5 bp) as rates rose in 2022-23. There are only a few exact zero changes (4 train, 0 valid, **2 test**), so the no-change forecast gets almost no directional hits.
# - The simple correlations of each feature with the target in training are all small (largest |r| = 0.22, for lagged CPI), which is an early sign that predictability will be limited.

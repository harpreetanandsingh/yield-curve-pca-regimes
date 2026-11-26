# %% [markdown]
# ## 7. Forecasting models
#
# - **Model 0, no-change benchmark:** predict $\widehat{\Delta y}_{10Y,t+1} = 0$.
# - **Model 1, linear regression** (OLS with intercept).
# - **Model 2, gradient boosting** (`GradientBoostingRegressor`), with a small hyperparameter grid chosen by **validation RMSE**.
#
# Models 1 and 2 are each estimated twice: **base** (10 features) and **regime-augmented** (base + 3 regime dummies). All fits use the 179 training rows only and are **not** refit on validation. Test rows (53) are used only once, for the final table.

# %%
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

SPECS = {"base": BASE_FEATS, "regime": BASE_FEATS + REG_FEATS}

def rmse(y, p):
    return mean_squared_error(y, p) ** 0.5

def dir_acc(y, p):
    # three-way signs: a zero prediction is only right when the realized change is exactly zero
    return np.mean(np.sign(np.asarray(y)) == np.sign(np.asarray(p)))

def metrics(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": rmse(y, p), "DirAcc": dir_acc(y, p)}

print("realized exact-zero changes  train:", int((y_tr == 0).sum()), " valid:", int((y_va == 0).sum()),
      " test:", int((y_te == 0).sum()))

# %% [markdown]
# ### Model 1: linear regression

# %%
preds = {}     # (model name) -> dict of predictions on train / valid / test
lin = {}
for spec, feats in SPECS.items():
    m = LinearRegression().fit(train[feats], y_tr)
    lin[spec] = m
    preds[f"Linear ({spec})"] = {"train": m.predict(train[feats]), "valid": m.predict(valid[feats]),
                                 "test": m.predict(test[feats])}

coef = pd.DataFrame({spec: pd.Series(lin[spec].coef_, index=SPECS[spec]) for spec in SPECS})
coef.loc["intercept"] = [lin[s].intercept_ for s in SPECS]
print("OLS coefficients (target in bp)")
coef.round(3)

# %% [markdown]
# ### Model 2: gradient boosting, small grid chosen on validation
#
# Grid: `n_estimators` in {50, 100, 200}, `max_depth` in {1, 2, 3}, `learning_rate` in {0.01, 0.05}. That is 18 settings per specification. I also fix `min_samples_leaf=5` (to avoid fitting single months) and `random_state=42`. Each setting is fit on training and scored by RMSE on validation, and the best one is kept as is (not refit).

# %%
grid = [(n, d, lr) for n in [50, 100, 200] for d in [1, 2, 3] for lr in [0.01, 0.05]]
gb = {}
gb_search = {}
for spec, feats in SPECS.items():
    rows = []
    for n, d, lr in grid:
        m = GradientBoostingRegressor(n_estimators=n, max_depth=d, learning_rate=lr,
                                      min_samples_leaf=5, random_state=42)
        m.fit(train[feats], y_tr)
        rows.append([n, d, lr, rmse(y_tr, m.predict(train[feats])), rmse(y_va, m.predict(valid[feats]))])
    res = pd.DataFrame(rows, columns=["n_estimators", "max_depth", "learning_rate", "train_RMSE", "valid_RMSE"])
    gb_search[spec] = res.sort_values("valid_RMSE")
    best = gb_search[spec].iloc[0]
    print(f"GB {spec}: best settings n_estimators={int(best.n_estimators)}, max_depth={int(best.max_depth)}, "
          f"learning_rate={best.learning_rate}  (valid RMSE {best.valid_RMSE:.2f})")
    m = GradientBoostingRegressor(n_estimators=int(best.n_estimators), max_depth=int(best.max_depth),
                                  learning_rate=best.learning_rate, min_samples_leaf=5, random_state=42)
    m.fit(train[feats], y_tr)          # training rows only
    gb[spec] = m
    preds[f"GBoost ({spec})"] = {"train": m.predict(train[feats]), "valid": m.predict(valid[feats]),
                                 "test": m.predict(test[feats])}

# %%
# top of the search table for each specification (validation RMSE, lower is better)
pd.concat({s: gb_search[s].head(6).reset_index(drop=True) for s in SPECS}, axis=1).round(2)

# %% [markdown]
# ### Validation results and model selection
#
# The non-benchmark model used for the actual-vs-predicted plot is the one with the lowest **validation** RMSE. The test results are not looked at for this choice.

# %%
preds = {"No-change (Model 0)": {"train": np.zeros(len(y_tr)), "valid": np.zeros(len(y_va)),
                                 "test": np.zeros(len(y_te))}, **preds}
ys = {"train": y_tr, "valid": y_va, "test": y_te}

def table(split):
    t = pd.DataFrame({name: metrics(ys[split], p[split]) for name, p in preds.items()}).T
    t["R2_vs_no_change"] = [1 - ((ys[split] - p[split]) ** 2).sum() / (ys[split] ** 2).sum() for p in preds.values()]
    return t

val_tab = table("valid")
print("VALIDATION (n = %d)" % len(y_va))
print(val_tab.round(3))
selected = val_tab.drop("No-change (Model 0)")["RMSE"].idxmin()
print("\nselected by validation RMSE:", selected)

# %% [markdown]
# ### Final test comparison (same 53 test months for every specification)

# %%
test_tab = table("test")
test_tab.insert(0, "n_test", len(y_te))
test_tab["zero_changes_in_test"] = int((y_te == 0).sum())
print("TEST, target in basis points. R2_vs_no_change = 1 - SSE(model)/SSE(no change); > 0 means better than Model 0")
test_tab.round(3)

# %%
# in-sample vs out-of-sample: RMSE on each split and the R2 relative to no change
fit_tab = pd.DataFrame({name: {"train_RMSE": rmse(y_tr, p["train"]), "valid_RMSE": rmse(y_va, p["valid"]),
                               "test_RMSE": rmse(y_te, p["test"]),
                               "train_R2": 1 - ((y_tr - p["train"]) ** 2).sum() / ((y_tr - y_tr.mean()) ** 2).sum(),
                               "test_R2_vs_no_change": 1 - ((y_te - p["test"]) ** 2).sum() / (y_te ** 2).sum()}
                        for name, p in preds.items()}).T
# how much do the predictions actually move, and do they line up with the realized changes?
fit_tab["test_pred_sd"] = [np.std(p["test"]) for p in preds.values()]
fit_tab["test_pred_min"] = [np.min(p["test"]) for p in preds.values()]
fit_tab["test_pred_max"] = [np.max(p["test"]) for p in preds.values()]
fit_tab["test_corr_with_actual"] = [np.corrcoef(p["test"], y_te)[0, 1] if np.std(p["test"]) > 0 else np.nan
                                    for p in preds.values()]
fit_tab.round(3)

# %%
# is the RMSE gap against the benchmark statistically meaningful?
# simple Diebold-Mariano style test: t-stat of the squared-error difference (no-change minus model).
# for 1-step-ahead forecasts the loss differences are close to uncorrelated, so I use the plain standard error.
dm_rows = []
for name in preds:
    if name.startswith("No-change"):
        continue
    d = y_te.values ** 2 - (y_te.values - preds[name]["test"]) ** 2
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    dm_rows.append([name, d.mean(), t])
pd.DataFrame(dm_rows, columns=["model", "mean SE gain vs no-change (bp^2)", "t-stat"]).set_index("model").round(2)

# %% [markdown]
# ### Actual vs predicted (model selected on validation RMSE)

# %%
p_sel = preds[selected]["test"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
ax = axes[0]
ax.plot(test.index, y_te, color="black", marker="o", ms=4, lw=1.2, label="actual")
ax.plot(test.index, p_sel, color="tab:orange", marker="s", ms=4, lw=1.2, label=f"predicted: {selected}")
ax.axhline(0, color="grey", lw=0.8)
ax.set_ylabel("Next-month 10Y change (bp)")
ax.set_title("Test period: actual vs predicted (by forecast origin)")
ax.legend(fontsize=8)
ax = axes[1]
ax.scatter(p_sel, y_te, color="tab:orange", s=18)
lim = max(abs(y_te).max(), abs(p_sel).max()) * 1.1
ax.plot([-lim, lim], [-lim, lim], color="grey", ls="--", lw=0.8, label="45 degree line")
ax.axhline(0, color="grey", lw=0.5)
ax.axvline(0, color="grey", lw=0.5)
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_xlabel("Predicted (bp)")
ax.set_ylabel("Actual (bp)")
ax.set_title(f"corr = {np.corrcoef(p_sel, y_te)[0, 1]:.2f}")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG + "actual_vs_pred.png", dpi=200)
plt.show()

# %% [markdown]
# ### Is performance stable through the test sample?

# %%
# cumulative squared-error advantage over the no-change benchmark (rising line = model doing better)
fig, ax = plt.subplots(figsize=(11, 4))
styles = {"Linear (base)": ("tab:blue", "-"), "Linear (regime)": ("tab:blue", "--"),
          "GBoost (base)": ("tab:orange", "-"), "GBoost (regime)": ("tab:orange", "--")}
for name, (col, ls) in styles.items():
    gain = y_te.values ** 2 - (y_te.values - preds[name]["test"]) ** 2
    lab = name + (" (identical to base)" if name == "GBoost (regime)" else "")
    ax.plot(test.index, np.cumsum(gain), color=col, ls=ls, lw=1.6, label=lab)
ax.axhline(0, color="black", lw=0.8)
ax.set_ylabel("Cumulative SE(no change) - SE(model), bp^2")
ax.set_title("Cumulative squared-error gain vs no-change benchmark over the test period")
ax.legend(fontsize=8, ncol=2)
plt.tight_layout()
plt.savefig(FIG + "cum_gain.png", dpi=200)
plt.show()

# %%
# RMSE by calendar year of the forecast origin
yr = test.index.year
by_year = pd.DataFrame({name: pd.Series((y_te.values - p["test"]) ** 2, index=yr).groupby(level=0).mean() ** 0.5
                        for name, p in preds.items()})
by_year.insert(0, "n", pd.Series(1, index=yr).groupby(level=0).sum())
by_year.round(1)

# %%
# how much do the few largest moves matter? drop the 5 largest |actual| test months and recompute
big = y_te.abs().nlargest(5).index
print("5 largest test moves (bp):", {d.strftime("%Y-%m"): y_te[d] for d in big})
keep = ~y_te.index.isin(big)
rob = pd.DataFrame({name: {"RMSE_all": rmse(y_te, p["test"]), "RMSE_without_top5": rmse(y_te[keep], p["test"][keep]),
                           "DirAcc_all": dir_acc(y_te, p["test"]), "DirAcc_without_top5": dir_acc(y_te[keep], p["test"][keep])}
                    for name, p in preds.items()}).T
rob.round(3)

# %%
# what does gradient boosting rely on? (impurity importance from the training fit)
imp = pd.DataFrame({s: pd.Series(gb[s].feature_importances_, index=SPECS[s]) for s in SPECS}).fillna(0)
imp.sort_values("base", ascending=False).round(3)

# %% [markdown]
# ### Two diagnostics

# %%
# (a) Gradient boosting: are the regime dummies ever used?
same = (gb_search["base"].sort_index()["valid_RMSE"].values == gb_search["regime"].sort_index()["valid_RMSE"].values)
print(f"grid settings where base and regime GB give the same validation RMSE: {same.sum()} of {len(same)}")
print("test predictions identical for the selected GB fits:", np.allclose(preds["GBoost (base)"]["test"], preds["GBoost (regime)"]["test"]))
# the regimes are a function of PC1-PC3, which are already features, so any split on a dummy can be
# matched (or beaten) by a split on PC1/PC2. Check how well the PCs alone separate the regimes:
for r in [2, 3, 4]:
    print(f"Regime {r}: training PC1 range of members {train.loc[train.regime == r, 'PC1'].min():.2f} to "
          f"{train.loc[train.regime == r, 'PC1'].max():.2f}")

# %%
# (b) Linear regression: multicollinearity. The PCs are linear combinations of the 6 yields, and the
# spreads and the 10Y level are (almost exactly) linear combinations of the same yields.
from numpy.linalg import cond
Z = (train[BASE_FEATS] - train[BASE_FEATS].mean()) / train[BASE_FEATS].std()
print("condition number of the standardized base feature matrix:", round(cond(Z.values), 1))
vif = {}
for f in BASE_FEATS:
    others = [g for g in BASE_FEATS if g != f]
    r2 = LinearRegression().fit(train[others], train[f]).score(train[others], train[f])
    vif[f] = 1 / (1 - r2)
pd.Series(vif, name="VIF").round(1).sort_values(ascending=False)

# %% [markdown]
# **Discussion** (target in bp; 53 test months for every specification; 2 realized zero changes in test)
#
# | Model (test) | MAE | RMSE | Dir. acc. | R2 vs no change |
# |---|---|---|---|---|
# | No-change | 23.49 | 29.24 | 0.038 | 0 |
# | Linear (base) | 25.19 | 32.08 | 0.491 | -0.203 |
# | Linear (regime) | 24.10 | 30.27 | 0.491 | -0.071 |
# | GBoost (base) | 24.04 | 29.98 | 0.434 | -0.051 |
# | GBoost (regime) | 24.04 | 29.98 | 0.434 | -0.051 |
#
# **Do the linear or nonlinear models improve meaningfully over no change?** No. On the test set every model has a higher MAE and RMSE than simply predicting zero (out-of-sample R2 from -0.05 to -0.20). The DM-style t-stats are all negative (-0.66 to -1.66), so the models are, if anything, slightly worse, and none is significantly better. The predictions also have essentially zero correlation with the realized changes (-0.00 to 0.10). The models get about 43-49% of directions right, which is no better than a coin flip (51% of test months were up). The benchmark's 3.8% only comes from the 2 exact-zero months, because a zero forecast is a "correct direction" only when nothing changes, so its directional number is not comparable. Gradient boosting won on validation (RMSE 20.57 vs 21.24 for no change), but only because the selected setting (200 depth-1 trees at learning rate 0.01) is so heavily shrunk that it predicts almost a constant (test predictions between -6.7 and +1.6 bp, sd 1.8). In other words, it is close to the benchmark. Its small negative bias (training mean -1.6 bp) then costs it in a test period where yields drifted up (mean +5.5 bp).
#
# **Does adding the regime indicator help?** Not in any meaningful way.
# - For gradient boosting the regime-augmented model is **identical** to the base model. The regime is just a coarse function of PC1-PC3 (for example, Regime 4 is PC1 > 2.5 in training), and those are already features, so a split on PC1 is always at least as good as a split on a dummy. The dummies are never chosen. Only 4 of the 18 grid settings (deeper trees) differ at all.
# - For linear regression the regime version has a lower test RMSE than the base version (30.27 vs 32.08), but it was **worse** on validation (32.88 vs 27.03) and is still worse than no change. The improvement flips sign between samples, which looks like noise rather than real information. Regime 1 never appears after 2018, and validation is almost all Regime 2, so the dummy coefficients are estimated from training regimes that do not repeat in the same way.
#
# **Is the performance stable, or driven by a few large moves?** The ranking is driven by the volatile 2022 period. The cumulative-gain plot shows the linear models losing most of their ground in 2022 (Linear base RMSE 46.4 vs 38.7 for no change in 2022), when the Fed hiked fast and the 10Y moved 40-70 bp in some months. After 2023 the lines are mostly flat: in 2024-2025 all models are within about 2.5 bp of the benchmark each year (Linear regime is slightly better in 2023-24). Dropping the 5 largest test moves (Feb/Mar/Aug 2022, Aug/Oct 2023) lowers every RMSE by about 4-6 bp, and Linear (regime) then edges ahead of no change (24.63 vs 24.98), which shows how fragile any ranking is. So there is no stable advantage for any model; the results depend on a handful of big rate moves.
#
# **Why does strong in-sample fit not mean good out-of-sample forecasts?**
# - The linear models have the best training fit (train R2 0.12-0.17, lower train RMSE than no change) but the worst validation and test errors. Part of that "fit" is just noise in 179 noisy months.
# - The features are almost perfectly collinear: PC1, the 10Y level and the two spreads are all linear combinations of the same six yields (VIFs up to 15,000, condition number 360). OLS spreads large, offsetting coefficients across them (PC2 about +100, 10Y-3M about -47 bp per pp), which fit training well but swing wildly when the yield curve moves outside the training range (2020-21 zero rates, the deep 2023 inversion; see the range check in Section 3).
# - The relationships are not stable over time: monetary-policy regimes, QE and the 2022 inflation shock change how yields react. A model fit on 2000-2018 learns patterns (for example, a falling-rate drift) that did not continue.
# - Monthly 10Y changes are close to unpredictable (roughly a random walk in an efficient bond market), so the signal-to-noise ratio is very low and any flexible model mostly fits noise. Validation helped here by choosing the most conservative boosting setting.

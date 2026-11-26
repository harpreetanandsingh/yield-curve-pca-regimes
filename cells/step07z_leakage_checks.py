# %% [markdown]
# ## Time-series leakage checks
#
# Eight timing and leakage checks. Each check below prints PASS or FAIL, and the notebook stops if any of them fails.

# %%
checks = {}

# 1. target shifted correctly to month t+1
nxt_month = fs.index + pd.offsets.MonthEnd(1)
ok1 = (nxt_month.isin(df.index).all()
       and np.allclose(fs["target_bp"].values, (df.loc[nxt_month, "DGS10"].values - fs["DGS10"].values) * 100))
checks["1. target is y10(t+1) - y10(t), next calendar month"] = ok1

# %%
# 2. no future yield or macro observation is used as a predictor.
# Truncation test: for every forecast origin t, delete all data after month t (and the month-t macro
# values, which are not published yet at the end of t), rebuild the features with the fitted
# scaler / PCA / K-means, and check that the features at t do not change.
def build_features(raw):
    out = pd.DataFrame(index=raw.index)
    ok = raw[YIELDS].notna().all(axis=1)
    sc = pca.transform(scaler.transform(raw.loc[ok, YIELDS]))
    for i in range(3):
        out[f"PC{i+1}"] = np.nan
        out.loc[ok, f"PC{i+1}"] = sc[:, i]
    out["S10_2"] = raw["DGS10"] - raw["DGS2"]
    out["S10_3M"] = raw["DGS10"] - raw["DGS3MO"]
    out["DGS10"] = raw["DGS10"]
    out["dy10_lag_bp"] = ((raw["DGS10"] - raw["DGS10"].shift(1)) * 100).round(6)
    out["CPI_lag1"] = raw["CPI_YOY"].shift(1)
    out["UNRATE_lag1"] = raw["UNRATE"].shift(1)
    out["FEDFUNDS_lag1"] = raw["FEDFUNDS"].shift(1)
    reg = pd.Series(np.nan, index=raw.index)
    reg[ok] = [relabel[k] for k in kmeans.predict(out.loc[ok, PCS].values)]
    for r in [2, 3, 4]:
        out[f"reg_{r}"] = np.where(reg.isna(), np.nan, (reg == r).astype(float))
    return out

raw_cols = YIELDS + ["FEDFUNDS", "CPI_YOY", "UNRATE"]
raw0 = df[raw_cols]
feats_all = BASE_FEATS + REG_FEATS
max_diff = 0.0
for t in fs.index:
    raw_t = raw0.copy()
    raw_t.loc[raw_t.index > t, :] = np.nan                       # nothing after month t
    raw_t.loc[t, ["FEDFUNDS", "CPI_YOY", "UNRATE"]] = np.nan     # month-t macro not yet released
    f_t = build_features(raw_t).loc[t, feats_all]
    max_diff = max(max_diff, np.nanmax(np.abs(f_t.values - fs.loc[t, feats_all].values.astype(float))))
    assert f_t.notna().all(), t
print(f"truncation test over {len(fs)} origins: max feature difference = {max_diff:.2e}")
checks["2. no future yield / macro data in the features (truncation test)"] = max_diff < 1e-9
checks["2b. USREC and same-month macro values are not features"] = not set(
    ["USREC", "CPI_YOY", "UNRATE", "FEDFUNDS"]) & set(feats_all)

# %%
# 3. CPI, unemployment and FEDFUNDS lagged one month
ok3 = all(np.allclose(fs[lag].values, df[v].reindex(fs.index - pd.offsets.MonthEnd(1)).values)
          for v, lag in lag_names.items())
checks["3. CPI_YOY, UNRATE, FEDFUNDS enter with a one-month lag"] = ok3

# 4-6. scaler, PCA and K-means fit on training data only: refit each on the 181 training months
# and check that we get exactly the same fitted objects
sc_chk = StandardScaler().fit(X_train)
checks["4. scaler fit on training only (181 months, all <= 2018-12)"] = (
    scaler.n_samples_seen_ == 181 and X_train.index.max() <= pd.Timestamp("2018-12-31")
    and np.allclose(scaler.mean_, sc_chk.mean_) and np.allclose(scaler.scale_, sc_chk.scale_))
pca_chk = PCA().fit(sc_chk.transform(X_train))
checks["5. PCA fit on training only (same loadings up to sign)"] = (
    pca.n_samples_ == 181 and np.allclose(np.abs(pca.components_), np.abs(pca_chk.components_)))
km_chk = KMeans(n_clusters=4, random_state=42, n_init=20).fit(df.loc[train_mask, PCS].values)
checks["6. K-means fit on training only (same centres)"] = (
    len(kmeans.labels_) == 181 and np.allclose(np.sort(kmeans.cluster_centers_, axis=0),
                                               np.sort(km_chk.cluster_centers_, axis=0)))

# %%
# 7-8. hyperparameters chosen on train/validation only, and the test set used only for the final evaluation.
# Placebo test: replace the test targets with random numbers and rerun the whole model-selection and
# fitting step. If the test sample were used anywhere before the final scoring, the chosen settings
# or the test predictions would change.
rng = np.random.default_rng(0)
y_te_fake = pd.Series(rng.normal(0, 100, len(y_te)), index=y_te.index)

def select_and_fit(y_train, y_valid, y_test):
    """Same procedure as in Section 7. y_test is passed in but should never be used."""
    out = {}
    for spec, feats in SPECS.items():
        lr_m = LinearRegression().fit(train[feats], y_train)
        out[f"Linear ({spec})"] = (None, lr_m.predict(test[feats]))
        best, best_rmse = None, np.inf
        for n, d, lr in grid:
            m = GradientBoostingRegressor(n_estimators=n, max_depth=d, learning_rate=lr,
                                          min_samples_leaf=5, random_state=42).fit(train[feats], y_train)
            v = rmse(y_valid, m.predict(valid[feats]))
            if v < best_rmse:
                best, best_rmse = (n, d, lr), v
        m = GradientBoostingRegressor(n_estimators=best[0], max_depth=best[1], learning_rate=best[2],
                                      min_samples_leaf=5, random_state=42).fit(train[feats], y_train)
        out[f"GBoost ({spec})"] = (best, m.predict(test[feats]))
    return out

placebo = select_and_fit(y_tr, y_va, y_te_fake)
same_params = all(placebo[f"GBoost ({s})"][0] == (int(gb_search[s].iloc[0].n_estimators),
                                                   int(gb_search[s].iloc[0].max_depth),
                                                   gb_search[s].iloc[0].learning_rate) for s in SPECS)
same_preds = all(np.allclose(placebo[name][1], preds[name]["test"]) for name in placebo)
checks["7. GB settings chosen on validation RMSE only (unchanged when test targets are randomised)"] = same_params
checks["8. test sample used only for final evaluation (test predictions unchanged by placebo targets)"] = same_preds
checks["8b. training rows end before 2019, validation rows inside 2019-2021, no refit on validation"] = (
    train.index.max() < pd.Timestamp("2019-01-01") and valid.index.min() >= pd.Timestamp("2019-01-01")
    and valid.index.max() + pd.offsets.MonthEnd(1) <= pd.Timestamp("2021-12-31")
    and all(np.allclose(lin[s].coef_, LinearRegression().fit(train[SPECS[s]], y_tr).coef_) for s in SPECS))

# %%
for name, ok in checks.items():
    print(("PASS  " if ok else "FAIL  ") + name)
assert all(checks.values()), "a time-series check failed"
print("\nall", len(checks), "checks passed")

"""
dmv_common.py  --  Reusable end-to-end analytics toolkit
Course: Experiments for Data Analytics and Visualization (IIIT Sonepat)

Covers: veracity audit, imputation benchmark (Mean/Median/kNN/Regression),
outlier detection (Z-score & Tukey IQR), binning/noise smoothing,
redundancy tests (Pearson r & chi-square), PCA, Haar wavelets,
numerosity reduction (regression, k-Means, stratified sampling),
normalisation, supervised discretisation, OLAP operations,
leakage-free scikit-learn pipelines, ANOVA, and EDA charts.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import (RobustScaler, OneHotEncoder, StandardScaler,
                                   MinMaxScaler)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     cross_validate)
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier

ACC, GREY = "#b03a2e", "#8a8a8a"          # Tufte-style: one accent colour + grey


def header(title):
    print("\n" + "=" * 80 + f"\n{title}\n" + "=" * 80)


def tufte(ax):
    """Remove chart-junk: no top/right spines, light ticks."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=3, colors="#444")


# ----------------------------------------------------------------- MISSING VALUES
def _filled_predictors(df, predictors):
    return df[predictors].fillna(df[predictors].median())


def impute_apply(df, col, predictors, method):
    """Return a copy of df[col] with NaNs filled by the chosen method."""
    s = df[col].copy()
    miss = s.isna()
    if method == "mean":
        s[miss] = s.mean()
    elif method == "median":
        s[miss] = s.median()
    elif method == "knn":
        data = df[[col] + predictors]
        sc = StandardScaler().fit(data)
        arr = KNNImputer(n_neighbors=5).fit_transform(sc.transform(data))
        s[miss] = sc.inverse_transform(arr)[:, 0][miss.values]
    elif method == "regression":
        X = _filled_predictors(df, predictors)
        lr = LinearRegression().fit(X[~miss], s[~miss])
        s[miss] = lr.predict(X[miss])
    return s


def impute_benchmark(df, col, predictors, frac=0.10, seed=0):
    """Hide 10% of KNOWN values, impute with each method, compare RMSE."""
    rng = np.random.default_rng(seed)
    known = df[df[col].notna()].copy().reset_index(drop=True)
    mask = rng.random(len(known)) < frac
    truth = known.loc[mask, col].values
    tmp = known.copy()
    tmp.loc[mask, col] = np.nan
    out = {}
    for m in ["mean", "median", "knn", "regression"]:
        filled = impute_apply(tmp, col, predictors, m)
        out[m] = float(np.sqrt(np.mean((filled[mask].values - truth) ** 2)))
    return pd.Series(out, name="RMSE")


# ----------------------------------------------------------------- OUTLIERS
def outlier_report(df, cols):
    rows = []
    for c in cols:
        s = df[c].dropna()
        z = np.abs(stats.zscore(s))
        q1, q3 = s.quantile([.25, .75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        rows.append(dict(column=c, z_gt_3=int((z > 3).sum()),
                         iqr_outliers=int(((s < lo) | (s > hi)).sum()),
                         lower_fence=round(lo, 2), upper_fence=round(hi, 2)))
    return pd.DataFrame(rows).set_index("column")


def cap_to_fences(s):
    q1, q3 = s.quantile([.25, .75])
    iqr = q3 - q1
    return s.clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)


# ----------------------------------------------------------------- BINNING
def bin_smooth(s, nbins=10):
    """Equal-depth binning: smoothing by bin means, medians and boundaries."""
    s = s.dropna().sort_values()
    parts = [s.loc[idx] for idx in np.array_split(s.index, nbins)]
    by_mean = pd.concat([pd.Series(p.mean(), index=p.index) for p in parts])
    by_med = pd.concat([pd.Series(p.median(), index=p.index) for p in parts])

    def boundary(p):
        lo, hi = p.min(), p.max()
        return p.apply(lambda v: lo if abs(v - lo) <= abs(v - hi) else hi)
    by_bnd = pd.concat([boundary(p) for p in parts])
    return pd.DataFrame({"original": s, "by_mean": by_mean, "by_median": by_med,
                         "by_boundary": by_bnd}).sort_index()


# ----------------------------------------------------------------- HAAR WAVELET
def haar_dwt(x, levels=3):
    a, details = np.asarray(x, float), []
    for _ in range(levels):
        avg = (a[0::2] + a[1::2]) / np.sqrt(2)
        det = (a[0::2] - a[1::2]) / np.sqrt(2)
        details.append(det)
        a = avg
    return a, details


def haar_idwt(a, details):
    for det in reversed(details):
        out = np.empty(len(a) * 2)
        out[0::2] = (a + det) / np.sqrt(2)
        out[1::2] = (a - det) / np.sqrt(2)
        a = out
    return a


def haar_compress(x, levels=3, keep=0.25):
    n = len(x) - len(x) % (2 ** levels)
    x = np.asarray(x[:n], float)
    a, det = haar_dwt(x, levels)
    allc = np.concatenate([a] + det)
    thr = np.quantile(np.abs(allc), 1 - keep)
    a2 = np.where(np.abs(a) >= thr, a, 0)
    d2 = [np.where(np.abs(d) >= thr, d, 0) for d in det]
    rec = haar_idwt(a2, d2)
    return x, rec, float(np.sqrt(np.mean((x - rec) ** 2)))


# ----------------------------------------------------------------- DISCRETISATION
def tree_discretise(x, y, leaves=4):
    """Supervised (entropy-based) discretisation using a decision tree."""
    t = DecisionTreeClassifier(max_leaf_nodes=leaves, criterion="entropy",
                               min_samples_leaf=0.05, random_state=0).fit(x.to_frame(), y)
    cuts = sorted(t.tree_.threshold[t.tree_.feature >= 0])
    edges = [-np.inf] + cuts + [np.inf]
    return pd.cut(x, edges), cuts


# ----------------------------------------------------------------- MAIN PIPELINE
def run_pipeline(df_raw, cfg, out):
    os.makedirs(out, exist_ok=True)
    T, num, cat = cfg["target"], cfg["num"], cfg["cat"]
    res = {}

    # 1 ---------------------------------------------------------- EXPLORATION
    header("1. DATA EXPLORATION (structured CSV + semi-structured JSON already merged)")
    print("Shape:", df_raw.shape)
    print(df_raw.dtypes.to_string())
    print(df_raw[num].describe().T.round(2).to_string())
    print(f"\nTarget '{T}' distribution:\n{df_raw[T].value_counts(normalize=True).round(3).to_string()}")

    # 2 ---------------------------------------------------------- VERACITY
    header("2. VERACITY AUDIT")
    audit = pd.DataFrame({"missing_%": (df_raw.isna().mean() * 100).round(2),
                          "n_unique": df_raw.nunique()})
    print(audit.to_string())
    n_dup = df_raw.duplicated(subset=cfg["id_col"]).sum()
    print(f"\nDuplicate records on '{cfg['id_col']}': {n_dup}")
    print("Impossible negative values:\n", (df_raw[num] < 0).sum()[lambda s: s > 0].to_string() or "none")
    df = df_raw.drop_duplicates(subset=cfg["id_col"]).reset_index(drop=True)

    # 3 ---------------------------------------------------------- IMPUTATION
    header("3. MISSING-VALUE IMPUTATION (benchmark on artificially hidden values)")
    col, pred = cfg["impute_col"], cfg["impute_pred"]
    bench = impute_benchmark(df, col, pred)
    best = bench.idxmin()
    print(bench.round(3).to_string())
    print(f"--> Best method for '{col}': {best}")
    clean = df.copy()
    clean[col] = impute_apply(clean, col, pred, best)
    for c in num:
        clean[c] = clean[c].fillna(clean[c].median())
    for c in cat:
        clean[c] = clean[c].fillna(clean[c].mode()[0])
    print("Missing after cleaning:", int(clean[num + cat].isna().sum().sum()))
    print("NOTE: this globally-imputed frame is for EDA only; the ML pipeline in "
          "step 10 re-imputes inside each CV fold (leakage-free).")

    # 4 ---------------------------------------------------------- OUTLIERS
    header("4. OUTLIER DETECTION (Z-score & Tukey IQR fences)")
    rep = outlier_report(clean, cfg["outlier_cols"])
    print(rep.to_string())
    for c in cfg["outlier_cols"]:
        clean[c + "_capped"] = cap_to_fences(clean[c])
    print("Handled by winsorising to the IQR fences (new *_capped columns).")

    # 5 ---------------------------------------------------------- BINNING
    header("5. NOISE SMOOTHING VIA EQUAL-DEPTH BINNING")
    sm = bin_smooth(clean[cfg["bin_col"]], nbins=10)
    print(sm.head(8).round(2).to_string())
    print("Std-dev original vs by_mean:", round(sm.original.std(), 2), "->", round(sm.by_mean.std(), 2))

    # 6 ---------------------------------------------------------- REDUNDANCY
    header("6. REDUNDANCY TESTS (Pearson r for numeric, chi-square for categorical)")
    corr = clean[num].corr()
    redundant = []
    for i, a in enumerate(num):
        for b in num[i + 1:]:
            if abs(corr.loc[a, b]) > 0.90 and b not in redundant:
                redundant.append(b)
                print(f"Redundant pair: {a} ~ {b} (r={corr.loc[a, b]:.3f}) -> dropping '{b}'")
    chi = []
    for c in cat:
        ct = pd.crosstab(clean[c], clean[T])
        chi2, p, dof, _ = stats.chi2_contingency(ct)
        chi.append(dict(feature=c, chi2=round(chi2, 2), dof=dof, p_value=p,
                        significant=p < 0.05))
    chi = pd.DataFrame(chi).set_index("feature").sort_values("p_value")
    print("\nChi-square test of each categorical feature vs target:")
    print(chi.to_string())
    res["corr"], res["chi"], res["redundant"] = corr, chi, redundant

    # 7 ---------------------------------------------------------- REDUCTION
    header("7. DATA REDUCTION")
    keep_num = [c for c in cfg["pca_cols"] if c not in redundant]
    Z = StandardScaler().fit_transform(clean[keep_num])
    pca = PCA().fit(Z)
    evr = pca.explained_variance_ratio_
    k95 = int(np.argmax(np.cumsum(evr) >= 0.95) + 1)
    print("Explained variance ratio:", np.round(evr, 3))
    print(f"PCA: {len(keep_num)} features -> {k95} components keep >=95% variance")
    res["pca_scores"] = PCA(n_components=2).fit_transform(Z)

    x, rec, rmse = haar_compress(clean[cfg["bin_col"]].values[:1024], levels=3, keep=0.25)
    print(f"Haar wavelet (3 levels, keep 25% coeffs) on '{cfg['bin_col']}': RMSE={rmse:.2f} "
          f"(4x compression)")

    y_, x_ = cfg["reg"]
    lr = LinearRegression().fit(clean[[x_]], clean[y_])
    r2 = lr.score(clean[[x_]], clean[y_])
    print(f"Parametric numerosity reduction: {y_} = {lr.intercept_:.2f} + {lr.coef_[0]:.2f}*{x_} "
          f"(R^2={r2:.3f}); 2 parameters replace {len(clean)} values")

    km = KMeans(n_clusters=50, n_init=10, random_state=0).fit(Z)
    print(f"k-Means numerosity reduction: {len(Z)} rows -> 50 centroids "
          f"(inertia={km.inertia_:.0f})")

    strat = clean.groupby([T, cfg["strat"]], group_keys=False)
    sample = strat.sample(frac=0.2, random_state=0)
    print(f"Stratified 20% sample ({len(sample)} rows). Target rate full={clean[T].mean():.3f} "
          f"sample={sample[T].mean():.3f}")

    # 8 ---------------------------------------------------------- TRANSFORMATION
    header("8. NORMALISATION & DISCRETISATION")
    v = clean[[cfg["bin_col"]]]
    tf = pd.DataFrame({
        "raw": v[cfg["bin_col"]],
        "minmax": MinMaxScaler().fit_transform(v).ravel(),
        "zscore": StandardScaler().fit_transform(v).ravel(),
        "robust": RobustScaler().fit_transform(v).ravel(),
        "decimal": v[cfg["bin_col"]] / 10 ** len(str(int(v[cfg["bin_col"]].abs().max()))),
    })
    print(tf.describe().T.round(3).to_string())
    clean["bin_supervised"], cuts = tree_discretise(clean[cfg["bin_col"]], clean[T])
    print("Supervised cut-points:", np.round(cuts, 1))
    print(clean.groupby("bin_supervised", observed=True)[T].agg(["count", "mean"]).round(3).to_string())

    # 9 ---------------------------------------------------------- OLAP
    header("9. OLAP DATA-CUBE OPERATIONS")
    d = cfg["olap"]
    print("ROLL-UP (state level):")
    print(clean.groupby(d["state"])[T].agg(["count", "mean"]).round(3).sort_values("mean").to_string())
    print("\nDRILL-DOWN (state x year):")
    print(clean.pivot_table(index=d["state"], columns=d["year"], values=T, aggfunc="mean").round(2).head(6).to_string())
    yr = clean[d["year"]].max()
    print(f"\nSLICE ({d['year']}=={yr}):")
    print(clean[clean[d["year"]] == yr].groupby(d["cat"])[T].mean().round(3).to_string())
    top = clean[d["state"]].value_counts().index[:3]
    print(f"\nDICE (top-3 states {list(top)}, last 3 years):")
    dice = clean[clean[d["state"]].isin(top) & (clean[d["year"]] >= yr - 2)]
    print(dice.pivot_table(index=d["state"], columns=d["cat"], values=T, aggfunc="mean").round(3).to_string())
    print("\nPIVOT (rotate: category x state):")
    print(clean.pivot_table(index=d["cat"], columns=d["state"], values=T, aggfunc="mean").round(2).iloc[:, :5].to_string())

    # 10 --------------------------------------------------------- ML PIPELINE
    header("10. LEAKAGE-FREE scikit-learn PIPELINE")
    m_num = [c for c in num if c not in redundant and c not in cfg["model_exclude"]]
    m_cat = [c for c in cat if c not in cfg["model_exclude"]]
    print("Numeric features :", m_num)
    print("Categorical      :", m_cat)
    print("Excluded (leakage/redundant):", cfg["model_exclude"] + redundant)
    X, y = df[m_num + m_cat], df[T].astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", RobustScaler())]), m_num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), m_cat)])
    models = {"LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
              "RandomForest": RandomForestClassifier(300, class_weight="balanced",
                                                     min_samples_leaf=5, random_state=0, n_jobs=-1)}
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    res["cv"] = {}
    for name, mdl in models.items():
        pipe = Pipeline([("prep", pre), ("model", mdl)])
        s = cross_validate(pipe, Xtr, ytr, cv=cv, scoring=["roc_auc", "f1"])
        res["cv"][name] = float(s["test_roc_auc"].mean())
        print(f"{name}: CV AUC={s['test_roc_auc'].mean():.3f}+/-{s['test_roc_auc'].std():.3f}  "
              f"F1={s['test_f1'].mean():.3f}")
    pipe = Pipeline([("prep", pre), ("model", models["RandomForest"])]).fit(Xtr, ytr)
    pr = pipe.predict(Xte)
    res["holdout_auc"] = float(roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1]))
    print("\nHold-out test (RandomForest):  AUC =", round(res["holdout_auc"], 3))
    print(classification_report(yte, pr, digits=3))
    print("Confusion matrix:\n", confusion_matrix(yte, pr))
    names = pipe.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(pipe.named_steps["model"].feature_importances_, index=names)
    imp.index = [i.split("__", 1)[1] for i in imp.index]
    res["imp"] = imp.sort_values(ascending=False)
    print("\nTop drivers:\n", res["imp"].head(8).round(3).to_string())

    # 11 --------------------------------------------------------- HYPOTHESIS TESTS
    header("11. ONE-WAY ANOVA")
    vcol, gcol = cfg["anova"]
    groups = [g[vcol].values for _, g in clean.groupby(gcol)]
    F, p = stats.f_oneway(*groups)
    print(f"H0: mean {vcol} is equal across all '{gcol}' groups")
    print(f"F = {F:.2f}, p = {p:.3g} -> {'REJECT H0' if p < 0.05 else 'fail to reject H0'}")
    res["anova"] = (F, p)

    # 12 --------------------------------------------------------- EDA CHARTS
    header("12. EDA CHARTS saved to " + out)
    c0 = cfg["bin_col"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(clean[c0], bins=40, color=GREY, edgecolor="white")
    ax[0].set_title(f"Histogram: {c0}")
    xs = np.sort(clean[c0])
    ax[1].plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=ACC)
    ax[1].set_title(f"ECDF: {c0}")
    for a in ax:
        tufte(a)
    fig.tight_layout(); fig.savefig(f"{out}/01_hist_ecdf.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    grp = [clean.loc[clean[T] == k, c0] for k in (0, 1)]
    ax[0].boxplot(grp, tick_labels=["No (0)", "Yes (1)"]); ax[0].set_title(f"Box plot: {c0} by {T}")
    ax[1].violinplot(grp, showmedians=True); ax[1].set_xticks([1, 2]); ax[1].set_xticklabels(["No (0)", "Yes (1)"])
    ax[1].set_title(f"Violin plot: {c0} by {T}")
    for a in ax:
        tufte(a)
    fig.tight_layout(); fig.savefig(f"{out}/02_box_violin.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(num))); ax.set_xticklabels(num, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(num))); ax.set_yticklabels(num, fontsize=8)
    fig.colorbar(im); ax.set_title("Pearson correlation matrix")
    fig.tight_layout(); fig.savefig(f"{out}/03_correlation.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(range(1, len(evr) + 1), evr, color=GREY)
    ax.plot(range(1, len(evr) + 1), np.cumsum(evr), "o-", color=ACC)
    ax.set_title("PCA scree plot"); ax.set_xlabel("Component"); tufte(ax)
    fig.tight_layout(); fig.savefig(f"{out}/04_scree.png", dpi=200); plt.close(fig)
    print("Saved 01_hist_ecdf, 02_box_violin, 03_correlation, 04_scree")

    res["clean"], res["df"] = clean, df
    return res

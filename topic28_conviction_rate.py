"""
TOPIC 28 -- The study of conviction rate in Rape and POCSO Act cases:
Identifying gaps in investigation & prosecution and strategies to raise conviction.

HOW TO USE REAL DATA: replace make_cases() with pd.read_csv() of NCRB 'Crime in India'
(Tables on disposal of cases by courts) from data.gov.in / ncrb.gov.in, keeping the same
column names (or edit CFG below).
"""
import json, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dmv_common import run_pipeline, tufte, ACC, GREY, header

ROLL_NO = int(os.environ.get("ROLL_NO", 12345))   # set via:  ROLL_NO=<your roll> python ...
np.random.seed(ROLL_NO)
OUT = "output/topic28"
os.makedirs(OUT, exist_ok=True)

# ----------------------------------------------------------------------------
# PROBLEM FORMULATION
#   Universe : all rape / POCSO cases whose trial concluded in 2018-2023 (12 states)
#   Sample   : 6,000 trial-concluded cases (synthetic, seeded by roll number)
#   Target   : convicted (1 = conviction, 0 = acquittal/discharge)
#   H1: Timely forensic/DNA evidence raises conviction probability
#   H2: Hostile witnesses lower conviction probability
#   H3: Mean trial duration differs significantly across states (ANOVA)
# ----------------------------------------------------------------------------
STATES = {  # name: (code, state-level conviction effect)
    "Uttar Pradesh": ("UP", -.20), "Delhi": ("DL", .05), "Haryana": ("HR", .15),
    "Rajasthan": ("RJ", .25), "Madhya Pradesh": ("MP", .10), "Maharashtra": ("MH", .00),
    "Kerala": ("KL", .35), "Tamil Nadu": ("TN", .20), "West Bengal": ("WB", -.15),
    "Bihar": ("BR", -.30), "Gujarat": ("GJ", .05), "Punjab": ("PB", .00)}


def make_state_json(path):
    """Semi-structured source #2: nested JSON with DUPLICATE/CONFLICTING state entries."""
    rng = np.random.default_rng(ROLL_NO)
    rows = []
    for name, (code, eff) in STATES.items():
        rows.append({"name": name, "code": code, "reported_year": 2022,
                     "infrastructure": {"fsl_labs": int(rng.integers(1, 8) + 3 * (eff > .1)),
                                        "special_courts": int(rng.integers(5, 60))}})
    rows.append({**rows[0], "reported_year": 2020,                       # stale conflicting row
                 "infrastructure": {"fsl_labs": 1, "special_courts": 4}})
    with open(path, "w") as f:
        json.dump({"states": rows}, f, indent=1)


def make_cases(n=6000):
    rng = np.random.default_rng(ROLL_NO)
    names = list(STATES)
    st = rng.choice(names, n)
    ctype = rng.choice(["Rape", "POCSO"], n, p=[.58, .42])
    age = np.where(ctype == "POCSO", rng.integers(3, 18, n), rng.integers(16, 50, n)).astype(float)
    known = rng.random(n) < np.where(ctype == "POCSO", .85, .75)
    fir = rng.lognormal(1.0, 1.0, n)
    med = rng.random(n) < .70
    dna = rng.random(n) < .35
    fsl = rng.lognormal(3.6, .6, n)
    chargesheet = np.clip(rng.normal(75, 25, n), 10, None) + .3 * fsl
    trial = rng.lognormal(6.0, .5, n) + np.array([(STATES[s][1]) * -250 for s in st])
    adj = rng.poisson(np.clip(trial, 30, None) / 60)
    hostile = rng.random(n) < np.clip(.10 + .12 * known + .0002 * trial, 0, .8)
    couns = rng.random(n) < .5
    special = rng.random(n) < np.where(ctype == "POCSO", .8, .45)
    eff = np.array([STATES[s][1] for s in st])
    logit = (-1.4 + .8 * dna + .6 * med + .5 * couns + .3 * special - .9 * hostile
             - .004 * (fsl - 37) - .0006 * (trial - 400) - .05 * adj - .02 * fir + eff)
    conv = rng.random(n) < 1 / (1 + np.exp(-logit))
    yn = lambda a: np.where(a, "Yes", "No")
    df = pd.DataFrame({
        "case_id": np.arange(n), "state_code": [STATES[s][0] for s in st],
        "year": rng.integers(2018, 2024, n), "case_type": ctype, "victim_age": age,
        "accused_known": yn(known), "fir_delay_days": fir, "medical_within_24h": yn(med),
        "dna_collected": yn(dna), "forensic_delay_days": fsl, "chargesheet_days": chargesheet,
        "trial_days": trial, "adjournments": adj, "hostile_witness": yn(hostile),
        "victim_counselling": yn(couns), "special_court": yn(special), "convicted": conv.astype(int)})
    df["trial_months"] = df.trial_days / 30.4 + rng.normal(0, .2, n)       # redundant column
    for c, p in [("forensic_delay_days", .08), ("fir_delay_days", .05), ("victim_age", .03)]:
        df.loc[rng.random(n) < p, c] = np.nan                               # missing values
    oi = rng.choice(n, 25, replace=False)                                   # outliers
    df.loc[oi, "trial_days"] *= 8; df.loc[oi, "trial_months"] *= 8
    df = pd.concat([df, df.sample(30, random_state=1)], ignore_index=True)  # duplicates
    return df


# ------------------------------------------------------------ SCHEMA INTEGRATION
cases = make_cases()
make_state_json(f"{OUT}/state_infrastructure.json")
cases.to_csv(f"{OUT}/cases_raw.csv", index=False)

header("0. MULTI-SOURCE SCHEMA INTEGRATION + ENTITY/CONFLICT RESOLUTION")
meta = pd.json_normalize(json.load(open(f"{OUT}/state_infrastructure.json"))["states"])
meta.columns = [c.replace("infrastructure.", "") for c in meta.columns]
print("JSON flattened:", meta.shape, "| duplicate state entries:", meta.code.duplicated().sum())
meta = (meta.sort_values("reported_year").drop_duplicates("code", keep="last")      # conflict -> latest wins
            .rename(columns={"name": "state"}))
df = cases.merge(meta[["code", "state", "fsl_labs", "special_courts"]],
                 left_on="state_code", right_on="code", how="left").drop(columns=["code", "state_code"])
print("Integrated schema:", list(df.columns))

CFG = dict(
    target="convicted", id_col="case_id",
    num=["victim_age", "fir_delay_days", "forensic_delay_days", "chargesheet_days",
         "trial_days", "adjournments", "trial_months", "fsl_labs", "special_courts"],
    cat=["case_type", "state", "accused_known", "medical_within_24h", "dna_collected",
         "hostile_witness", "victim_counselling", "special_court"],
    impute_col="forensic_delay_days", impute_pred=["chargesheet_days", "trial_days", "adjournments"],
    outlier_cols=["trial_days", "forensic_delay_days", "chargesheet_days"],
    bin_col="trial_days",
    pca_cols=["victim_age", "fir_delay_days", "forensic_delay_days", "chargesheet_days",
              "trial_days", "adjournments", "trial_months", "fsl_labs", "special_courts"],
    reg=("trial_days", "adjournments"), strat="case_type", model_exclude=[],
    olap=dict(state="state", year="year", cat="case_type"),
    anova=("trial_days", "state"))

R = run_pipeline(df, CFG, OUT)
clean = R["clean"]

# ------------------------------------------------------------ EXECUTIVE DASHBOARD
header("13. EXECUTIVE DASHBOARD")
fig = plt.figure(figsize=(18, 10))
gs = fig.add_gridspec(2, 3, hspace=.5, wspace=.75)
fig.suptitle("Conviction in Rape & POCSO Cases - Executive Dashboard", fontsize=16,
             x=.07, ha="left", fontweight="bold")

ax = fig.add_subplot(gs[0, 0]); r = clean.groupby("state").convicted.mean().sort_values()
ax.hlines(range(len(r)), 0, r.values, color="#ccc"); ax.plot(r.values, range(len(r)), "o", color=ACC)
ax.set_yticks(range(len(r))); ax.set_yticklabels(r.index, fontsize=8)
ax.axvline(clean.convicted.mean(), color=GREY, ls=":"); ax.set_title("A. Conviction rate by state (dotted = national)", loc="left")
ax.xvals = None; tufte(ax)

ax = fig.add_subplot(gs[0, 1]); t = clean.pivot_table(index="year", columns="case_type", values="convicted")
for c, col in zip(t.columns, [ACC, GREY]):
    ax.plot(t.index, t[c], color=col, lw=2); ax.text(t.index[-1] + .05, t[c].iloc[-1], c, color=col, va="center")
ax.set_title("B. Conviction trend by case type", loc="left"); tufte(ax)

ax = fig.add_subplot(gs[0, 2])
bins = pd.cut(clean.forensic_delay_days, [0, 20, 40, 80, 1e4], labels=["<20d", "20-40d", "40-80d", ">80d"])
b = clean.groupby(bins, observed=True).convicted.mean()
ax.bar(b.index.astype(str), b.values, color=[GREY, GREY, GREY, ACC]); ax.set_title("C. Slower forensics -> lower conviction", loc="left"); tufte(ax)

ax = fig.add_subplot(gs[1, 0])
grp = [clean.loc[clean.convicted == k, "trial_days_capped"] for k in (0, 1)]
v = ax.violinplot(grp, showmedians=True); ax.set_xticks([1, 2]); ax.set_xticklabels(["Acquitted", "Convicted"])
ax.set_title("D. Trial duration (days, capped)", loc="left"); tufte(ax)

ax = fig.add_subplot(gs[1, 1]); h = clean.groupby(["hostile_witness", "dna_collected"]).convicted.mean().unstack()
x = np.arange(2); ax.bar(x - .2, h["No"], .4, color=GREY, label="No DNA"); ax.bar(x + .2, h["Yes"], .4, color=ACC, label="DNA collected")
ax.set_xticks(x); ax.set_xticklabels(["Witness stable", "Witness hostile"]); ax.legend(frameon=False)
ax.set_title("E. Hostile witness vs DNA evidence", loc="left"); tufte(ax)

ax = fig.add_subplot(gs[1, 2]); im = R["imp"].head(8)[::-1]
ax.barh(im.index, im.values, color=ACC); ax.set_title("F. Top predictors (Random Forest)", loc="left"); tufte(ax)

fig.savefig(f"{OUT}/dashboard.png", dpi=200, bbox_inches="tight")
print("Saved", f"{OUT}/dashboard.png")

# ------------------------------------------------------------ KEY METRICS (used by the PDF report)
fb = clean.groupby(pd.cut(clean.forensic_delay_days, [0, 20, 40, 80, 1e4]), observed=True).convicted.mean()
sr = clean.groupby("state").convicted.mean().sort_values()
rate = lambda col, v: clean[clean[col] == v].convicted.mean()
METRICS = dict(
    n=len(clean), rate=clean.convicted.mean(),
    dna_yes=rate("dna_collected", "Yes"), dna_no=rate("dna_collected", "No"),
    host_yes=rate("hostile_witness", "Yes"), host_no=rate("hostile_witness", "No"),
    med_yes=rate("medical_within_24h", "Yes"), med_no=rate("medical_within_24h", "No"),
    couns_yes=rate("victim_counselling", "Yes"), couns_no=rate("victim_counselling", "No"),
    fsl_fast=fb.iloc[0], fsl_slow=fb.iloc[-1],
    best_state=sr.index[-1], best_rate=sr.iloc[-1], worst_state=sr.index[0], worst_rate=sr.iloc[0],
    anova_F=R["anova"][0], anova_p=R["anova"][1],
    cv_lr=R["cv"]["LogisticRegression"], cv_rf=R["cv"]["RandomForest"], holdout=R["holdout_auc"],
    top=list(R["imp"].head(3).index))
json.dump(METRICS, open(f"{OUT}/metrics.json", "w"), indent=1, default=float)

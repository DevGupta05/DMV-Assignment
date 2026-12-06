"""
TOPIC 29 -- Large pendency of court cases relating to Crime Against Women and Children:
Identifying systemic gaps and delays in justice delivery and impact on the criminal justice system.

HOW TO USE REAL DATA: NJDG (njdg.ecourts.gov.in), NCRB 'Crime in India' (pendency tables) and
Rajya/Lok Sabha answers on data.gov.in. Keep the same column names or edit CFG below.
"""
import json, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dmv_common import run_pipeline, tufte, ACC, GREY, header

ROLL_NO = int(os.environ.get("ROLL_NO", 12345))   # set via:  ROLL_NO=<your roll> python ...
np.random.seed(ROLL_NO)
OUT = "output/topic29"
os.makedirs(OUT, exist_ok=True)

# ----------------------------------------------------------------------------
# PROBLEM FORMULATION
#   Universe : all pending/disposed cases under crimes against women & children (12 states)
#   Sample   : 8,000 cases (synthetic, seeded by roll number)
#   Target   : long_pending (1 if case age > 365 days)
#   LEAKAGE NOTE: case age_days and filed_year DEFINE the target -> excluded from ML features.
#   H1: Judicial vacancy, adjournments and pending forensic reports increase pendency risk
#   H2: Mean case age differs significantly across court types (ANOVA)
# ----------------------------------------------------------------------------
STATES = {"Uttar Pradesh": "UP", "Delhi": "DL", "Haryana": "HR", "Rajasthan": "RJ",
          "Madhya Pradesh": "MP", "Maharashtra": "MH", "Kerala": "KL", "Tamil Nadu": "TN",
          "West Bengal": "WB", "Bihar": "BR", "Gujarat": "GJ", "Punjab": "PB"}
COURT_EFFECT = {"Sessions Court": .15, "Fast Track Special Court": -.35,
                "POCSO Special Court": -.15, "Magistrate Court": .05}


def make_state_json(path):
    """Semi-structured source #2 (nested JSON) with a stale duplicate entry."""
    rng = np.random.default_rng(ROLL_NO)
    rows = [{"name": n, "code": c, "reported_year": 2023,
             "judiciary": {"vacancy_pct": float(rng.uniform(5, 40)),
                           "judges_per_million": float(rng.uniform(8, 25))}}
            for n, c in STATES.items()]
    rows.append({**rows[3], "reported_year": 2019,
                 "judiciary": {"vacancy_pct": 5.0, "judges_per_million": 25.0}})
    json.dump({"states": rows}, open(path, "w"), indent=1)
    return {r["code"]: r["judiciary"]["vacancy_pct"] for r in rows[:len(STATES)]}


def make_cases(vac, n=8000):
    rng = np.random.default_rng(ROLL_NO)
    codes = list(STATES.values())
    st = rng.choice(codes, n)
    court = rng.choice(list(COURT_EFFECT), n, p=[.35, .20, .25, .20])
    crime = rng.choice(["Rape", "POCSO", "Dowry Death", "Kidnapping", "Acid Attack",
                        "Domestic Cruelty"], n, p=[.25, .25, .1, .15, .05, .2])
    adj = rng.poisson(8, n)
    witnesses = rng.poisson(6, n) + 1
    absc = rng.random(n) < .12
    fpend = rng.random(n) < np.where(np.isin(crime, ["Rape", "POCSO"]), .35, .10)
    load = rng.lognormal(6.4, .4, n)
    v = np.array([vac[s] for s in st])
    ce = np.array([COURT_EFFECT[c] for c in court])
    age = np.exp(5.0 + .03 * adj + .5 * fpend + .3 * absc + .0004 * (load - 600)
                 + .015 * v + .04 * witnesses + ce + rng.normal(0, .5, n))
    yn = lambda a: np.where(a, "Yes", "No")
    df = pd.DataFrame({
        "case_id": np.arange(n), "state_code": st, "court_type": court, "crime_category": crime,
        "stage": rng.choice(["Cognizance", "Charge Framing", "Prosecution Evidence", "Arguments",
                             "Judgment Reserved"], n, p=[.1, .15, .5, .15, .1]),
        "adjournments": adj.astype(float), "witnesses": witnesses.astype(float),
        "accused_absconding": yn(absc), "forensic_report_pending": yn(fpend),
        "caseload_per_judge": load, "age_days": age})
    df["filed_year"] = (2024 - np.floor(df.age_days / 365)).astype(int).clip(2010, 2023)
    df["long_pending"] = (df.age_days > 365).astype(int)
    df["age_months"] = df.age_days / 30.4 + rng.normal(0, .3, n)           # redundant column
    for c, p in [("caseload_per_judge", .07), ("witnesses", .05), ("adjournments", .04)]:
        df.loc[rng.random(n) < p, c] = np.nan                               # missing values
    oi = rng.choice(n, 30, replace=False)                                   # outliers
    df.loc[oi, "age_days"] *= 6; df.loc[oi, "age_months"] *= 6
    return pd.concat([df, df.sample(40, random_state=1)], ignore_index=True)   # duplicates


vac = make_state_json(f"{OUT}/state_judiciary.json")
cases = make_cases(vac)
cases.to_csv(f"{OUT}/cases_raw.csv", index=False)

header("0. MULTI-SOURCE SCHEMA INTEGRATION + ENTITY/CONFLICT RESOLUTION")
meta = pd.json_normalize(json.load(open(f"{OUT}/state_judiciary.json"))["states"])
meta.columns = [c.replace("judiciary.", "") for c in meta.columns]
print("JSON flattened:", meta.shape, "| duplicate state entries:", meta.code.duplicated().sum())
meta = (meta.sort_values("reported_year").drop_duplicates("code", keep="last")
            .rename(columns={"name": "state"}))
df = cases.merge(meta[["code", "state", "vacancy_pct", "judges_per_million"]],
                 left_on="state_code", right_on="code", how="left").drop(columns=["code", "state_code"])
print("Integrated schema:", list(df.columns))

CFG = dict(
    target="long_pending", id_col="case_id",
    num=["adjournments", "witnesses", "caseload_per_judge", "age_days", "age_months",
         "vacancy_pct", "judges_per_million"],
    cat=["court_type", "crime_category", "stage", "accused_absconding",
         "forensic_report_pending", "state"],
    impute_col="caseload_per_judge", impute_pred=["adjournments", "witnesses", "vacancy_pct"],
    outlier_cols=["age_days", "caseload_per_judge", "adjournments"],
    bin_col="age_days",
    pca_cols=["adjournments", "witnesses", "caseload_per_judge", "age_days", "age_months",
              "vacancy_pct", "judges_per_million"],
    reg=("age_days", "adjournments"), strat="court_type",
    model_exclude=["age_days", "age_months", "filed_year"],       # <- target-defining => leakage
    olap=dict(state="state", year="filed_year", cat="court_type"),
    anova=("age_days", "court_type"))

R = run_pipeline(df, CFG, OUT)
clean = R["clean"]

header("13. EXECUTIVE DASHBOARD")
fig = plt.figure(figsize=(18, 10))
gs = fig.add_gridspec(2, 3, hspace=.5, wspace=.75)
fig.suptitle("Pendency in Crimes Against Women & Children - Executive Dashboard",
             fontsize=16, x=.07, ha="left", fontweight="bold")

ax = fig.add_subplot(gs[0, 0]); r = clean.groupby("state").long_pending.mean().sort_values()
ax.hlines(range(len(r)), 0, r.values, color="#ccc"); ax.plot(r.values, range(len(r)), "o", color=ACC)
ax.set_yticks(range(len(r))); ax.set_yticklabels(r.index, fontsize=8)
ax.set_title("A. Share of cases pending > 1 year", loc="left"); tufte(ax)

ax = fig.add_subplot(gs[0, 1]); order = ["Cognizance", "Charge Framing", "Prosecution Evidence", "Arguments", "Judgment Reserved"]
s = clean.stage.value_counts(normalize=True).reindex(order)
ax.bar(range(5), s.values, color=[GREY, GREY, ACC, GREY, GREY]); ax.set_xticks(range(5))
ax.set_xticklabels(["Cogniz.", "Charge", "Evidence", "Args", "Reserved"], fontsize=9)
ax.set_title("B. Cases stall at the evidence stage", loc="left"); tufte(ax)

ax = fig.add_subplot(gs[0, 2]); cts = list(COURT_EFFECT)
ax.violinplot([clean.loc[clean.court_type == c, "age_days_capped"] for c in cts], showmedians=True)
ax.set_xticks(range(1, 5)); ax.set_xticklabels(["Sessions", "Fast Track", "POCSO", "Magistrate"], fontsize=9)
ax.set_title("C. Case age by court type (days, capped)", loc="left"); tufte(ax)

ax = fig.add_subplot(gs[1, 0]); sm = clean.sample(1500, random_state=0)
ax.scatter(sm.adjournments, sm.age_days_capped, s=6, color=GREY, alpha=.5)
b = np.polyfit(clean.adjournments, clean.age_days_capped, 1); xs = np.linspace(0, clean.adjournments.max(), 50)
ax.plot(xs, np.polyval(b, xs), color=ACC, lw=2); ax.set_xlabel("Adjournments")
ax.set_title("D. Each adjournment adds ~%d days" % b[0], loc="left"); tufte(ax)

ax = fig.add_subplot(gs[1, 1]); t = clean.groupby("forensic_report_pending").long_pending.mean()
a = clean.groupby("accused_absconding").long_pending.mean()
ax.bar([0, 1, 2.5, 3.5], [t["No"], t["Yes"], a["No"], a["Yes"]], color=[GREY, ACC, GREY, ACC])
ax.set_xticks([0, 1, 2.5, 3.5]); ax.set_xticklabels(["FSL done", "FSL\npending", "Accused\npresent", "Accused\nabsconding"], fontsize=9)
ax.set_title("E. Risk of >1-year pendency", loc="left"); tufte(ax)

ax = fig.add_subplot(gs[1, 2]); im = R["imp"].head(8)[::-1]
ax.barh(im.index, im.values, color=ACC); ax.set_title("F. Top predictors (Random Forest)", loc="left"); tufte(ax)

fig.savefig(f"{OUT}/dashboard.png", dpi=200, bbox_inches="tight")
print("Saved", f"{OUT}/dashboard.png")

# ------------------------------------------------------------ KEY METRICS (used by the PDF report)
sr = clean.groupby("state").long_pending.mean().sort_values()
rate = lambda col, v: clean[clean[col] == v].long_pending.mean()
med = clean.groupby("court_type").age_days.median()
METRICS = dict(
    n=len(clean), pct_long=clean.long_pending.mean(),
    worst_state=sr.index[-1], worst_rate=sr.iloc[-1], best_state=sr.index[0], best_rate=sr.iloc[0],
    evidence_share=(clean.stage == "Prosecution Evidence").mean(),
    fsl_yes=rate("forensic_report_pending", "Yes"), fsl_no=rate("forensic_report_pending", "No"),
    abs_yes=rate("accused_absconding", "Yes"), abs_no=rate("accused_absconding", "No"),
    slope=float(b[0]), med_fast=med["Fast Track Special Court"], med_sessions=med["Sessions Court"],
    anova_F=R["anova"][0], anova_p=R["anova"][1],
    cv_lr=R["cv"]["LogisticRegression"], cv_rf=R["cv"]["RandomForest"], holdout=R["holdout_auc"],
    top=list(R["imp"].head(3).index))
json.dump(METRICS, open(f"{OUT}/metrics.json", "w"), indent=1, default=float)

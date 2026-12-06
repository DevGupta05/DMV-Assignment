# Data Analytics & Visualization - Mandatory Assignments (Topics 28 & 29)

IIIT Sonepat | Department of IT | Faculty In-charge: Dr. Mukesh Mann

| Topic | Title | Script |
|---|---|---|
| 28 | Conviction rate in Rape and POCSO Act cases: gaps in investigation & prosecution | `topic28_conviction_rate.py` |
| 29 | Large pendency of court cases relating to Crime Against Women and Children | `topic29_case_pendency.py` |

Both topics apply the full course pipeline: veracity audit, imputation benchmark (mean / median / kNN / regression),
outlier detection (Z-score & Tukey IQR), binning, multi-source schema integration and conflict resolution,
redundancy tests (Pearson r, chi-square), PCA, Haar wavelets, numerosity reduction (regression, k-Means,
stratified sampling), normalisation, supervised discretisation, OLAP operations, leakage-free scikit-learn
pipelines, one-way ANOVA, and a Tufte-style executive dashboard.

## Run
```bash
pip install -r requirements.txt
python run_all.py --roll <YOUR_ROLL_NO>      # seeds np.random.seed(roll), writes ./output/
python build_report.py --name "Your Name" --roll <YOUR_ROLL_NO> \
       --github https://github.com/<user>/<repo> --email you@iiitsonepat.ac.in   # -> report/DMV_Assignment_Report.pdf
```

## Structure
```
dmv_common.py                 shared toolkit (all course techniques)
topic28_conviction_rate.py    Topic 28 data generator + analysis + dashboard
topic29_case_pendency.py      Topic 29 data generator + analysis + dashboard
run_all.py                    runs both topics, saves console logs
build_report.py               builds the hardcopy PDF (cover page with GitHub QR code)
output/topic28, output/topic29   datasets (CSV/JSON), console.txt, charts, dashboard.png, metrics.json
```

## Data note
Datasets are **synthetic** (permitted by the assignment) and seeded with the university roll number.
To use real data (NCRB *Crime in India*, NJDG, data.gov.in), replace `make_cases()` with a `pd.read_csv(...)`
keeping the same column names, or edit the `CFG` dictionary.

## Dashboards
![Topic 28](output/topic28/dashboard.png)
![Topic 29](output/topic29/dashboard.png)

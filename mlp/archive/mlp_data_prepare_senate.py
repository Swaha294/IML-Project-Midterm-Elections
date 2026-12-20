import sys
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

VAL_SPLIT = 2024
CLIP_RECEIPTS = 5.0

###########
# LOAD DATA
###########

# data path (same layout as the House pipeline)
data_path = "../data/"

# 2012-2024 general election results (House + Senate); keep Senate only
res_raw = pd.read_csv(data_path + "hw4_results_2012_2024.csv")
# FEC money for the same races (full two-year cycle)
money_hist = pd.read_csv(data_path + "hw5_money_2012_2024.csv")
# 2026 race file, 2026 FEC money (through Sept 30), and 2026 actual results
races26 = pd.read_csv(data_path + "us_federal_midterm_2026_november_with_votes.csv")
money26 = pd.read_csv(data_path + "races_money_2026.csv")
votes26 = pd.read_csv(data_path + "us_federal_midterm_2026_votes.csv")

#############
# HELPERS
#############

def incumbent_indicator(df):
    """+1 if the D-side candidate is the incumbent, -1 if the R-side candidate is,
    0 for open seats (same coding as the House pipeline)."""
    inc_name = df["incumbent_name"].fillna("")
    by_name = np.select(
        [df["dem_candidate"].fillna("") == inc_name,
         df["rep_candidate"].fillna("") == inc_name],
        [1, -1], default=0,
    )
    by_name = np.where(inc_name == "", 0, by_name)
    # fall back on incumbent party when names are formatted differently
    by_party = np.where(df["open_seat"] == 1, 0,
                        df["incumbent_party"].map({"D": 1, "R": -1}).fillna(0))
    return np.where(by_name != 0, by_name, by_party)


def log_receipt_ratio(df):
    return np.log((df["dem_receipts"].fillna(0) + 1) /
                  (df["rep_receipts"].fillna(0) + 1))

#############
# HISTORICAL SENATE DATA (2012-2024)
#############

df_results = (
    res_raw
    [res_raw["office"] == "senate"]
    # keep only races with both a D-side and an R-side candidate
    [res_raw["contested"] == 1]
    .merge(money_hist[["race_id", "dem_receipts", "rep_receipts"]],
           on="race_id", how="left")
    .sort_values(["state", "year"])
    .reset_index(drop=True)
)
df_results["dem_share_total"] = df_results["dem_votes"] / (df_results["dem_votes"] + df_results["rep_votes"])
df_results["pvi_hist"] = df_results["pvi"]                      # state PVI going into the election
df_results["dem_to_rep_receipts"] = log_receipt_ratio(df_results).clip(-CLIP_RECEIPTS, CLIP_RECEIPTS)
df_results["is_incumbent"] = incumbent_indicator(df_results)

###############
# TRAINING DATA
###############

# no demographic variables: only partisan lean, money and incumbency
train_vars = [
    "pvi_hist",
    "dem_to_rep_receipts",
    "is_incumbent",
]
cat_vars = ["is_incumbent"]
response_var = "dem_share_total"

df_train = df_results[df_results["year"] < VAL_SPLIT].copy().reset_index(drop=True)
df_val = (
    df_results
    [(df_results["year"] >= VAL_SPLIT) & (df_results["year"] < 2026)]
    .copy().reset_index(drop=True)
)
df_train = df_train.dropna(subset=train_vars + [response_var])
df_val = df_val.dropna(subset=train_vars + [response_var])

x_train = df_train[train_vars].copy()
y_train = df_train[response_var]
x_val = df_val[train_vars].copy()
y_val = df_val[response_var]

###########
# 2026 TEST
###########

s26 = (
    races26[(races26["office"] == "senate") & (races26["scored"] == 1)]
    [["race_id", "state", "pvi", "dem_candidate", "rep_candidate",
      "incumbent_party", "incumbent_name", "open_seat"]]
    .merge(money26[["race_id", "dem_receipts", "rep_receipts"]], on="race_id", how="left")
)
s26["pvi_hist"] = s26["pvi"]
s26["dem_to_rep_receipts"] = log_receipt_ratio(s26).clip(-CLIP_RECEIPTS, CLIP_RECEIPTS)
s26["is_incumbent"] = incumbent_indicator(s26)

# actual 2026 D-side two-party share (proportion), where results are available
actual26 = votes26[["race_id", "dem_share"]].drop_duplicates("race_id", keep=False)
if actual26["dem_share"].max() > 1:          # tolerate percentage points
    actual26["dem_share"] = actual26["dem_share"] / 100
df_test = (
    s26.merge(actual26, on="race_id", how="inner")
    .dropna(subset=train_vars + ["dem_share"])
    .reset_index(drop=True)
)
df_test["name"] = df_test["dem_candidate"]

x_test = df_test[train_vars].copy()
y_test = df_test["dem_share"]

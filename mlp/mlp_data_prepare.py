import pandas as pd
import numpy as np
import warnings
import sys
warnings.filterwarnings("ignore")

sys.path.append("../")
from mlp_functions import *

VAL_SPLIT = 2024

###########
# LOAD DATA
###########

# data path
data_path = "../data/"
# load data
df_inp = pd.read_csv(data_path + "final_race_year_1998_2026.csv")
df_results = (
    df_inp
    # filter data before 2012
    [df_inp["year"] >= 2012]
    # filter to retain only rows where both dem and rep cands available
    [df_inp["dem_candidate"].notnull() & df_inp["rep_candidate"].notnull()]
    [(df_inp["dem_votes"].fillna(0) > 0) | (df_inp["rep_votes"].fillna(0) > 0)]
    # filter data to only house elections
    [df_inp["office"] == "house"]
    # # filter to only retain elections that were contested by both parties
    # [df_inp["contested"] == 1]
    .reset_index(drop = True)
)
# pooled elections
elec = pd.read_csv(data_path + "elections_pooled.csv")
# load 2026 data
df2026 = (
    pd.read_csv(data_path + "us_federal_midterm_2026_votes.csv")
    .dropna(subset = ["prev_dem_share", "pvi_hist", "pct_white_noncollege", 
                      "dem_to_rep_receipts", "log_foreign_born", "dem_share",
                      "is_incumbent"])
)
# competitive 2026 races
comp26 = (
    pd.read_csv(data_path + "competitive_races_2026.csv")
    .query("office == 'house'")
)
# national Dem two-party House share by year (proportion), from elections_pooled
nat = elec[["year", "in_party", "in_party_house_share"]].copy()
nat["nat_dem"] = np.where(nat["in_party"] == "D",
                          nat["in_party_house_share"],
                          100 - nat["in_party_house_share"]) / 100
nat = nat.set_index("year")["nat_dem"]

#############
# MODIFY DATA
#############

# Select all string and object columns
str_cols = df_results.select_dtypes(include=['object', 'string']).columns
# Strip leading whitespace from those columns
df_results[str_cols] = df_results[str_cols].apply(lambda col: col.str.lstrip())
# group data by office, state, and district in ascending order of years
df_results = (
    df_results
    # add data for incumbent president
    .merge(
        right = elec,
        on = ["year"],
        how = "left"
    )
    .sort_values(
        by = ["office", "state", "district", "year"],
        ascending = [True, True, True, True]
    )
    .reset_index(drop = True)
)
# compute new dem_share based on total votes
df_results["dem_share_total"] = df_results["dem_votes"] / (df_results["dem_votes"] + df_results["rep_votes"])
# average of all previous dem_share_total values within each office/state/district
df_results["prev_dem_share"] = (
    df_results
    .groupby(["office", "state", "district"], dropna=False)["dem_share_total"]
    .transform(lambda x: x.shift(1).expanding().mean())
)
# import whether a democratic candidate won in each historical race
df_results["dem_won"] = (
    df_results["winner_party"] == "D"
).astype(int)
# get indicator of whether candidate is incumbent cand
incumb_conditions = [
    (df_results["dem_candidate"]) == (df_results["incumbent_name"].fillna("")),
    (df_results["rep_candidate"]) == (df_results["incumbent_name"].fillna("")),
    df_results["incumbent_name"].isna()
]
incumb_options = [1, -1, 0]
df_results.loc[:, "is_incumbent"] = np.select(incumb_conditions, incumb_options)
df_results.loc[:, "is_incumbent"] = np.select(incumb_conditions, incumb_options)
# get log form of income
df_results["log_median_hh_income"] = np.log(df_results["median_hh_income_cpi_adj"])
# log form of pop density
df_results["log_pop_density"] = np.log(df_results["density_per_sqmi"])
df_results["log_pop_black"] = np.log(df_results["pct_black_nh"])
df_results["log_pop_hisp"] = np.log(df_results["pct_hispanic"])
df_results["log_foreign_born"] = np.log(df_results["pct_foreign_born"])
# campaign spending
df_results["dem_to_rep_receipts"] = np.log((df_results["dem_receipts"].fillna(0) + 1) / (df_results["rep_receipts"].fillna(0) + 1))
df_results["dem_to_rep_spend"] = (df_results["dem_disbursements"].fillna(0) + 1) / (df_results["rep_disbursements"].fillna(0) + 1)
df_results["dem_to_rep_spend"] = np.log(df_results["dem_to_rep_spend"].clip(lower=1e-10))

# prepare for training split
df_train = prep(df_results)


###############
# TRAINING DATA
###############

# filter data for just house races
train_vars = [
    # "prev_dem_share", 
    "pvi_hist", 
    "pct_white_noncollege",
    "dem_to_rep_receipts", "log_foreign_born",
    "is_incumbent", 
    # "in_party", "in_party_house_share"
]
cat_vars = ["is_incumbent"]
for col in cat_vars:
    df_results[col] = df_results[col].astype("category")
# dem_vars = ["pct_white_noncollege", "log_median_hh_income"]
response_var = "dem_share_total"
# split dataset based on year
df_train = (
    df_results
    [df_results["year"] < VAL_SPLIT]
    # .dropna(subset = [response_var] + dem_vars)
    .copy().reset_index(drop = True)
)
# drop 2012 from training data if prev_dem_share is a variable
if "prev_dem_share" in train_vars:
    df_train = df_train[[df_train["year"] > 2012]].reset_index(drop = True)
df_val = (
    df_results
    [df_results["year"] >= VAL_SPLIT]
    [df_results["year"] < 2026]
    .copy().reset_index(drop = True)
)
# drop nulls since pct na <= 1% 
df_train = df_train.dropna(subset = train_vars + [response_var])
df_val = df_val.dropna(subset = train_vars + [response_var])
# training data
x_train = df_train[train_vars].copy()
y_train = df_train[response_var]
x_val = df_val[train_vars].copy()
y_val = df_val[response_var]

# test data
sing26 = (
    df2026["race_id"].value_counts()
    .reset_index(name = "cnt")
    .query("cnt == 1")["race_id"].tolist()
)
df_test = df2026[
    ["race_id", "state", "district", "name"] + 
    train_vars + ["dem_share"]]
# filter to retain only races with single rows
df_test = df_test[df_test["race_id"].isin(sing26)].reset_index(drop = True)
# convert cat vars to dtype cat
for col in cat_vars:
    df_test[col] = df_test[col].astype("category")

x_test = df_test[train_vars]
y_test = df_test["dem_share"]
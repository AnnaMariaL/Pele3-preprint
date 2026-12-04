import pandas as pd
import numpy as np
import glob
import os
import argparse

# -------- ARGUMENT PARSER --------
parser = argparse.ArgumentParser(description="Summarize SLiM simulation outputs")
parser.add_argument("--input_dir",  type=str, required=True,
                    help="Directory containing simulation .txt files")
parser.add_argument("--output",     type=str, required=True,
                    help="Output summary file for this row (TSV). Will be overwritten.")
parser.add_argument("--row_index",  type=int, required=True,
                    help="Row index of the parameter combination (added as ROW_INDEX column)")
args = parser.parse_args()

INPUT_DIR   = args.input_dir
OUTPUT_FILE = args.output
ROW_INDEX   = args.row_index
GENERATIONS = list(range(1, 102, 10))
# --------------------------------

files = glob.glob(os.path.join(INPUT_DIR, "*.txt"))

if len(files) == 0:
    raise ValueError(f"No .txt files found in {INPUT_DIR}")

dfs = []
param_cols = None

# ---- READ FILES ----
for f in files:
    df = pd.read_csv(f, sep="\t")
    dfs.append(df)

    if param_cols is None:
        param_cols = [c for c in df.columns if c not in [
            "GEN", "N_TEs", "N_cluster", "CN_Hap",
            "CN_PI_indv", "last_eff_transP_rate",
            "N_paramutable"
        ]]

# ---- CHECK PARAMETER CONSISTENCY ----
params_ref = dfs[0][param_cols].iloc[0]

for df in dfs[1:]:
    params_check = df[param_cols].iloc[0]
    if not np.allclose(params_ref.values, params_check.values, equal_nan=True):
        print(f"WARNING: Parameter mismatch detected in {INPUT_DIR}!")

# ---- MERGE ALL DATA ----
all_data = pd.concat(dfs, ignore_index=True)
has_paramutable = "N_paramutable" in all_data.columns

# ---- AGGREGATION ----
results = []

for gen in GENERATIONS:
    subset = all_data[all_data["GEN"] == gen]

    if subset.empty:
        continue

    row = {"ROW_INDEX": ROW_INDEX, "GEN": gen}
    row["n"] = subset.shape[0]

    for col in ["N_TEs", "N_cluster", "CN_PI_indv", "last_eff_transP_rate"]:
        if col in subset.columns:
            row[f"{col}_mean"] = subset[col].mean()

    if has_paramutable:
        row["N_paramutable_mean"] = subset["N_paramutable"].mean()

    if "CN_Hap" in subset.columns:
        x = subset["CN_Hap"]
        row["CN_Hap_mean"]   = x.mean()
        row["CN_Hap_var"]    = x.var()
        row["CN_Hap_min"]    = x.min()
        row["CN_Hap_max"]    = x.max()
        row["CN_Hap_q2.5"]   = np.percentile(x, 2.5)
        row["CN_Hap_median"] = np.percentile(x, 50)
        row["CN_Hap_q97.5"]  = np.percentile(x, 97.5)

    for p in param_cols:
        row[p] = params_ref[p]

    results.append(row)

summary_df = pd.DataFrame(results)

# ---- WRITE OUTPUT (always overwrite — this is a per-row file) ----
os.makedirs(os.path.dirname(os.path.abspath(OUTPUT_FILE)), exist_ok=True)
summary_df.to_csv(OUTPUT_FILE, sep="\t", index=False)

print(f"Done. Wrote {len(summary_df)} rows to {OUTPUT_FILE}  (ROW_INDEX={ROW_INDEX})")

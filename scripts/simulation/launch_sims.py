import pandas as pd
import subprocess
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("--row",        type=int, required=True,  help="Row index to use (0-based)")
parser.add_argument("--n_sample",   type=int, default=1,      help="Number of replicate simulations")
parser.add_argument("--slim_script",type=str, required=True,  help="Path to the SLiM script")
parser.add_argument("--param_file", type=str, required=True,  help="Path to the TSV parameter file")
parser.add_argument("--output_dir", type=str, required=True,
                    help="Directory where SLiM output files will be written. "
                         "Passed to SLiM as OUTDIR; each replicate also receives "
                         "OUTFILE=<output_dir>/sim_<ITER>.txt")
args = parser.parse_args()

# ---- Load parameter table ----
df = pd.read_csv(args.param_file, sep="\t")
row = df.iloc[args.row]
params = row.to_dict()

# ---- Make sure output directory exists ----
os.makedirs(args.output_dir, exist_ok=True)

# ---- Launch replicates ----
for i in range(args.n_sample):
    outfile = os.path.join(args.output_dir, f"sim_{i}.txt")

    cmd = ["slim"]

    # Parameters from the param file
    for key, value in params.items():
        cmd.append(f"-d '{key}={value}'")

    # Replicate index
    cmd.append(f"-d 'ITER={i}'")

    # Output helpers – the SLiM script should use these for writeFile() / similar
    cmd.append(f"-d 'OUTDIR=\"{args.output_dir}\"'")
    cmd.append(f"-d 'OUTFILE=\"{outfile}\"'")

    # SLiM script (must be the last positional argument)
    cmd.append(args.slim_script)

    full_cmd = " ".join(cmd)
    print(f"[row={args.row}  iter={i}] Running: {full_cmd}")
    result = subprocess.run(full_cmd, shell=True)

    if result.returncode != 0:
        raise RuntimeError(
            f"SLiM exited with code {result.returncode} "
            f"(row={args.row}, iter={i}). Aborting."
        )

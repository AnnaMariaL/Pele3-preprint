import pandas as pd
import glob
import os
import argparse

parser = argparse.ArgumentParser(description="Merge per-row SLiM summary files into one final TSV")
parser.add_argument("--row_summaries_dir", type=str, required=True,
                    help="Directory containing summary_row_*.tsv files")
parser.add_argument("--output", type=str, required=True,
                    help="Path for the final merged summary.tsv")
args = parser.parse_args()

files = sorted(
    glob.glob(os.path.join(args.row_summaries_dir, "summary_row_*.tsv")),
    key=lambda f: int(os.path.basename(f).replace("summary_row_", "").replace(".tsv", ""))
)

if not files:
    raise ValueError(f"No summary_row_*.tsv files found in {args.row_summaries_dir}")

print(f"Found {len(files)} per-row summary files. Merging...")

dfs = [pd.read_csv(f, sep="\t") for f in files]
merged = pd.concat(dfs, ignore_index=True).sort_values(["ROW_INDEX", "GEN"])
merged.to_csv(args.output, sep="\t", index=False)

print(f"Done. Wrote {len(merged)} rows to {args.output}")

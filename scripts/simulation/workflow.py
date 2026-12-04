from gwf import Workflow, AnonymousTarget
from gwf.executors import Conda
import pandas as pd
import os

# ===========================================================================
# CONFIGURATION  –  set via environment variables (or edit the defaults below)
#
#   PARAM_FILE   : LHS parameter table, e.g. data/params/basic-training.param
#   SLIM_SCRIPT  : SLiM model, e.g. slim/basic.slim
#   BASE_DIR     : output directory for this simulation batch
#   GWF_ACCOUNT  : SLURM account used for the submitted jobs
#
# Example:
#   PARAM_FILE=$PWD/data/params/basic-training.param \
#   SLIM_SCRIPT=$PWD/slim/basic.slim \
#   BASE_DIR=$PWD/sims/basic/training \
#   gwf -f scripts/simulation/workflow.py run
# ===========================================================================
PARAM_FILE   = os.environ.get("PARAM_FILE",  "data/params/basic-training.param")
SLIM_SCRIPT  = os.environ.get("SLIM_SCRIPT", "slim/basic.slim")
BASE_DIR     = os.environ.get("BASE_DIR",    "sims/basic/training")
N_SAMPLE     = 100          # replicates per parameter combination
SCRIPTS_DIR  = os.path.dirname(os.path.abspath(__file__))
SENTINELS    = os.path.join(BASE_DIR, "sentinels")
# ===========================================================================

conda_env = Conda("slim_env")

gwf = Workflow(defaults={"account": os.environ.get("GWF_ACCOUNT", "EcoGenetics")})


# ---------------------------------------------------------------------------
# TEMPLATES
# ---------------------------------------------------------------------------

def simulate(row_idx, tmp_dir, sentinel, param_file, slim_script, n_sample, scripts_dir):
    inputs  = [param_file, slim_script]
    outputs = [sentinel]
    options = {"cores": 1, "memory": "4g", "walltime": "04:00:00"}
    spec = f"""
    mkdir -p {tmp_dir}
    python {scripts_dir}/launch_sims.py \
        --row         {row_idx} \
        --n_sample    {n_sample} \
        --slim_script {slim_script} \
        --param_file  {param_file} \
        --output_dir  {tmp_dir}
    touch {sentinel}
    """
    return AnonymousTarget(inputs=inputs, outputs=outputs, options=options,
                           spec=spec, executor=conda_env)


def summarize(row_idx, tmp_dir, sim_sentinel, row_summary_file, scripts_dir):
    inputs  = [sim_sentinel]
    outputs = [row_summary_file]
    options = {"cores": 1, "memory": "2g", "walltime": "00:30:00"}
    spec = f"""
    python {scripts_dir}/summarize_slim.py \
        --input_dir {tmp_dir} \
        --output    {row_summary_file} \
        --row_index {row_idx}
    """
    return AnonymousTarget(inputs=inputs, outputs=outputs, options=options,
                           spec=spec, executor=conda_env)


def cleanup(row_idx, tmp_dir, row_summary_file, sentinel):
    inputs  = [row_summary_file]
    outputs = [sentinel]
    options = {"cores": 1, "memory": "512m", "walltime": "00:10:00"}
    spec = f"""
    rm -rf {tmp_dir}
    touch {sentinel}
    """
    return AnonymousTarget(inputs=inputs, outputs=outputs, options=options,
                           spec=spec, executor=conda_env)


# ---------------------------------------------------------------------------
# TARGETS
# ---------------------------------------------------------------------------

df = pd.read_csv(PARAM_FILE, sep="\t")
n_rows = len(df)

for row_idx in range(n_rows):

    tmp_dir          = os.path.join(BASE_DIR, f"tmp_row_{row_idx}")
    row_summary_file = os.path.join(BASE_DIR, "row_summaries", f"summary_row_{row_idx}.tsv")
    sim_sentinel     = os.path.join(SENTINELS, f".sim_done_{row_idx}")
    clean_sentinel   = os.path.join(SENTINELS, f".clean_done_{row_idx}")

    T_sim = gwf.target_from_template(
        f"simulate_row_{row_idx}",
        simulate(row_idx, tmp_dir, sim_sentinel, PARAM_FILE, SLIM_SCRIPT, N_SAMPLE, SCRIPTS_DIR)
    )

    T_sum = gwf.target_from_template(
        f"summarize_row_{row_idx}",
        summarize(row_idx, tmp_dir, T_sim.outputs[0], row_summary_file, SCRIPTS_DIR)
    )

    gwf.target_from_template(
        f"cleanup_row_{row_idx}",
        cleanup(row_idx, tmp_dir, T_sum.outputs[0], clean_sentinel)
    )

"""
Generate parameter sample files for TE invasion simulations (SLiM models).

Usage:
    python generate_sim_param_samples.py -N 100 -S LHS -M default -O output.tsv

"""

import argparse

import numpy as np
import pandas as pd
from emukit.core import ContinuousParameter, ParameterSpace
from emukit.core.initial_designs.latin_design import LatinDesign
from emukit.core.initial_designs.sobol_design import SobolDesign


# ---------------------------------------------------------------------------
# Parameter definitions
# ---------------------------------------------------------------------------

# Parameters shared by all model types
BASE_PARAMS = [
    ContinuousParameter("P_TRANS",   0.025, 0.500),  # Transposition probability
    ContinuousParameter("SEL_ALPHA", 0.001, 0.500),  # DFE beta-distribution: alpha
    ContinuousParameter("SEL_BETA",  10.00, 20.00),  # DFE beta-distribution: beta
    ContinuousParameter("P_IN_PI",   0.010, 0.100),  # Fraction of chromosome that acts as piRNA cluster
    ContinuousParameter("P_HAS_TE",  0.150, 0.500),  # Proportion of lines carrying P-element
]

# Additional parameters per model type (layered on top of BASE_PARAMS)
EXTRA_PARAMS = {
    "default": [],
    "excision": [
        ContinuousParameter("P_EXC",  0.001, 0.25),   # Excision probability per transposing P-element
    ],
    "excision-paramutation": [
        ContinuousParameter("P_EXC",  0.001, 0.25),   # Excision probability per transposing P-element
        ContinuousParameter("P_PARA", 0.001, 0.25),   # Paramutation probability outside piRNA clusters
    ],
}

SAMPLE_METHODS = {
    "LHS":   LatinDesign,
    "SOBOL": SobolDesign,
}


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def build_parameter_space(model_type: str) -> ParameterSpace:
    """Return the ParameterSpace for the requested model type."""
    return ParameterSpace(BASE_PARAMS + EXTRA_PARAMS[model_type])


def sample_parameters(space: ParameterSpace, method: str, n: int) -> pd.DataFrame:
    """Draw n samples from space using the chosen method."""
    designer = SAMPLE_METHODS[method](space)
    points = designer.get_samples(n)
    return pd.DataFrame(points, columns=space.parameter_names)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate parameter combinations for TE invasion simulations."
    )
    parser.add_argument(
        "-N", "--sampleCount",
        type=int, required=True,
        help="Number of samples to draw from the parameter space.",
    )
    parser.add_argument(
        "-S", "--sampleType",
        choices=list(SAMPLE_METHODS), required=True,
        help="Sampling method: LHS (Latin Hypercube) or SOBOL (Sobol sequence).",
    )
    parser.add_argument(
        "-M", "--modelType",
        choices=list(EXTRA_PARAMS), required=True,
        help="SLiM model type — determines which parameters are included.",
    )
    parser.add_argument(
        "-O", "--outputFile",
        required=True,
        help="Path for the tab-separated output file.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    print(f"Model type:   {args.modelType}")
    print(f"Sample type:  {args.sampleType}")
    print(f"Sample count: {args.sampleCount}")
    print(f"Output file:  {args.outputFile}")

    space = build_parameter_space(args.modelType)
    df = sample_parameters(space, args.sampleType, args.sampleCount)

    print(f"Parameters sampled: {list(df.columns)}")

    df.to_csv(args.outputFile, index=False, sep="\t")
    print("Done.")


if __name__ == "__main__":
    main()
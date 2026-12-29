""" equivalent to the workflow in `Cytonorm_test.ipynb`:
creates balanced batch references, trains and applies CytoNorm using the predefined `population` channel, 
exports normalized FCS files, and saves spline plots. 
Input metadata is read from `data/preselect/metadata_sysmex20.csv`; 
normalized files and plots are written under `results/preselection/`.

Run it with `conda run -n flowsom-test python cytonorm_app.py` or set up flowsom-test-env

Each training run also saves the splines as `results/preselection/cytonorm_model_<date>.pkl`.
To normalize further files of the same batches with these splines, put them into `data/apply_cytonorm`
together with a `metadata*.csv` (columns `file_name;batch`, same batch labels as in training),
set `apply_prev_model = True` and run the script. This uses the newest saved model unless
`prev_model_path` names another one. Results are written to `results/apply_cytonorm`."""

print('loading packages and paths...')

import os
from datetime import datetime

import cytonormpy as cnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cytonorm_balanced_reference_module import create_balanced_references
from cytonorm_fcs_export_module import normalize_fcs_with_clusters
from cytonorm_model_module import load_cytonorm_model, prepare_new_files, save_cytonorm_model
from cytonorm_predefined_clusters_module import use_predefined_clusters


SCRIPT_DIRECTORY = os.path.dirname(os.path.abspath(__file__))
INPUT_DIRECTORY = os.path.join(SCRIPT_DIRECTORY, "data", "preselect")
OUTPUT_DIRECTORY = os.path.join(SCRIPT_DIRECTORY, "results", "preselection")
APPLY_INPUT_DIRECTORY = os.path.join(SCRIPT_DIRECTORY, "data", "apply_cytonorm")
APPLY_OUTPUT_DIRECTORY = os.path.join(SCRIPT_DIRECTORY, "results", "apply_cytonorm")
METADATA_FILENAME_PREFIX = "metadata"
MODEL_FILENAME_PREFIX = "cytonorm_model_"

apply_prev_model = False  # False = train from scratch, True = reuse a saved model.
prev_model_path = None  # None = newest model in OUTPUT_DIRECTORY.

EVENTS_PER_SAMPLE = 2000 # for creating balanced batch references
RANDOM_SEED = 187
CHANNELS = ["SSC", "SFL", "FSC", "FSCW"]
CLUSTER_COLUMN = "population"  # Set to None to use FlowSOM metaclustering.
TRANSFORM_CHANNEL_INDICES = [0, 1, 2, 3]  # Zero-based positions in CHANNELS.
ASINH_COFACTOR = 25
N_CLUSTERS = 8 # only used if CLUSTER_COLUMN is None and FlowSOM clustering is performed
QUANTILE_COUNT = 99
OUTPUT_PREFIX = "Norm"
MARKERS_FOR_CLUSTERING = ["SSC", "SFL", "FSC", "FSCW"]


def find_metadata_file(input_directory):
    """Find the sole CSV whose filename starts with the metadata prefix."""
    candidates = sorted(
        os.path.join(input_directory, filename)
        for filename in os.listdir(input_directory)
        if filename.startswith(METADATA_FILENAME_PREFIX)
        and filename.lower().endswith(".csv")
        and os.path.isfile(os.path.join(input_directory, filename))
    )
    if not candidates:
        raise FileNotFoundError(
            f"No CSV filename starting with {METADATA_FILENAME_PREFIX!r} "
            f"found in {input_directory}"
        )
    if len(candidates) > 1:
        raise ValueError(
            f"Expected one metadata CSV in {input_directory}, found: {candidates}"
        )
    return candidates[0]


def plot_spline_mappings(cn, output_directory, markers, run_date):
    """Save dated, transformed-scale spline figures, one per batch."""
    plot_directory = os.path.join(output_directory, "spline_plots")
    os.makedirs(plot_directory, exist_ok=True)
    reference_data = cn._datahandler.get_ref_data_df()
    nrows = len(cn.clusters)
    ncols = len(markers)

    for batch in cn.batches:
        batch_data = reference_data.xs(batch, level="batch")
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(3 * ncols, 2.5 * nrows), squeeze=False
        )

        for col, marker in enumerate(markers):
            values = batch_data[marker].to_numpy()
            values = values[np.isfinite(values)]
            if values.size == 0:
                raise ValueError(f"No finite reference values for batch {batch}, channel {marker}")
            x = np.linspace(values.min(), values.max(), 300)
            for row, cluster in enumerate(cn.clusters):
                ax = axes[row, col]
                spline = cn.splinefuncs.get_spline(
                    batch=batch, cluster=cluster, channel=marker
                )
                ax.plot(x, spline.transform(x), linewidth=1, label="Spline")
                ax.plot(x, x, "k--", linewidth=1, label="No change")
                ax.set_title(f"Cluster {cluster} - {marker}")
                if row == nrows - 1:
                    ax.set_xlabel("Original (transformed)")
                if col == 0:
                    ax.set_ylabel("Normalized (transformed)")

        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right")
        fig.suptitle(f"Cluster spline mappings - batch {batch} - {run_date}")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        plot_path = os.path.join(
            plot_directory, f"spline_batch_{batch}_{run_date}.png"
        )
        try:
            fig.savefig(plot_path, dpi=200, bbox_inches="tight")
        finally:
            plt.close(fig)
        print(f"Saved {plot_path}")


def parameter_lines(metadata_path):
    """Describe the training settings for the run summary and the saved model."""
    cluster_source = (
        f"FCS channel: {CLUSTER_COLUMN}"
        if CLUSTER_COLUMN is not None
        else "FlowSOM metaclustering"
    )
    lines = [
        f"Input directory: {INPUT_DIRECTORY}",
        f"Metadata file: {os.path.basename(metadata_path)}",
        f"Output directory: {OUTPUT_DIRECTORY}",
        f"Channels: {', '.join(CHANNELS)}",
        f"Events per sample for balanced references: {EVENTS_PER_SAMPLE}",
        f"Random seed: {RANDOM_SEED}",
        f"Transform: asinh, cofactor {ASINH_COFACTOR}, channel indices "
        f"{TRANSFORM_CHANNEL_INDICES}",
        f"Quantile count: {QUANTILE_COUNT}",
        f"Output prefix: {OUTPUT_PREFIX}",
        f"Cluster source: {cluster_source}",
    ]
    if CLUSTER_COLUMN is None:
        lines.extend([
            "",
            "Clustering parameters:",
            f"FlowSOM clusters: {N_CLUSTERS}",
            f"Markers for clustering: {', '.join(MARKERS_FOR_CLUSTERING)}",
            "Cluster CV threshold: 2",
        ])
    return lines


def write_run_summary(
    run_date,
    parameters,
    model_path,
    input_files,
    reference_files,
    normalized_files,
    plot_files,
):
    """Write run parameters and generated/input file lists to a text file."""
    summary_path = os.path.join(OUTPUT_DIRECTORY, f"cytonorm_summary_{run_date}.txt")
    lines = [
        "CytoNorm run summary",
        f"Run date: {run_date}",
        "",
        "Parameters:",
        *parameters,
        "",
        f"Saved model: {os.path.basename(model_path)}",
        "",
        "Input FCS files:",
        *(f"- {os.path.basename(file_name)}" for file_name in input_files),
        "",
        "Balanced reference FCS files:",
        *(f"- {os.path.basename(file_name)}" for file_name in reference_files),
        "",
        "Normalized FCS files:",
        *(f"- {os.path.basename(file_name)}" for file_name in normalized_files),
        "",
        "Spline figures:",
        *(f"- {os.path.basename(file_name)}" for file_name in plot_files),
    ]
    write_lines(summary_path, lines)


def write_lines(summary_path, lines):
    with open(summary_path, "w", encoding="utf-8") as summary_file:
        summary_file.write("\n".join(lines) + "\n")
    print(f"Run summary saved to {summary_path}")


def find_latest_model(directory):
    """Return the most recently written model in directory."""
    candidates = [
        os.path.join(directory, filename)
        for filename in (os.listdir(directory) if os.path.isdir(directory) else [])
        if filename.startswith(MODEL_FILENAME_PREFIX) and filename.endswith(".pkl")
    ]
    if not candidates:
        raise FileNotFoundError(f"No saved model in {directory}; run the training first")
    return max(candidates, key=os.path.getmtime)


def apply_model(model_path, input_directory, output_directory):
    """Normalize further files with the splines of a saved model; nothing is retrained."""
    run_date = datetime.now().strftime("%Y-%m-%d_%H-%M")
    bundle = load_cytonorm_model(model_path)
    print(f"Using model {model_path}")
    metadata_path = find_metadata_file(input_directory)
    metadata = pd.read_csv(metadata_path, sep=";")
    input_files = prepare_new_files(bundle, input_directory, metadata)

    unlisted = sorted(
        filename for filename in os.listdir(input_directory)
        if filename.lower().endswith(".fcs") and filename not in input_files
    )
    if unlisted:
        print(f"Warning: skipping FCS files not listed in the metadata: {unlisted}")

    normalize_fcs_with_clusters(
        bundle["model"],
        output_directory,
        prefix=bundle["prefix"],
        file_names=input_files,
        cluster_column=bundle["cluster_column"],
    )
    write_lines(
        os.path.join(output_directory, f"cytonorm_apply_summary_{run_date}.txt"),
        [
            "CytoNorm apply summary",
            f"Run date: {run_date}",
            f"Model: {os.path.basename(model_path)}",
            f"Metadata file: {os.path.basename(metadata_path)}",
            f"Input directory: {input_directory}",
            f"Output directory: {output_directory}",
            "",
            "Model parameters (from the training run):",
            *bundle["parameters"],
            "",
            "Input FCS files:",
            *(f"- {os.path.basename(name)}" for name in input_files),
            "",
            "Normalized FCS files:",
            *(f"- {bundle['prefix']}_{os.path.basename(name)}" for name in input_files),
        ],
    )


def train():
    """Run reference creation, normalization, export, and reporting."""
    # Include the time so repeated runs on the same day keep separate outputs.
    run_date = datetime.now().strftime("%Y-%m-%d_%H-%M")
    metadata_path = find_metadata_file(INPUT_DIRECTORY)
    metadata = pd.read_csv(metadata_path, sep=";")

    balanced_metadata = create_balanced_references(
        INPUT_DIRECTORY,
        metadata,
        random_seed=RANDOM_SEED,
        events_per_sample=EVENTS_PER_SAMPLE,
    )

    cn = cnp.CytoNorm()
    cn.add_transformer(
        cnp.AsinhTransformer(
            channel_indices=TRANSFORM_CHANNEL_INDICES,
            cofactors=ASINH_COFACTOR,
        )
    )
    cn.add_clusterer(cnp.FlowSOM(n_clusters=N_CLUSTERS))
    cn.run_fcs_data_setup(
        input_directory=INPUT_DIRECTORY,
        metadata=balanced_metadata,
        channels=CHANNELS,
        output_directory=OUTPUT_DIRECTORY,
        prefix=OUTPUT_PREFIX,
    )

    if CLUSTER_COLUMN is not None:
        # Use the event-level labels in each FCS instead of model-generated clusters.
        print(use_predefined_clusters(cn, CLUSTER_COLUMN))

    if CLUSTER_COLUMN is None:
        # Assess cluster consistency before fitting the automatic FlowSOM labels.
        cluster_counts = list(range(1, N_CLUSTERS + 1))
        cn.calculate_cluster_cvs(
            n_metaclusters=cluster_counts,
            markers=MARKERS_FOR_CLUSTERING,
        )
        cnp.pl.cv_heatmap(cn, n_metaclusters=cluster_counts, max_cv=2)
        cn.run_clustering(
            markers=MARKERS_FOR_CLUSTERING,
            cluster_cv_threshold=2,
        )

    cn.calculate_quantiles(QUANTILE_COUNT)
    cn.calculate_splines(goal = 'batch_mean') # can be 'batch_median', 'batch_mean' or a specific batch passed as an int
    parameters = parameter_lines(metadata_path)
    os.makedirs(OUTPUT_DIRECTORY, exist_ok=True)
    model_path = os.path.join(OUTPUT_DIRECTORY, f"{MODEL_FILENAME_PREFIX}{run_date}.pkl")
    save_cytonorm_model(
        model_path, cn, metadata, CLUSTER_COLUMN, OUTPUT_PREFIX, parameters
    )
    print(f"Model saved to {model_path}")

    input_files = metadata["file_name"].tolist()
    reference_files = balanced_metadata.loc[
        balanced_metadata["reference"].eq("ref"), "file_name"
    ].tolist()
    normalize_fcs_with_clusters(
        cn,
        OUTPUT_DIRECTORY,
        prefix=OUTPUT_PREFIX,
        file_names=input_files,
        cluster_column=CLUSTER_COLUMN,
    )
    plot_spline_mappings(
        cn,
        OUTPUT_DIRECTORY,
        MARKERS_FOR_CLUSTERING,
        run_date,
    )
    normalized_files = [
        os.path.join(OUTPUT_DIRECTORY, f"{OUTPUT_PREFIX}_{file_name}")
        for file_name in input_files
    ]
    plot_files = [
        os.path.join(
            OUTPUT_DIRECTORY,
            "spline_plots",
            f"spline_batch_{batch}_{run_date}.png",
        )
        for batch in cn.batches
    ]
    write_run_summary(
        run_date,
        parameters,
        model_path,
        input_files,
        reference_files,
        normalized_files,
        plot_files,
    )


def main():
    """Train a new model, or reuse a saved one if apply_prev_model is set."""
    if apply_prev_model:
        apply_model(
            prev_model_path or find_latest_model(OUTPUT_DIRECTORY),
            APPLY_INPUT_DIRECTORY,
            APPLY_OUTPUT_DIRECTORY,
        )
    else:
        train()


if __name__ == "__main__":
    main()

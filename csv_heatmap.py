"""Create normalized heatmaps from sample-by-population CSV matrices.
One heatmap and one clustermap are created for each CSV matrix.
'GvH' is treated as a special column remaining in the first position for clustering purposes.
If a numeric 'GvH' column exists, an additional heatmap with columns 
    sorted by Spearman correlation to 'GvH' (highest first) is created.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import linkage


INPUT_DIR = Path("./data/testing")
OUTPUT_DIR = Path("./results/inference")


def read_matrix(path):
    with path.open(encoding="utf-8-sig") as file:
        header = file.readline()
    if not header:
        raise ValueError(f"{path}: CSV file is empty")
    sep, decimal = (",", ".") if header.count(",") > header.count(";") else (";", ",")
    matrix = pd.read_csv(path, sep=sep, decimal=decimal, index_col=0, encoding="utf-8-sig")
    if matrix.index.name == "GvH":
        numeric_index = pd.to_numeric(matrix.index, errors="coerce")
        if not pd.isna(numeric_index).any():
            matrix.insert(0, "GvH", numeric_index)
            matrix.index = pd.RangeIndex(len(matrix))
    if matrix.empty:
        raise ValueError(f"{path}: expected sample rows and numeric population columns")
    if matrix.index.isna().any():
        raise ValueError(f"{path}: sample labels must not be empty")
    try:
        matrix = matrix.apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: population values must be numeric") from exc
    if not np.isfinite(matrix.to_numpy()).all():
        raise ValueError(f"{path}: population values must be finite and not missing")
    return matrix


def normalize_columns(matrix):
    transformed = np.arcsinh(matrix / 5)
    lower = transformed.quantile(0.05)
    upper = transformed.quantile(0.95)
    minimum = transformed.min()
    maximum = transformed.max()
    middle_range = upper - lower
    full_range = maximum - minimum

    middle = transformed.sub(lower).div(middle_range.where(middle_range != 0, 1))
    normalized = 0.9 * middle.clip(lower=0, upper=1)
    upper_range = maximum - upper
    tail = 0.9 + 0.1 * transformed.sub(upper).div(upper_range.where(upper_range != 0, 1))
    normalized = normalized.where(transformed.le(upper), tail)

    # When a percentile range collapses, preserve variation using the full range.
    fallback = transformed.sub(minimum).div(full_range.where(full_range != 0, 1))
    normalized.loc[:, middle_range == 0] = fallback.loc[:, middle_range == 0]
    # If the upper percentile equals the maximum, there is no interval to scale.
    tied_max = (upper_range == 0) & (middle_range != 0) & (full_range != 0)
    normalized.loc[:, tied_max] = normalized.loc[:, tied_max].mask(
        transformed.loc[:, tied_max].eq(maximum[tied_max]), 1
    )
    return normalized


def column_linkage(matrix):
    remaining = matrix.drop(columns="GvH")
    if len(remaining.columns) < 2:
        return None
    clusters = linkage(remaining.T, method="average", metric="euclidean")
    clusters[:, :2] += 1
    # Attach GvH as a separate root branch; its height is not a measured distance.
    root = [0, len(matrix.columns) + len(remaining.columns) - 2,
            clusters[-1, 2], len(matrix.columns)]
    return np.vstack([clusters, root])


def sort_by_gvh_correlation(raw, matrix):
    # Spearman is rank-based, so the ranking is unaffected by outliers and monotonic scaling.
    correlations = raw.drop(columns="GvH").corrwith(raw["GvH"], method="spearman")
    order = correlations.sort_values(ascending=False, kind="stable", na_position="last").index
    return matrix.loc[:, ["GvH", *order]]


def save_heatmap(matrix, path, figsize):
    fig, ax = plt.subplots(figsize=figsize)
    try:
        sns.heatmap(matrix, cmap="rocket", vmin=0, vmax=1,
                    xticklabels=True, yticklabels=True, ax=ax)
        fig.tight_layout()
        fig.savefig(path, dpi=200)
    finally:
        plt.close(fig)


def create_heatmaps(input_dir=INPUT_DIR, output_dir=OUTPUT_DIR):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    paths = sorted(path for path in input_dir.iterdir()
                   if path.is_file() and path.suffix.lower() == ".csv")
    if not paths:
        raise FileNotFoundError(f"No CSV files found in {input_dir}")
    if len({path.stem for path in paths}) != len(paths):
        raise ValueError("CSV files must have unique names without their extensions")
    output_dir.mkdir(parents=True, exist_ok=True)

    for path in paths:
        raw = read_matrix(path)
        matrix = normalize_columns(raw)
        figsize = (0.6 * len(matrix.columns) + 3, 0.25 * len(matrix) + 3)
        save_heatmap(matrix, output_dir / f"{path.stem}_heatmap.png", figsize)
        if "GvH" in matrix.columns:
            save_heatmap(sort_by_gvh_correlation(raw, matrix),
                         output_dir / f"{path.stem}_sorted_heatmap.png", figsize)

        cluster_matrix = matrix
        col_linkage = None
        if "GvH" in matrix.columns:
            cluster_matrix = matrix.loc[:, ["GvH"] + [c for c in matrix.columns if c != "GvH"]]
            col_linkage = column_linkage(cluster_matrix)
        col_cluster = len(cluster_matrix.columns) > 1 and (
            "GvH" not in cluster_matrix.columns or col_linkage is not None
        )
        cm = sns.clustermap(cluster_matrix, cmap="viridis", vmin=0, vmax=1,
                            xticklabels=True, yticklabels=True,
                            row_cluster=len(matrix) > 1, col_cluster=col_cluster,
                            col_linkage=col_linkage,
                            figsize=figsize)
        try:
            cm.savefig(output_dir / f"{path.stem}_clustermap.png", dpi=200)
        finally:
            plt.close(cm.fig)
        print(f"Heatmaps saved for {path.name} in {output_dir}")


if __name__ == "__main__":
    create_heatmaps()

"""Use per-event cluster assignments stored in FCS files for CytoNorm."""

import os

import flowio
import numpy as np
import pandas as pd
from flowio.exceptions import FCSParsingError


def read_cluster_labels(path, column="population"):
    """Return the integer cluster label of every event, in file order."""
    try:
        fcs = flowio.FlowData(path)
    except FCSParsingError:
        fcs = flowio.FlowData(path, ignore_offset_error=True)
    names = [fcs.channels[str(i)]["PnN"] for i in range(1, fcs.channel_count + 1)]
    if column not in names:
        raise ValueError(f"{path}: cluster column {column!r} not found in {names}")
    values = np.asarray(fcs.events).reshape(-1, fcs.channel_count)[:, names.index(column)]
    if not np.isfinite(values).all() or not np.equal(values, np.round(values)).all():
        raise ValueError(f"{path}: {column!r} must contain only integer cluster labels")
    return values.astype(np.int64)


class FileClusterLabels:
    """Stand-in clusterer returning the labels of the file being normalized."""

    def __init__(self, labels):
        self._labels = labels

    def calculate_clusters(self, X):
        if len(X) != len(self._labels):
            raise ValueError("Number of cluster labels does not match the number of events")
        return self._labels


def use_predefined_clusters(cn, column="population"):
    """Assign labels from the reference FCS files to CytoNorm's reference data.

    Call after run_fcs_data_setup, instead of run_clustering. Returns the number
    of reference events per batch and cluster.
    """
    handler = cn._datahandler
    reference = handler.ref_data_df
    if "clusters" in reference.index.names:
        reference = reference.droplevel("clusters")
    file_names = reference.index.get_level_values(handler.metadata.sample_identifier_column)
    labels = np.empty(len(reference), dtype=np.int64)

    for file_name in file_names.unique():
        path = os.path.join(handler._input_dir, file_name)
        if not os.path.isfile(path):
            raise ValueError(
                f"Reference file not found: {path}. Every batch needs a reference FCS file"
            )
        rows = file_names == file_name
        file_labels = read_cluster_labels(path, column)
        if len(file_labels) != rows.sum():
            raise ValueError(f"{file_name}: reference events do not match the FCS file")
        labels[rows] = file_labels

    counts = pd.crosstab(
        reference.index.get_level_values("batch"), labels,
        rownames=["batch"], colnames=[column],
    )
    missing = [(batch, cluster) for batch in counts.index for cluster in counts.columns
               if counts.at[batch, cluster] == 0]
    if missing:
        raise ValueError(f"Clusters absent from a batch reference (batch, cluster): {missing}")

    reference = reference.assign(clusters=labels).set_index("clusters", append=True)
    handler.ref_data_df = reference
    return counts

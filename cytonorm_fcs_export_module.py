"""Export CytoNorm-normalized FCS files with per-event cluster assignments."""

import json
import os
import tempfile
import warnings

import flowio
import numpy as np
from flowio.exceptions import FCSParsingError

from cytonorm_predefined_clusters_module import FileClusterLabels, read_cluster_labels


def normalize_fcs_with_clusters(cn, output_directory, prefix="Norm", file_names=None,
                                cluster_column=None):
    """Normalize each input file and append a globally scaled cluster channel.

    With cluster_column, each event's cluster is read from that FCS channel
    instead of being assigned by the model's clusterer.

    Cluster IDs are sorted and mapped evenly to 2 through 250 across the
    complete model, not independently per file. A single cluster maps to 2.
    The mapping is also stored in each output file's FCS text metadata.
    """
    clusters = list(cn.clusters)
    if not clusters:
        raise ValueError("No clusters found; run clustering and calculate quantiles first")
    if len(set(clusters)) != len(clusters):
        raise ValueError("Cluster labels must be unique")
    clusters = sorted(clusters)
    scaled_values = np.linspace(2, 250, len(clusters), dtype=np.float32)
    cluster_map = dict(zip(clusters, scaled_values))
    mapping_text = json.dumps(
        [{"cluster": str(cluster), "value": float(value)}
         for cluster, value in cluster_map.items()],
        separators=(",", ":"),
    )

    handler = cn._datahandler
    os.makedirs(output_directory, exist_ok=True)
    print(f"CytoNorm cluster mapping: {mapping_text}")

    if file_names is None:
        file_names = handler.metadata.all_file_names
    for file_name in file_names:
        input_path = os.path.join(handler._input_dir, file_name)
        output_path = os.path.join(output_directory, f"{prefix}_{file_name}")
        try:
            fcs = flowio.FlowData(input_path)
        except FCSParsingError:
            warnings.warn(f"Retrying FCS file with relaxed offsets: {input_path}", UserWarning)
            fcs = flowio.FlowData(input_path, ignore_offset_error=True)

        channel_names = [fcs.channels[str(i)]["PnN"]
                         for i in range(1, fcs.channel_count + 1)]
        if any(name.lower() == "cytonorm_cluster" for name in channel_names):
            raise ValueError(f"{file_name}: cytonorm_cluster channel already exists")

        original_events = np.asarray(fcs.events).reshape(-1, fcs.channel_count)
        data = handler.get_dataframe(file_name)
        batch = handler.metadata.get_batch(file_name)
        if cluster_column is None:
            normalized = cn._normalize_file(data, batch)
        else:
            labels = read_cluster_labels(input_path, cluster_column)
            unknown = set(labels.tolist()) - cluster_map.keys()
            if unknown:
                raise ValueError(f"{file_name}: unknown cluster labels: {sorted(unknown)}")
            clusterer = cn._clustering
            cn._clustering = FileClusterLabels(labels)
            try:
                normalized = cn._normalize_file(data, batch)
            finally:
                cn._clustering = clusterer
        if len(normalized) != len(original_events):
            raise ValueError(f"{file_name}: event count changed during normalization")
        if not np.array_equal(
            normalized.index.get_level_values("original_idx").to_numpy(),
            np.arange(len(original_events)),
        ):
            raise ValueError(f"{file_name}: normalized event order does not match the input")

        event_clusters = normalized.index.get_level_values("clusters")
        missing_clusters = set(event_clusters) - cluster_map.keys()
        if missing_clusters:
            raise ValueError(f"{file_name}: unknown cluster labels: {sorted(missing_clusters)}")
        cluster_values = np.array([cluster_map[label] for label in event_clusters], dtype=np.float32)

        channel_indices = handler._find_channel_indices_in_fcs(
            {name: index for index, name in enumerate(channel_names, start=1)},
            normalized.columns,
        )
        original_events[:, channel_indices] = handler._provider.inverse_transform_data(
            normalized
        ).to_numpy()
        events = np.column_stack((original_events, cluster_values))

        channel_labels = [fcs.channels[str(i)].get("PnS", "")
                          for i in range(1, fcs.channel_count + 1)]
        fcs_metadata = dict(fcs.text)
        fcs_metadata[f"p{fcs.channel_count + 1}r"] = "256"
        fcs_metadata["cytonorm_cluster_map"] = mapping_text

        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w+b", dir=output_directory, suffix=".fcs", delete=False
            ) as output:
                temporary_path = output.name
                flowio.create_fcs(
                    output,
                    events.ravel(),
                    channel_names + ["cytonorm_cluster"],
                    channel_labels + ["cytonorm_cluster"],
                    fcs_metadata,
                )
            os.replace(temporary_path, output_path)
            temporary_path = None
        finally:
            if temporary_path is not None:
                os.unlink(temporary_path)
        print(f"normalized file {file_name}")

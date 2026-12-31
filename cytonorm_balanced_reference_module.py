"""Create pooled reference FCS files with capped per-sample contributions."""

import os
import tempfile
from numbers import Integral
from urllib.parse import quote

import flowio
import numpy as np
import pandas as pd


def create_balanced_references(input_directory, metadata, random_seed=187, events_per_sample=2000):
    """Return metadata with one balanced reference FCS file per batch.

    Each sample contributes up to events_per_sample events without replacement;
    smaller samples contribute all their events. Original files are unchanged.
    Reference filenames use the metadata batch label, URL-escaped when needed.
    """
    if isinstance(events_per_sample, bool) or not isinstance(events_per_sample, Integral):
        raise ValueError("events_per_sample must be a positive integer")
    if events_per_sample <= 0:
        raise ValueError("events_per_sample must be a positive integer")
    required = {"file_name", "reference", "batch"}
    if not required.issubset(metadata.columns):
        raise ValueError(f"Metadata must contain columns {sorted(required)}")
    if metadata.empty or metadata[list(required)].isna().any().any():
        raise ValueError("Metadata must contain samples with file names, batches and references")
    if metadata["file_name"].duplicated().any():
        raise ValueError("Every sample must have a unique file name")
    if not metadata["reference"].eq("other").all():
        raise ValueError("Expected only original samples marked 'other' in metadata")

    batches = []
    expected_channels = None
    for batch, rows in metadata.groupby("batch", sort=True):
        samples = []
        batch_signature = None
        for file_name in rows["file_name"]:
            fcs = flowio.FlowData(os.path.join(input_directory, file_name), only_text=True)
            if fcs.text["datatype"] != "F":
                raise ValueError(f"{file_name}: only floating-point FCS files are supported")
            if fcs.event_count == 0:
                raise ValueError(f"{file_name}: sample contains no events")
            channels = [fcs.channels[str(i)]["PnN"] for i in range(1, fcs.channel_count + 1)]
            labels = [fcs.channels[str(i)].get("PnS", "") for i in range(1, fcs.channel_count + 1)]
            if len(set(channels)) != len(channels):
                raise ValueError(f"{file_name}: channel names must be unique")
            if expected_channels is None:
                expected_channels = channels
            elif channels != expected_channels:
                raise ValueError(f"{file_name}: channel names or order do not match other samples")
            keys = [f"p{i}{suffix}" for i in range(1, fcs.channel_count + 1)
                    for suffix in ("r", "g", "e")]
            keys += ["timestep", "spillover", "spill"]
            signature = (labels, {key: fcs.text.get(key) for key in keys})
            if batch_signature is None:
                batch_signature = signature
            elif signature != batch_signature:
                raise ValueError(f"{file_name}: channel metadata differs within batch {batch}")
            samples.append((file_name, fcs.event_count))
        batches.append((batch, samples, channels, batch_signature))

    batch_names = [quote(str(batch), safe="") for batch, _, _, _ in batches]
    if len(set(batch_names)) != len(batch_names):
        raise ValueError("Batch labels must have distinct string representations")

    reference_directory = tempfile.mkdtemp(prefix="cytonorm_balanced_refs_", dir=input_directory)
    rng = np.random.default_rng(random_seed)
    references = []
    for (batch, samples, channels, signature), batch_name in zip(batches, batch_names):
        events = []
        smaller_samples = []
        for file_name, count in samples:
            fcs = flowio.FlowData(os.path.join(input_directory, file_name))
            values = np.asarray(fcs.events).reshape(fcs.event_count, fcs.channel_count)
            if not np.isfinite(values).all():
                raise ValueError(f"{file_name}: sample contains non-finite events")
            n_sample = min(events_per_sample, count)
            events.append(values[rng.choice(fcs.event_count, n_sample, replace=False)])
            if count < events_per_sample:
                smaller_samples.append((file_name, count))

        reference_path = os.path.join(reference_directory, f"batch_{batch_name}.fcs")
        labels, signature_metadata = signature
        fcs_metadata = {key: value for key, value in signature_metadata.items() if value is not None}
        with open(reference_path, "xb") as output:
            flowio.create_fcs(output, np.concatenate(events).ravel(), channels, labels, fcs_metadata)

        row = {column: pd.NA for column in metadata.columns}
        row.update(file_name=os.path.relpath(reference_path, input_directory),
                   reference="ref", batch=batch)
        references.append(row)
        print(
            f"Batch {batch}: {len(samples)} samples, {sum(len(sample) for sample in events)} "
            f"reference events (up to {events_per_sample} per sample) -> {reference_path}"
        )
        for file_name, count in smaller_samples:
            print(f"  {file_name}: {count} events (all available)")

    return pd.concat([metadata.copy(), pd.DataFrame(references)], ignore_index=True)

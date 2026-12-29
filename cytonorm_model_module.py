"""Save a trained CytoNorm model and reuse its splines on further files."""

import os
import pickle

import pandas as pd


def save_cytonorm_model(path, cn, metadata, cluster_column, prefix, parameters):
    """Save the trained model with the settings needed to apply it later.

    metadata is the training table with the original batch labels.
    """
    handler_metadata = cn._datahandler.metadata
    # cytonormpy may renumber batch labels, so remember label -> model batch.
    batches = {
        str(label): handler_metadata.get_batch(rows["file_name"].iloc[0])
        for label, rows in metadata.groupby("batch")
    }
    bundle = {
        "model": cn,
        "batches": batches,
        "cluster_column": cluster_column,
        "prefix": prefix,
        "parameters": parameters,
    }
    with open(path, "wb") as file:
        pickle.dump(bundle, file)


def load_cytonorm_model(path):
    """Load a saved model. Pickle files can run code: only load your own models."""
    with open(path, "rb") as file:
        bundle = pickle.load(file)
    if not isinstance(bundle, dict) or "model" not in bundle or "batches" not in bundle:
        raise ValueError(f"Not a saved CytoNorm app model: {path}")
    return bundle


def prepare_new_files(bundle, input_directory, metadata):
    """Point the saved model at new files; return their names.

    metadata needs the columns file_name and batch, using the training batch labels.
    """
    if not {"file_name", "batch"}.issubset(metadata.columns):
        raise ValueError("Metadata must contain the columns file_name and batch")
    if metadata.empty or metadata[["file_name", "batch"]].isna().any().any():
        raise ValueError("Metadata must contain a file name and batch for every file")
    if metadata["file_name"].duplicated().any():
        raise ValueError("Every file name in the metadata must be unique")

    labels = metadata["batch"].astype(str)
    unknown = sorted(set(labels) - bundle["batches"].keys())
    if unknown:
        raise ValueError(
            f"Batches {unknown} are not part of the model; "
            f"known batches: {sorted(bundle['batches'])}"
        )
    file_names = metadata["file_name"].tolist()
    missing = [name for name in file_names
               if not os.path.isfile(os.path.join(input_directory, name))]
    if missing:
        raise FileNotFoundError(f"Files listed in the metadata were not found: {missing}")

    handler = bundle["model"]._datahandler
    handler._input_dir = input_directory
    handler._provider._reader._input_dir = input_directory

    # Replace the training samples so reused file names cannot pick up an old batch.
    table = handler.metadata
    references = table.metadata[table.metadata[table.reference_column] == table.reference_value]
    new_files = pd.DataFrame({
        table.sample_identifier_column: file_names,
        table.reference_column: "other",
        table.batch_column: [bundle["batches"][label] for label in labels],
    })
    table.metadata = pd.concat([references, new_files], ignore_index=True)
    table.update()
    return file_names

"""Predict populations one sample at a time and export unscaled FCS events.
Loads the first `mlp_classifier*.pkl` in `path_models`.
processes each FCS, LMD or English/German CSV in `path_inference` separately, without downsampling. 
applies the configured training transformations and channel preparation only for prediction. 
Spillover compensation is applied when a matrix is present unless `train_uncomp` is true. 
Each `mapped_<input name>.fcs` contains all original channels (compensated when applicable) 
and an unscaled `population` channel; the output CSV contains event counts per sample 
and predicted population. The FCS writer stores event values as float32. 
When compensation is skipped, the spillover matrix is retained. 
Select the YAML configuration file via `CONFIG_PATH` in the script."""

import os
from datetime import datetime

import flowio
import numpy as np
import pandas as pd
import yaml
from flagx.gating import MLPClassifier
from flagx.io import FlowDataManager

from channel_harmonize_module import prepare_channels
from check_input import csv_format
from import_lmd_stubb import add_pns_to_fcs30
from spillover_module import serialize_spillover


CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config_Sysmex.yml')
# Required YAML entries: path_inference, save_path_inference, path_models,
# val_range, trainchannels.
# Preprocessing: trafo_arcsinh and either arcsinh_div (if true) or
# channel_name_to_cutoff (if false or omitted), matching model training.
# Optional: train_uncomp (default false), delete_channels, harmonize_channels
# (default false; requires all_channels if true), multiply_FSSS (default false;
# requires upscale_val with FSsub, FSmult, SSsub and SSmult if true).


def load_model(model_path):
    """Load the alphabetically first matching MLP classifier."""
    models = sorted(
        name for name in os.listdir(model_path)
        if name.lower().startswith('mlp_classifier') and name.lower().endswith('.pkl')
    )
    if not models:
        raise FileNotFoundError(f'No MLP classifier found in {model_path}')
    print(f'Loading model: {models[0]}')
    return MLPClassifier.load(filename=models[0], filepath=model_path)


def load_sample(input_path, filename):
    """Load one FCS, LMD or CSV sample into a data manager."""
    extension = os.path.splitext(filename)[1].lower()
    # LMD files need channel annotations transferred from their FCS 2.0 section.
    if extension == '.lmd':
        manager = add_pns_to_fcs30(data_path=input_path, lmd_fns=[filename], verbosity=1)
    else:
        manager = FlowDataManager(
            data_file_names=[filename], data_file_type=extension[1:],
            data_file_path=input_path, verbosity=1,
        )
        options = {'read_csv_kwargs': csv_format(os.path.join(input_path, filename))} if extension == '.csv' else {}
        manager.load_data_files_to_anndata(**options)
    if len(manager.anndata_list_) != 1:
        raise ValueError(f'{filename}: could not load exactly one sample')
    return manager


def write_mapped_fcs(path, adata, labels, val_range, spill):
    """Export the event matrix with an unscaled population channel."""
    names = list(adata.var_names)
    if not adata.var_names.is_unique or 'population' in names:
        raise ValueError('Input channels must be unique and must not contain population')
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != adata.n_obs:
        raise ValueError('Classifier must return one population label per event')
    try:
        numeric_labels = labels.astype(np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError('Population labels must be numeric') from error
    # The FCS writer uses float32, so reject labels that would change on export.
    if (not np.isfinite(numeric_labels).all()
            or not np.array_equal(numeric_labels, numeric_labels.astype(np.float32).astype(np.float64))):
        raise ValueError('Population labels must be exactly representable as FCS float32 values')

    names.append('population')
    events = np.column_stack((adata.X, numeric_labels))
    metadata = {f'P{i}R': str(val_range[1]) for i in range(1, len(names) + 1)}
    metadata[f'P{len(names)}R'] = str(max(val_range[1], int(numeric_labels.max()) + 1))
    # Preserve the matrix only when the exported events remain uncompensated.
    if spill is not None:
        if list(spill.index) != list(spill.columns) or not set(spill.columns).issubset(names):
            raise ValueError('Spillover matrix channels do not match output channels')
        metadata['SPILLOVER'] = serialize_spillover(spill)
    with open(path, 'wb') as output:
        flowio.create_fcs(output, events.ravel().tolist(), names, names, metadata)


def run_inference(config):
    """Predict and export each sample, then write per-population counts."""
    input_path = config['path_inference']
    output_path = config['save_path_inference']
    val_range = config['val_range']
    if len(val_range) != 2 or val_range[1] <= 0:
        raise ValueError('val_range must contain a positive upper bound')
    filenames = sorted(
        name for name in os.listdir(input_path)
        if name.lower().endswith(('.fcs', '.lmd', '.csv'))
        and os.path.isfile(os.path.join(input_path, name))
    )
    if not filenames:
        raise FileNotFoundError(f'No FCS, LMD or CSV files found in {input_path}')
    # Prevent collisions between inputs with the same stem or with output paths.
    output_names = ['mapped_' + os.path.splitext(name)[0] + '.fcs' for name in filenames]
    if len(set(output_names)) != len(output_names):
        raise ValueError('Input filenames would produce duplicate mapped FCS filenames')
    input_files = {os.path.realpath(os.path.join(input_path, name)) for name in filenames}
    if any(os.path.realpath(os.path.join(output_path, name)) in input_files for name in output_names):
        raise ValueError('Mapped output would overwrite an input file')

    model = load_model(config['path_models'])
    os.makedirs(output_path, exist_ok=True)
    counts = []
    for filename, output_name in zip(filenames, output_names):
        print(f'Processing {filename}')
        manager = load_sample(input_path, filename)
        adata = manager.anndata_list_[0]
        if adata.n_obs == 0:
            raise ValueError(f'{filename}: input contains no events')
        # Compensate only when a matrix exists and the model expects compensated data.
        spill = adata.uns.get('meta', {}).get('spill')
        if spill is not None and not config.get('train_uncomp', False):
            manager.sample_wise_compensation()
            status = manager.compensation_log_.iloc[0]['logs']
            if status != 'compensation applied successfully':
                raise ValueError(f'{filename}: spillover compensation failed: {status}')
            spill = None

        # Channel preparation and transformation are only for the classifier.
        manager.anndata_list_ = prepare_channels(
            [adata], config.get('delete_channels'), config.get('harmonize_channels'),
            config.get('all_channels'),
        )
        if config.get('trafo_arcsinh'):
            manager.sample_wise_preprocessing(flavour='arcsinh', cofactor=config['arcsinh_div'])
        else:
            manager.sample_wise_preprocessing(
                flavour='log10_w_custom_cutoffs', cutoffs=config['channel_name_to_cutoff']
            )
        prediction_data = manager.anndata_list_[0]
        # Match optional scatter-channel scaling used during training.
        if config.get('multiply_FSSS'):
            factors = dict(config['upscale_val'])
            for channel, prefix in [('FS INT', 'FS'), ('SS INT', 'SS')]:
                if channel in prediction_data.var_names:
                    index = prediction_data.var_names.get_loc(channel)
                    prediction_data.X[:, index] = (
                        prediction_data.X[:, index] - factors[prefix + 'sub']
                    ) * factors[prefix + 'mult']
        # Predict from transformed training channels; export the untransformed events.
        labels = model.predict(prediction_data[:, config['trainchannels']].X)
        write_mapped_fcs(os.path.join(output_path, output_name), adata, labels, val_range, spill)
        population_counts = pd.Series(np.asarray(labels)).value_counts().to_dict()
        counts.append({'sample': filename, **{f'mlp_{label}': count for label, count in population_counts.items()}})

    # Include zero counts for populations absent from a sample and sort labels numerically.
    results = pd.DataFrame(counts).fillna(0)
    count_columns = sorted(
        (column for column in results.columns if column != 'sample'),
        key=lambda column: float(column[len('mlp_'):]),
    )
    results[count_columns] = results[count_columns].astype(int)
    results = results[['sample', *count_columns]]
    results_path = os.path.join(output_path, f'pop_counts_{datetime.now():%Y-%m-%d_%H-%M}.csv')
    results.to_csv(results_path, sep=';', decimal=',', index=False)
    print(f'Population counts saved to {results_path}')


def main():
    """Read the selected YAML configuration and start inference."""
    with open(CONFIG_PATH, encoding='utf-8') as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f'{CONFIG_PATH}: expected a YAML mapping')
    run_inference(config)


if __name__ == '__main__':
    main()

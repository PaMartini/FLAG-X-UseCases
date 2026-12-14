# FlowSOM training and FCS writing script for test purposes
# has to run in separate environment flowsom-test
# flag-x package not available in this environment

import os
from datetime import datetime

import anndata as ad
import flowio
import flowsom
import numpy as np
import pandas as pd
import yaml

from check_input import csv_format
from pop_mapping_module import natural_sort_key


FLOW_SOM_CLUSTER_CHANNEL = 'FlowSOM_clusters'
FLOW_SOM_METACLUSTER_CHANNEL = 'FlowSOM_metaclusters'


def load_training_csvs(training_path, delete_channels, harmonize_channels, all_channels, size_per_sample):
    training_files = sorted(
        (
            filename for filename in os.listdir(training_path)
            if filename.lower().endswith('.csv')
            and os.path.isfile(os.path.join(training_path, filename))
        ),
        key=natural_sort_key,
    )
    if not training_files:
        raise FileNotFoundError(f'No training CSV files found in {training_path}')
    if size_per_sample is not None and size_per_sample < 1:
        raise ValueError('size_per_sample must be a positive integer')
    if harmonize_channels:
        if not isinstance(all_channels, list) or not all_channels:
            raise ValueError('all_channels must be a non-empty list when harmonize_channels is enabled')
        if len(set(all_channels)) != len(all_channels):
            raise ValueError('all_channels must contain unique channel names')

    excluded_channels = set(delete_channels or []) | {
        FLOW_SOM_CLUSTER_CHANNEL,
        FLOW_SOM_METACLUSTER_CHANNEL,
    }
    data_frames = []
    channel_names = None

    for filename in training_files:
        file_path = os.path.join(training_path, filename)
        frame = pd.read_csv(file_path, **csv_format(file_path))
        if len(frame) == 0:
            raise ValueError(f'Training CSV file is empty: {filename}')

        retained_channels = [name for name in frame.columns if name not in excluded_channels]
        frame = frame.loc[:, retained_channels].copy()
        if len(frame.columns) == 0:
            raise ValueError(f'{filename}: no channels remain after deleting configured channels')
        if harmonize_channels:
            if len(frame.columns) != len(all_channels):
                raise ValueError(
                    f'{filename} has {len(frame.columns)} channels after deletion, '
                    f'but all_channels contains {len(all_channels)} names'
                )
            frame.columns = all_channels
        elif channel_names is not None and list(frame.columns) != channel_names:
            raise ValueError(
                f'Channel names or order in {filename} do not match the first training CSV'
            )

        if 'sample_id' in frame.columns:
            raise ValueError(f'{filename}: sample_id is reserved for identifying input files')
        if channel_names is None:
            channel_names = list(frame.columns)
            if len(set(channel_names)) != len(channel_names):
                raise ValueError(f'{filename}: channel names must be unique')

        frame = frame.apply(pd.to_numeric, errors='raise')
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError(f'{filename}: channel values must all be finite')

        if size_per_sample is not None and len(frame) > size_per_sample:
            selected = np.sort(np.random.choice(len(frame), size=size_per_sample, replace=False))
            frame = frame.iloc[selected]
        data_frames.append(frame.reset_index(drop=True))

    return training_files, data_frames, channel_names


def write_fcs(data, channel_names, path, val_range):
    if len(set(channel_names)) != len(channel_names):
        raise ValueError('FCS channel names must be unique')

    metadata = {f'P{index}R': str(val_range[1]) for index in range(1, len(channel_names) + 1)}
    for channel in (FLOW_SOM_CLUSTER_CHANNEL, FLOW_SOM_METACLUSTER_CHANNEL, 'sample_id'):
        index = channel_names.index(channel) + 1
        metadata[f'P{index}R'] = str(max(1, int(np.max(data[:, index - 1])) + 1))

    with open(path, 'wb') as output:
        flowio.create_fcs(output, data.ravel().tolist(), channel_names, channel_names, metadata)


def main():
    started_at = datetime.now()
    timestamp = started_at.strftime('%Y-%m-%d_%Hh%M')
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config_Imstat.yml')
    with open(config_path, 'r', encoding='utf-8') as config_file:
        config = yaml.safe_load(config_file) or {}

    training_path = config['path_unsup_training']
    save_path = config['save_path_unsup_training']
    trainchannels = config['trainchannels']
    som_dimensions = tuple(config['SOM_dim'])
    som_epochs = config['SOM_epochs']
    size_per_sample = config.get('size_per_sample')
    arcsinh_cofactor = config['arcsinh_div']
    val_range = tuple(config['val_range'])

    if len(som_dimensions) != 2 or any(dimension < 1 for dimension in som_dimensions):
        raise ValueError('SOM_dim must contain two positive dimensions')
    if som_epochs < 1:
        raise ValueError('SOM_epochs must be positive')
    if arcsinh_cofactor <= 0:
        raise ValueError('arcsinh_div must be positive')
    if len(val_range) != 2 or val_range[1] <= val_range[0]:
        raise ValueError('val_range must contain an increasing minimum and maximum')

    training_files, data_frames, channel_names = load_training_csvs(
        training_path=training_path,
        delete_channels=config.get('delete_channels'),
        harmonize_channels=config.get('harmonize_channels', False),
        all_channels=config.get('all_channels'),
        size_per_sample=size_per_sample,
    )
    missing_channels = [channel for channel in trainchannels if channel not in channel_names]
    if missing_channels:
        raise KeyError(f'Training channels are missing from the CSV files: {missing_channels}')
    if any(name in channel_names for name in (FLOW_SOM_CLUSTER_CHANNEL, FLOW_SOM_METACLUSTER_CHANNEL)):
        raise ValueError('Input CSV contains a reserved FlowSOM output channel')

    raw_data = np.concatenate([frame.to_numpy(dtype=np.float64) for frame in data_frames], axis=0)
    transformed_data = np.arcsinh(raw_data / arcsinh_cofactor)
    adata = ad.AnnData(X=transformed_data, var=pd.DataFrame(index=channel_names))

    print('Training FlowSOM...')
    result = flowsom.flowsom_clustering(
        adata,
        cols_to_use=trainchannels,
        n_clusters=20,
        xdim=som_dimensions[0],
        ydim=som_dimensions[1],
        rlen=som_epochs,
    )
    cluster_columns = [FLOW_SOM_CLUSTER_CHANNEL, FLOW_SOM_METACLUSTER_CHANNEL]
    for column in cluster_columns:
        if column not in result.obs:
            raise KeyError(f'FlowSOM result is missing expected output: {column}')
        if len(result.obs[column]) != len(raw_data):
            raise ValueError(f'FlowSOM output {column} does not match the input event count')

    event_counts = [len(frame) for frame in data_frames]
    sample_ids = np.repeat(np.arange(1, len(data_frames) + 1), event_counts)
    exported_data = np.column_stack(
        [
            raw_data,
            result.obs[FLOW_SOM_CLUSTER_CHANNEL].to_numpy(),
            result.obs[FLOW_SOM_METACLUSTER_CHANNEL].to_numpy(),
            sample_ids,
        ]
    )
    export_channels = channel_names + cluster_columns + ['sample_id']

    os.makedirs(save_path, exist_ok=True)
    fcs_path = os.path.join(save_path, f'train_flowsom_{timestamp}.fcs')
    write_fcs(exported_data, export_channels, fcs_path, val_range)
    print(f'FlowSOM FCS export saved to {fcs_path} ({len(raw_data)} events from {len(training_files)} CSV files)')


if __name__ == '__main__':
    main()

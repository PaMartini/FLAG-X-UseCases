# SOM training (unsupervised) for samples without population annotation. Fast tSNE and automated clustering (PARC) added. 
# shuffle version of the training data used for model fitting. Dimensionality reductions and FCS export based on unshuffled data
# read FCS, LMD or csv files, perform training, dim reduction, export compensated FCS and save SOM model (optional)
# Before use, check number and names of channels is consistent across samples (use separate script)
# if channels like sample_idx or population1 (from manual sampling) are included in the FCS or csv data 
  # they need to be scaled for export (if so, add to 'scale_columns')
# Sample_id channel is added by script to tag the different files
# config parameters drawn from yaml files, select and configure suitable file 
# works with FCS, LMD and CSV files (English or German CSV format)
# differences in channel names across files are now handled by the channel_harmonize_module (optional)
# optional use of Flow-SOM like metaclustering of SOM nodes into predefined number of clusters
# optional training with uncompensated data, spillover matrix is then exported with fcs
# optional import of csv table containing previouspopulation assignments
# tested and running 2026-11-30

import os
import yaml
import numpy as np
import pandas as pd
from datetime import datetime

print('loading packages and paths...')
timestart = datetime.now()
date_time_str = timestart.strftime("%Y-%m-%d_%Hh%M")

# import pickle
import flowio
from flagx.io import FlowDataManager
from channel_harmonize_module import prepare_channels
from spillover_module import (
    remap_spillover_channels, serialize_spillover, spillover_values_match,
    write_spillover_comparison,
)
from check_input import csv_format
from import_lmd_stubb import add_pns_to_fcs30
from pop_mapping_module import load_population_assignments, natural_sort_key
from flagx.gating import SOMClassifier
# from flagx.dimred import UMAP
from openTSNE import TSNE

# --- select YAML file! ---

# selected Parameters for the workflow are drawn from YAML files
config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config_Sysmex.yml')
with open(config_path, 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f) or {}
save_path = config.get('save_path_unsup_training')
map_path = config.get('path_models')
map_populations = config.get('map_populations')
train_path = config.get('path_unsup_training')
delete_channels = config.get('delete_channels')
harmonize_channels = config.get('harmonize_channels')
all_channels = config.get('all_channels')
trainchannels = config.get('trainchannels')
size_per_sample = config.get('size_per_sample')  # Maximum number of events per sample to be used for model training
SOM_dim = tuple(config.get('SOM_dim'))  # Dimensions of the SOM grid. 10x10 for fast testing, 25x25 to 30x30 for better resolution
SOM_epochs = config.get('SOM_epochs')  # Number of epochs for SOM training. default 100 for smaller grids, up to 1000
val_range_list = config.get('val_range') 
val_range = tuple(val_range_list)  
train_uncomp = config.get('train_uncomp')
trafo_arcsinh = config.get('trafo_arcsinh')
arcsinh_div = config.get('arcsinh_div')
channel_name_to_cutoff = config.get('channel_name_to_cutoff')
multiply_FSSS = config.get('multiply_FSSS')
if multiply_FSSS:
    upscale_val_list = config.get('upscale_val') # only applied if multiply_FSSS is True
    upscale_val = dict(upscale_val_list)
add_noise = config.get('add_noise')
if add_noise:
    noise_std = config.get('noise_std')  # standard deviation of the Gaussian noise added to the transformed training data if add_noise is true
calcTSNE = config.get('calcTSNE')
calcPARC = config.get('calcPARC')
calcFlowSOM_meta = config.get('calcFlowSOM_meta')
FlowSOM_meta_clusters = config.get('FlowSOM_meta_clusters')

if calcFlowSOM_meta and np.prod(SOM_dim) < 20:
    raise ValueError('calcFlowSOM_meta requires at least 20 SOM nodes')


# --- Write FCS with optional spillover matrix (similar to preprocess_fcs.py)
def write_fcs_with_spillover(data, channel_names, path, val_range, spill=None):
    """Write FCS file with optional spillover matrix using flowio."""
    names = list(channel_names)
    
    if len(set(names)) != len(names):
        raise ValueError('Input channel names must be unique')
    
    metadata = {f'P{i}R': str(val_range[1]) for i in range(1, len(names) + 1)}
    # Set proper range for event_nr and sample_id if present
    if 'event_nr' in names:
        idx = names.index('event_nr') + 1
        metadata[f'P{idx}R'] = str(int(data[:, names.index('event_nr')].max()) + 1)
    if 'sample_id' in names:
        idx = names.index('sample_id') + 1
        metadata[f'P{idx}R'] = str(int(data[:, names.index('sample_id')].max()) + 1)
    
    if spill is not None:
        # Ensure spill is a pandas DataFrame
        if not hasattr(spill, 'columns') or not hasattr(spill, 'index'):
            print(f'Warning: Spillover matrix is not a DataFrame (type: {type(spill)}), skipping spillover in export')
            spill = None
        else:
            spill_names = list(spill.columns)
            # Only include spillover channels that are in the export (excluding event_nr and sample_id)
            export_names_set = set(n for n in names if n not in ['event_nr', 'sample_id'])
            export_spill_names = [n for n in spill_names if n in export_names_set]
            
            if export_spill_names:
                # Subset spillover matrix to only include exported channels
                spill = spill.loc[export_spill_names, export_spill_names]
                spill_names = list(spill.columns)
                # Use lowercase 'spillover' as that's what flowio normalizes to
                metadata['spillover'] = serialize_spillover(spill)
            else:
                print(f'Warning: No spillover matrix channels match export channels, skipping spillover')
                spill = None
    
    with open(path, 'wb') as output:
        flowio.create_fcs(output, data.ravel().tolist(), names, names, metadata)

# --- validate function: configured channel names must be present in each loaded input file
def validate_training_channels(adata_list, configured_channels):
    if not adata_list:
        raise ValueError('No AnnData objects were loaded from the input files.')

    for channel in configured_channels:
        available_channels = list(adata_list[0].var_names)
        if channel not in available_channels:
            raise KeyError(
                f"Training channel '{channel}' could not be found. "
                f"Available channels: {available_channels}"
            )

    for adata in adata_list:
        for channel in configured_channels:
            if channel not in adata.var_names:
                raise KeyError(
                    f"Channel '{channel}' is missing from one of the input files. "
                    f"Available channels: {list(adata.var_names)}"
                )

    return list(configured_channels)

# --- Define path where results are saved to
save_path_data_handling = os.path.join(save_path, 'data_handling')
os.makedirs(save_path_data_handling, exist_ok=True)

# --- Specify where training data is saved and specify the corresponding filenames
# Define path to training data
training_data_path = train_path

# Get list of flow cytometry files in the data directory (.fcs, .lmd or .csv; do not mix file types)
training_files = sorted(
    (
        fn for fn in os.listdir(training_data_path)
        if fn.lower().endswith(('.fcs', '.lmd', '.csv'))
    ),
    key=natural_sort_key,
)

if not training_files:
    raise FileNotFoundError(f'No training files found in {training_data_path}')

if map_populations:
    population_file, population_assignments = load_population_assignments(map_path)

# --- Data loading and processing
is_lmd = all(fn.lower().endswith('.lmd') for fn in training_files)
if not is_lmd and any(fn.lower().endswith('.lmd') for fn in training_files):
    raise ValueError('LMD files cannot be mixed with other file types in the training directory')

print ('loading data...')
if is_lmd:
    # Loads FCS3.0 part of LMD files and transfers PnS annotations from the FCS2.0 part
    fdm = add_pns_to_fcs30(
        data_path=training_data_path,
        lmd_fns=training_files,
        verbosity=1,
        save_path=save_path_data_handling,
    )
else:
    # Initialize the data manager
    fdm = FlowDataManager(
        data_file_names=training_files,
        data_file_type=None,  # Is inferred from the filename ending of the 1st file in the 'training_files' list
        data_file_path=training_data_path,
        save_path=save_path_data_handling,
        verbosity=1
        )
    # Data samples are stored in a list of AnnData objects (FlowDataManager.anndata_list_).
    # see: https://anndata.readthedocs.io/en/stable/
    if all(fn.lower().endswith('.csv') for fn in training_files):
        fdm.anndata_list_ = []
        fdm.invalid_files_ = []
        for fn in training_files:
            sample_fdm = FlowDataManager(
                data_file_names=[fn],
                data_file_type='csv',
                data_file_path=training_data_path,
                save_path=save_path_data_handling,
                verbosity=1,
            )
            sample_fdm.load_data_files_to_anndata(
                read_csv_kwargs=csv_format(os.path.join(training_data_path, fn))
            )
            if sample_fdm.invalid_files_:
                raise ValueError(f'Could not load training CSV file: {fn}')
            fdm.anndata_list_.extend(sample_fdm.anndata_list_)
    else:
        fdm.load_data_files_to_anndata()

# FLAGX parses FCS and LMD spillover metadata into a labeled DataFrame.
spillovers = [
    adata.uns.get('meta', {}).get('spill') for adata in fdm.anndata_list_
]
first_spill = spillovers[0]
different_samples = [
    (adata.uns['filename'], matrix)
    for adata, matrix in zip(fdm.anndata_list_[1:], spillovers[1:])
    if not spillover_values_match(first_spill, matrix)
]
if different_samples:
    first_file = fdm.anndata_list_[0].uns['filename']
    print(f'spillover compensation in file {[name for name, _ in different_samples]} different from file {first_file}')
    csv_path = os.path.join(save_path_data_handling, f'spillover_matrix_comparison_{date_time_str}.csv')
    write_spillover_comparison(csv_path, (first_file, first_spill), different_samples)
    print(f'spillover matrix comparison saved to: {csv_path}')

# --- Apply spillover compensation if the FCS files contain a spillover matrix
# Skip compensation if train_uncomp is True
if not train_uncomp:
    print('applying spillover compensation...')
    try:
        fdm.sample_wise_compensation()
        if fdm.compensation_log_ is not None:
            print(fdm.compensation_log_.to_string(index=False))
    except Exception as e:
        print(f'compensation step failed for one or more files: {e}')
else:
    print('skipping spillover compensation (train_uncomp = True)')
    empty_spill_files = [
        adata.uns['filename']
        for adata, matrix in zip(fdm.anndata_list_, spillovers)
        if matrix is not None and np.all(matrix.to_numpy() == 0)
    ]
    for filename in empty_spill_files:
        print(f'{filename}: spillover matrix empty, probably compensated data')
    has_spillover_matrix = any(
        matrix is not None and np.any(matrix.to_numpy() != 0) for matrix in spillovers
    )
    if first_spill is not None and np.any(first_spill.to_numpy() != 0):
        print('spillover matrix from first file found and will be included in export')
    elif first_spill is None:
        print(f"{fdm.anndata_list_[0].uns['filename']}: no spillover matrix available, data probably already compensated")

original_channels_by_file = {
    adata.uns['filename']: list(adata.var_names) for adata in fdm.anndata_list_
}

# Keep the original channels available for compensation before selecting and renaming them.
fdm.anndata_list_ = prepare_channels(
    fdm.anndata_list_, delete_channels, harmonize_channels, all_channels
)

if calcFlowSOM_meta:
    for adata in fdm.anndata_list_:
        if 'FlowSOM_meta' in adata.var_names:
            raise ValueError(
                f"{adata.uns['filename']}: FlowSOM_meta already exists; "
                "add it to delete_channels before calculating metaclusters"
            )

if map_populations:
    for adata in fdm.anndata_list_:
        if 'event_nr' not in adata.var_names:
            raise ValueError(f"{adata.uns['filename']}: event_nr is required for population mapping")
        if 'pop_old' in adata.var_names:
            raise ValueError(f"{adata.uns['filename']}: pop_old already exists; cannot map populations")

# Keep the first sample's spillover channel names aligned with the exported data.
spillover_matrix_for_export = None
if train_uncomp and first_spill is not None and np.any(first_spill.to_numpy() != 0):
    original_names = original_channels_by_file[fdm.anndata_list_[0].uns['filename']]
    spillover_matrix_for_export = remap_spillover_channels(
        first_spill, original_names, fdm.anndata_list_[0].var_names, delete_channels
    )

# --- Check the number of events per sample
# Create a dataframe with the columns sample and n_events, this df is an attribute of the FDM instance
# and can be accessed via FDM.sample_sizes_. The df is stored as a global variable 'sample_sizes_df'.
fdm.check_sample_sizes()
sample_sizes_df = fdm.sample_sizes_

# --- Apply preprocessing transformation to each sample
# store non-transformed data in a separate layer of the AnnData object that we call 'no_trafo'.
if trafo_arcsinh:
    preprocessing_kwargs = {'cofactor': arcsinh_div}
    fdm.sample_wise_preprocessing(flavour='arcsinh', save_raw_to_layer='no_trafo', **preprocessing_kwargs)
else:
    preprocessing_kwargs = {'cutoffs': channel_name_to_cutoff}
    fdm.sample_wise_preprocessing(
        flavour='log10_w_custom_cutoffs', save_raw_to_layer='no_trafo', **preprocessing_kwargs
        )

# Optional: 'FS INT' and 'SS INT' will be scaled up (makes only sense if the trafo is set to log, not arcsinh)     
if multiply_FSSS:
    for adata in fdm.anndata_list_:
        if 'FS INT' in adata.var_names:
            adata.X[:, adata.var_names.get_loc('FS INT')] = (adata[:, 'FS INT'].X.ravel() - upscale_val['FSsub']) * upscale_val['FSmult']
        if 'SS INT' in adata.var_names:
            adata.X[:, adata.var_names.get_loc('SS INT')] = (adata[:, 'SS INT'].X.ravel() - upscale_val['SSsub']) * upscale_val['SSmult']    

# --- Downsample each sample to a target number of events
fdm.sample_wise_downsampling(data_set='all', target_num_events=size_per_sample)

# --- Extract concatenated data matrix for model training
# Define channels to be used for model training
channels = validate_training_channels(fdm.anndata_list_, trainchannels)

# Extract the processed data matrices from the AnnData objects
data_matrices = [adata[:, channels].X for adata in fdm.anndata_list_]
# Get number of events per test sample and compute indices at which samples start in the concatenated data matrix
num_events = [x.shape[0] for x in data_matrices]
starting_indices = np.cumsum([0, ] + num_events)
# Concatenate
x_train = np.concatenate(data_matrices, axis=0)
# Optional: add Gaussian noise to the transformed training data only; exported data stays unchanged.
if add_noise:
    x_train = x_train + np.random.default_rng().normal(0.0, noise_std, size=x_train.shape)
# df_x_train = pd.DataFrame(x_train, columns=channels)
# df_x_train.to_csv(os.path.join(save_path, f'x_train_{date_time_str}.csv'), index=False, decimal=',', sep=';')

# Generate shuffle version of the training data
idx_shuffle = np.random.permutation(x_train.shape[0])
x_train_shuffled = x_train[idx_shuffle, :].copy()

time_b = datetime.now()
timeload = time_b - timestart

# --- SOM training
print('training SOM model...')
# Instantiate the SOMClassifier, set hyperparameters
som_clf = SOMClassifier(
    som_topology='planar',
    som_grid_type='rectangular',
    som_dimensions=SOM_dim,
    neighborhood='gaussian',
    gaussian_neighborhood_sigma=0.1,
    initialization='pca',
    n_epochs=SOM_epochs,
    radius_0=-0.25,
    radius_n=0.1,
    radius_cooling='exponential',
    learning_rate_0=0.1,
    learning_rate_n=0.001,
    learning_rate_decay='exponential',
    unlabeled_label=-999,
    verbosity=1
)

# Model fitting. Since no labels are available only the SOM component is trained in an unsupervised fashion.
# Still, a dummy label vector must be passed containing the label chosen to indicate unlabeled events
y_dummy = np.ones(x_train.shape[0]) * -999

# Paul: Use shuffled training data for model fitting
som_clf.fit(X=x_train_shuffled, y=y_dummy)

# Save the trained model (optional)
# som_clf.save(filename='som_classifier.pkl', filepath=save_path)

# Paul: For in computing dimensionality reductions use unshuffled data for clean data export
_, x_som, som_unit_ids, _ = som_clf.transform(x_train)

time_c = datetime.now()
timesom = time_c - time_b

# --- FlowSOM-style metaclustering (optional)
if calcFlowSOM_meta:
    from sklearn.cluster import AgglomerativeClustering

    print('computing FlowSOM-style metaclustering...')
    som_codes = som_clf.som_.codebook.reshape(-1, x_train.shape[1])
    node_labels = AgglomerativeClustering(n_clusters=FlowSOM_meta_clusters, linkage='average').fit_predict(som_codes)
    flowsom_meta_labels = node_labels[som_unit_ids - 1]

# --- t-SNE (optional)
if calcTSNE:
    print ('computing t-SNE...')
    tsne_model = TSNE(n_components=2, n_jobs=-1, exaggeration=1.2, perplexity=30, verbose=True)
    x_tsne = tsne_model.fit(x_train)
    # pickle.dump(x_tsne, open(os.path.join(save_path, 'tsne_embedding.pkl'), 'wb')) # if re-mapping is planned
time_d = datetime.now()
timeSNE = time_d - time_c

# --- PARC clustering (optional)
parc_labels = np.empty(0, dtype=int)
if calcPARC:
    import parc

    print('computing PARC clustering...')
    Parc1 = parc.PARC(x_train, jac_std_global=0.15)
    Parc1.run_PARC() # run the clustering
    parc_labels = Parc1.labels

# Change back into sample-wise format (input format required by export function)
x_soms_1 = [x_som[starting_indices[i]: starting_indices[i + 1], 0] for i in range(len(num_events))]
x_soms_2 = [x_som[starting_indices[i]: starting_indices[i + 1], 1] for i in range(len(num_events))]
if calcTSNE:
    x_tsnes_1 = [x_tsne[starting_indices[i]: starting_indices[i + 1], 0] for i in range(len(num_events))]
    x_tsnes_2 = [x_tsne[starting_indices[i]: starting_indices[i + 1], 1] for i in range(len(num_events))]

# Export to FCS
add_columns = [x_soms_1, x_soms_2]
add_columns_names = ['SOM_1', 'SOM_2']
scale_columns = ['SOM_1', 'SOM_2']
if calcTSNE:
    add_columns.extend([x_tsnes_1, x_tsnes_2])
    add_columns_names.extend(['TSNE_1', 'TSNE_2'])
    scale_columns.extend(['TSNE_1', 'TSNE_2'])
if calcPARC:
    add_columns.append([
        parc_labels[starting_indices[i]: starting_indices[i + 1]] for i in range(len(num_events))
    ])
    add_columns_names.append('PARC_labels')
    scale_columns.append('PARC_labels')
if calcFlowSOM_meta:
    add_columns.append([
        flowsom_meta_labels[starting_indices[i]: starting_indices[i + 1]] for i in range(len(num_events))
    ])
    add_columns_names.append('FlowSOM_meta')
    scale_columns.append('FlowSOM_meta')

if all('population' in adata.var_names for adata in fdm.anndata_list_):
    scale_columns.append('population')

if all('category' in adata.var_names for adata in fdm.anndata_list_):
    scale_columns.append('category')

if all('machine' in adata.var_names for adata in fdm.anndata_list_):
    scale_columns.append('machine')

if all('cytonorm_cluster' in adata.var_names for adata in fdm.anndata_list_):
    scale_columns.append('cytonorm_cluster')

# Get all available channels for export (not just training channels)
# This includes all original channels (event_nr comes from input files)
export_all_channels = list(fdm.anndata_list_[0].var_names)

# Prepare data for FCS export (concatenated from all samples)
# Use non-transformed data from 'no_trafo' layer
x_export = np.concatenate([adata[:, export_all_channels].layers['no_trafo'] for adata in fdm.anndata_list_], axis=0)

# Add extra columns (SOM, tSNE, PARC, etc.)
for add_col in add_columns:
    concat_col = np.concatenate(add_col, axis=0)
    x_export = np.column_stack((x_export, concat_col))

# Combine channel names
export_channels = list(export_all_channels) + add_columns_names

# Add sample_id column for tracking (event_nr is already in the input files)
x_export_df = pd.DataFrame(x_export, columns=export_channels)
x_export_df['sample_id'] = np.repeat(np.arange(1, len(num_events) + 1), num_events)
scale_columns.append('sample_id')

if map_populations:
    event_keys = pd.MultiIndex.from_arrays(
        [x_export_df['sample_id'], x_export_df['event_nr']],
        names=['sample_idx', 'event_nr'],
    )
    mapped_populations = population_assignments.reindex(event_keys)
    unmatched_populations = mapped_populations.isna().to_numpy()
    unmatched_count = int(unmatched_populations.sum())
    if unmatched_count:
        print(f'Warning: {unmatched_count} exported events have no population assignment; pop_old set to 0')
    x_export_df['pop_old'] = mapped_populations.fillna(0).to_numpy()
    scale_columns.append('pop_old')

# Scale columns if needed
for scale_col in scale_columns:
    if scale_col in x_export_df.columns:
        # Scale to 5%-95% of the upper value range
        x_export_df[scale_col] = np.interp(
            x_export_df[scale_col],
            (x_export_df[scale_col].min(), x_export_df[scale_col].max()),
            (val_range[1] * 0.05, val_range[1] * 0.95)
        )

if map_populations:
    x_export_df.loc[unmatched_populations, 'pop_old'] = 0

x_export = x_export_df.values
export_channels = list(x_export_df.columns)

# Export the training samples in one concatenated file
fcs_export_path = os.path.join(save_path, f'train_unsup_{date_time_str}.fcs')
write_fcs_with_spillover(x_export, export_channels, fcs_export_path, val_range, spill=spillover_matrix_for_export)

timetotal = datetime.now()-timestart
with open(os.path.join(save_path, f'fcs_unsup_training_{date_time_str}.txt'), 'a') as f:
    f.write(f'"training_files and cell numbers" {date_time_str} \n')
    sample_sizes_by_sample = sample_sizes_df.set_index('sample')['n_events']
    original_channel_names = {
        channel for channels in original_channels_by_file.values() for channel in channels
    }
    deleted_columns = list(dict.fromkeys(
        name for name in (delete_channels or []) if name in original_channel_names
    ))
    for sample_index, filename in enumerate(training_files, start=1):
        if filename in sample_sizes_by_sample.index:
            f.write(
                f'"sample": {sample_index}, '
                f'"raw_events": {int(sample_sizes_by_sample[filename])}, '
                f'"file": "{filename}", \n'
            )
            original_channels = original_channels_by_file[filename]
            if harmonize_channels:
                f.write(f'"original channels": {original_channels}\n')
    f.write(f'"deleted_channels": {deleted_columns if deleted_columns else "none"}\n')
    if harmonize_channels:
        f.write(f'"harmonized channels": {all_channels}\n')
    f.write(f'"large samples downsampled to": {size_per_sample}\n')
    f.write(f'"training channels": {trainchannels}\n')
    f.write(f'"noise added to transformed training data": {bool(add_noise)}'
            f'{f" (Gaussian, std {noise_std})" if add_noise else ""}\n')
    f.write(f'"training with uncompensated data": {train_uncomp}\n')
    f.write(f'"map populations": {bool(map_populations)}\n')
    if map_populations:
        f.write(f'"population assignment file": {population_file}\n')
        f.write(f'"events without population assignment": {unmatched_count}\n')
    if train_uncomp:
        f.write(f'"spillover matrix found": {has_spillover_matrix}\n')
        for filename in empty_spill_files:
            f.write(f'{filename}: spillover matrix empty, probably compensated data\n')
        if first_spill is None:
            f.write(f"{training_files[0]}: no spillover matrix available, data probably already compensated\n")
    f.write(f'"trafo_arcsinh": {trafo_arcsinh}\n')
    if trafo_arcsinh:
        f.write(f'"arcsinh cofactor": {arcsinh_div}\n')
    else:
        f.write(f'"channel cutoff for log trafo": {channel_name_to_cutoff}\n')
    f.write(f'"scale up FSSS": {multiply_FSSS}\n')
    if multiply_FSSS:
        f.write(f'"FSSS upscale factor": {upscale_val_list}\n')
    f.write(f'"calcTSNE": {calcTSNE}\n')    
    f.write(f'"calcPARC": {calcPARC}\n')
    f.write(f'"calculateFlowSOM metaclustering": {bool(calcFlowSOM_meta)}\n')
    if calcFlowSOM_meta:
        f.write(f'"FlowSOM meta clusters": {FlowSOM_meta_clusters}\n')
    f.write(f'"SOM_dim": {SOM_dim}\n')
    f.write(f'"SOM_epochs": {SOM_epochs}\n')
    f.write(f'"val_range": {val_range}\n')
    f.write(f'"time data load": {timeload}\n')
    f.write(f'"timesom": {timesom}\n')
    f.write(f'"timeSNE": {timeSNE}\n')
    f.write(f'"timetotal": {timetotal}\n')
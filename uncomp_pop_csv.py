"""Export uncompensated FCS or LMD events into CSV files with 
    pre-existing population labels mapped from another CSV.
    Enables the use of population assignments previously generated from compensated data.
    tested and verified 2026-11-30
"""

import os
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

from pop_mapping_module import load_population_assignments, natural_sort_key
from preprocess_fcs import load_sample

# !!!!!!! config.yaml auswählen !!!!!!!!
# input = path_unsup_training   output = save_path_concat  population assignments = path_models

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config_Imstat.yml')

def export_uncompensated_populations(config):
    input_path = config['path_unsup_training']
    output_path = config['save_path_concat']
    csv_out_english = config['csv_out_english']
    if not isinstance(csv_out_english, bool):
        raise ValueError('csv_out_english must be true or false')

    filenames = sorted(
        (name for name in os.listdir(input_path)
         if name.lower().endswith(('.fcs', '.lmd'))
         and os.path.isfile(os.path.join(input_path, name))),
        key=natural_sort_key,
    )
    if not filenames:
        raise FileNotFoundError(f'No FCS or LMD files found in {input_path}')
    if len({os.path.splitext(name)[1].lower() for name in filenames}) != 1:
        raise ValueError('LMD files cannot be mixed with other file types in the training directory')
    if any(name.lower().endswith('.csv') and os.path.isfile(os.path.join(input_path, name))
           for name in os.listdir(input_path)):
        print('Warning: CSV files in the training directory are ignored; verify sample ordering')

    assignment_file, assignments = load_population_assignments(config['path_models'])
    sample_count = assignments.index.get_level_values('sample_idx').nunique()
    if sample_count != len(filenames):
        print(
            f'Warning: {sample_count} assignment samples for {len(filenames)} input files; '
            'sample ordering may not match'
        )
    os.makedirs(output_path, exist_ok=True)

    frames = []
    sample_summary = []
    channel_names = None
    matched_assignments = 0
    for sample_idx, filename in enumerate(filenames, start=1):
        adata = load_sample(input_path, filename, output_path).anndata_list_[0]
        if not adata.var_names.is_unique:
            raise ValueError(f'{filename}: duplicate channel names')
        names = list(adata.var_names)
        if 'event_nr' not in names:
            raise ValueError(f'{filename}: event_nr is required for population mapping')
        if 'sample_idx' in names or 'population' in names:
            raise ValueError(f'{filename}: sample_idx and population are reserved output columns')
        if channel_names is None:
            channel_names = names
        elif set(names) != set(channel_names):
            raise ValueError(f'{filename}: input channel names do not match the first file')

        data = pd.DataFrame(adata.X, columns=names)[channel_names]
        if not np.isfinite(data['event_nr']).all() or data['event_nr'].duplicated().any():
            raise ValueError(f'{filename}: event_nr must contain unique finite values')
        keys = pd.MultiIndex.from_arrays(
            [np.full(len(data), sample_idx), data['event_nr']],
            names=['sample_idx', 'event_nr'],
        )
        populations = assignments.reindex(keys)
        unmatched = int(populations.isna().sum())
        matched_assignments += len(data) - unmatched
        if unmatched:
            print(f'Warning: {filename}: {unmatched} events have no population assignment and are omitted')
        data['sample_idx'] = sample_idx
        data['population'] = populations.to_numpy()
        retained = data.loc[data['population'].notna() & (data['population'] != 0)]
        frames.append(retained)
        sample_summary.append((filename, sample_idx, len(data), names, unmatched, len(retained)))
        print(f'{filename}: exported {len(retained)} of {len(data)} events as sample_idx {sample_idx}')

    missing_assignments = len(assignments) - matched_assignments
    if missing_assignments:
        print(f'Warning: {missing_assignments} assignment rows did not match an input event')
    result = pd.concat(frames, ignore_index=True)
    if result.empty:
        print('Warning: no events with nonzero population assignments were found')
    output_file = os.path.join(
        output_path, f'uncomp_pop_{datetime.now():%Y-%m-%d_%Hh%M}.csv'
    )
    result.to_csv(
        output_file, index=False, mode='x',
        sep=',' if csv_out_english else ';',
        decimal='.' if csv_out_english else ',',
    )
    summary_file = os.path.splitext(output_file)[0] + '.txt'
    with open(summary_file, 'x', encoding='utf-8') as summary:
        summary.write(f'Input directory: {input_path}\n')
        summary.write(f'Population assignment file: {assignment_file}\n')
        summary.write(f'Output CSV: {output_file}\n')
        summary.write(f'Exported events: {len(result)}\n')
        summary.write(f'Events with missing assignments: {sum(item[4] for item in sample_summary)}\n')
        summary.write(f'Assignment rows without a matching input event: {missing_assignments}\n')
        summary.write('\nInput files:\n')
        for filename, sample_idx, count, names, unmatched, retained_count in sample_summary:
            summary.write(
                f'{filename}: sample_idx={sample_idx}, input events={count}, '
                f'exported events={retained_count}, events with missing assignments={unmatched}\n'
            )
            summary.write(f'  channels: {names}\n')
    print(f'Population assignments: {assignment_file}')
    print(f'Uncompensated population CSV saved to: {output_file}')
    print(f'Summary saved to: {summary_file}')
    return output_file


def main():
    with open(CONFIG_PATH, encoding='utf-8') as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f'{CONFIG_PATH}: expected a YAML mapping')
    export_uncompensated_populations(config)


if __name__ == '__main__':
    main()

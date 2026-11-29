# module for loading and mapping population assignments from CSV files

import os
import re

import numpy as np
import pandas as pd

from check_input import csv_format


def natural_sort_key(filename):
    parts = re.split(r'(\d+)', filename)
    return (
        tuple((1, int(part)) if part.isdigit() else (0, part.casefold()) for part in parts),
        filename.casefold(),
        filename,
    )


def load_population_assignments(path):
    if not path:
        raise ValueError('path_models must specify the population mapping directory')
    files = sorted(
        name for name in os.listdir(path)
        if name.startswith('pop_assign') and name.lower().endswith('.csv')
        and os.path.isfile(os.path.join(path, name))
    )
    if len(files) != 1:
        raise ValueError(f'Expected exactly one pop_assign CSV in {path}; found {len(files)}')
    filename = os.path.join(path, files[0])
    assignments = pd.read_csv(filename, **csv_format(filename))
    columns = ['sample_idx', 'event_nr', 'population']
    missing = [column for column in columns if column not in assignments.columns]
    if missing:
        raise ValueError(f'{filename}: missing required columns: {missing}')
    for column in columns:
        assignments[column] = pd.to_numeric(assignments[column], errors='raise')
        if not np.isfinite(assignments[column]).all():
            raise ValueError(f'{filename}: {column} must contain finite numeric values')
    if assignments.duplicated(['sample_idx', 'event_nr']).any():
        raise ValueError(f'{filename}: duplicate sample_idx and event_nr assignments')
    sample_ids = {
        sample_idx: index
        for index, sample_idx in enumerate(sorted(assignments['sample_idx'].unique()), start=1)
    }
    assignments['sample_idx'] = assignments['sample_idx'].map(sample_ids)
    return filename, assignments.set_index(['sample_idx', 'event_nr'])['population']

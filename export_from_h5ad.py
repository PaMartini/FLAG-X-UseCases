"""randomly selects up to `max_samples_category_machine` samples for each configured category and machine 
from the single H5AD file in `input_path`. Set `output_path`, `categories`, `machines` and the limit in the script. 
Set `machines` to a list of exact machine values, or `None` for all observed machines. 
Category matching uses exact names or, if there is no exact match, an unambiguous case-insensitive match. 
Candidate samples must have one non-missing machine across all their observations. 
The script writes one German-formatted CSV or FCS per sample, a separate CSV listing the exports, and a selection summary;
the integer `category` and `machine` columns use the numbering in the `check_input` report. 
Existing sample files are not overwritten."""

import os
import random
from datetime import datetime

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from check_input import sample_counts_by_category, sample_counts_by_column

input_path = './data/preselect'
output_path = './results/preselection'
fcs_output = True
fcs_val_range = [0, 255]  # FCS display range; adjust for the instrument.
categories = ['ALL-PB', 'AML-PB', 'Bacterial', 'CLL-PB', 'CMML-PB', 'CR-PB', 'INFEKT LI-PB',
 'KEIN BEFALL-PB', 'LI VERSCH REAKTIV-PB', 'LYMPHO REAKTIV-PB', 'MDS-PB', 'MPN-PB', 'NHL-PB', 
'NORMAL-PB', 'Viral']
""" all blood ['ALL-PB', 'AML-PB', 'Bacterial', 'CLL-PB', 'CMML-PB', 'CR-PB', 'INFEKT LI-PB',
 'KEIN BEFALL-PB', 'LI VERSCH REAKTIV-PB', 'LYMPHO REAKTIV-PB', 'MDS-PB', 'MPN-PB', 'NHL-PB', 
'NORMAL-PB', 'Viral', 'post-reactive']"""
machines = ['Xn11297', 'Xn11640', 'Xn14198']  # None selects all observed machines; otherwise list their exact values.
max_samples_category_machine = 200

def filename_part(value, field):
    text = str(value)
    if (not text or text in ('.', '..') or '/' in text or '\\' in text
            or any(ord(char) < 32 for char in text)):
        raise ValueError(f'Invalid {field} for an output filename: {text!r}')
    return text


def export_samples(input_dir, output_dir, selected_categories, max_samples, rng=None,
                   selected_machines=None, fcs_output=False, val_range=None):
    if not isinstance(max_samples, int) or isinstance(max_samples, bool) or max_samples < 0:
        raise ValueError('max_samples must be a non-negative integer')
    if not isinstance(fcs_output, bool):
        raise ValueError('fcs_output must be true or false')
    if fcs_output:
        if val_range is None or len(val_range) != 2 or val_range[1] <= 0:
            raise ValueError('val_range must contain a positive upper bound for FCS output')
        from csv_to_fcs import write_fcs
    if len(set(selected_categories)) != len(selected_categories):
        raise ValueError('Selected categories must not contain duplicates')
    if selected_machines is not None:
        if isinstance(selected_machines, (str, bytes)):
            raise ValueError('Selected machines must be a sequence of machine values, not a string')
        if any(pd.isna(machine) for machine in selected_machines):
            raise ValueError('Selected machines must not contain missing values')
        if len(set(selected_machines)) != len(selected_machines):
            raise ValueError('Selected machines must not contain duplicates')

    input_files = sorted(
        name for name in os.listdir(input_dir)
        if name.lower().endswith('.h5ad') and os.path.isfile(os.path.join(input_dir, name))
    )
    if len(input_files) != 1:
        raise ValueError(f'Expected exactly one H5AD file in {input_dir}; found {len(input_files)}')
    input_file = os.path.join(input_dir, input_files[0])
    print(f'Found H5AD file: {input_file}. Starting processing.', flush=True)
    rng = rng if rng is not None else random.Random()

    adata = ad.read_h5ad(input_file, backed='r')
    try:
        obs = adata.obs
        missing = [column for column in ('sample_id', 'category', 'modality', 'machine') if column not in obs]
        if missing:
            raise ValueError(f"Missing required obs columns: {', '.join(missing)}")
        if not adata.var_names.is_unique or any(name in adata.var_names for name in ('category', 'machine')):
            raise ValueError("Variable names must be unique and must not contain 'category' or 'machine'")

        counts = sample_counts_by_category(obs)
        category_numbers = {category: number for number, category in enumerate(counts.index, 1)}
        machine_counts = sample_counts_by_column(obs, 'machine')
        machine_numbers = {machine: number for number, machine in enumerate(machine_counts.index, 1)}
        resolved_categories = []
        for requested in selected_categories:
            category = requested
            if requested not in category_numbers and isinstance(requested, str):
                matches = [
                    value for value in category_numbers
                    if isinstance(value, str) and value.casefold() == requested.casefold()
                ]
                if len(matches) > 1:
                    raise ValueError(f'Ambiguous case-insensitive category: {requested!r}')
                if matches:
                    category = matches[0]
            if category in resolved_categories:
                raise ValueError(f'Selected categories resolve to the same category: {category!r}')
            resolved_categories.append(category)
        if selected_machines is None:
            selected_machines = obs['machine'].dropna().unique().tolist()

        candidates = obs[
            obs['category'].isin(resolved_categories)
            & (obs['machine'].isin(selected_machines) | obs['machine'].isna())
        ]['sample_id'].dropna().unique()
        candidate_obs = obs[obs['sample_id'].isin(candidates)]
        for sample_id, sample_obs in candidate_obs.groupby('sample_id', observed=True, sort=False):
            if sample_obs['machine'].isna().any() or sample_obs['machine'].nunique() != 1:
                raise ValueError(f'Sample {sample_id!r} has missing or multiple machines')

        selected = []
        selections = []
        for requested, category in zip(selected_categories, resolved_categories):
            for machine in selected_machines:
                mask = obs['category'].eq(category).fillna(False) & obs['machine'].eq(machine).fillna(False)
                matches = obs.loc[mask, 'sample_id'].dropna().unique()
                sample_ids = rng.sample(list(matches), min(max_samples, len(matches)))
                selections.append((requested, category, machine, len(matches), len(sample_ids)))
                for sample_id in sample_ids:
                    sample_mask = obs['sample_id'].eq(sample_id).fillna(False).to_numpy()
                    sample_obs = obs.loc[sample_mask, ['category', 'modality']]
                    if sample_obs['category'].isna().any() or sample_obs['category'].nunique() != 1:
                        raise ValueError(f'Sample {sample_id!r} has missing or multiple categories')
                    if sample_obs['modality'].isna().any() or sample_obs['modality'].nunique() != 1:
                        raise ValueError(f'Sample {sample_id!r} has missing or multiple modalities')
                    modality = sample_obs['modality'].iloc[0]
                    extension = '.fcs' if fcs_output else '.csv'
                    filename = (
                        f"{filename_part(modality, 'modality')}-sample_"
                        f"{filename_part(sample_id, 'sample_id')}_"
                        f"{filename_part(category, 'category')}{extension}"
                    )
                    selected.append((sample_id, category, filename, np.flatnonzero(sample_mask)))

        filenames = [item[2] for item in selected]
        if len(set(filenames)) != len(filenames):
            raise ValueError('Selected samples produce duplicate output filenames')
        os.makedirs(output_dir, exist_ok=True)
        for filename in filenames:
            if os.path.exists(os.path.join(output_dir, filename)):
                raise FileExistsError(f'Output file already exists: {os.path.join(output_dir, filename)}')

        timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M')
        summary_name = f"export_from_h5ad_{timestamp}.txt"
        exported_files_name = f"exported_files_{timestamp}.csv"
        summary_path = os.path.join(output_dir, summary_name)
        exported_files_path = os.path.join(output_dir, exported_files_name)
        exported_rows = []
        with open(summary_path, 'x', encoding='utf-8') as summary:
            summary.write(f'Input: {input_file}\nMaximum samples per category and machine: {max_samples}\n')
            summary.write(f"Observations with missing sample_id: {obs['sample_id'].isna().sum()}\n")
            summary.write('\nCategory numbers (same as check_input):\n')
            for category, number in category_numbers.items():
                summary.write(f'{number}\t{category}\n')
            summary.write('\nMachine numbers (same as check_input):\n')
            for machine, number in machine_numbers.items():
                summary.write(f'{number}\t{machine}\n')
            summary.write('\nSelection (category, machine: available, selected):\n')
            for requested, category, machine, available, count in selections:
                label = str(requested) if requested == category else f'{requested} -> {category}'
                summary.write(f'{label}, {machine}: {available}, {count}\n')
            for sample_id, category, filename, rows in selected:
                matrix = adata[rows, :].X
                if sparse.issparse(matrix):
                    matrix = matrix.toarray()
                data = pd.DataFrame(np.asarray(matrix), columns=adata.var_names)
                data['category'] = category_numbers[category]
                sample_machines = obs['machine'].iloc[rows]
                data['machine'] = pd.array(sample_machines.map(machine_numbers), dtype='Int64')
                machines = ', '.join(map(str, sample_machines.unique()))
                if fcs_output:
                    with open(os.path.join(output_dir, filename), 'xb') as fcs_file:
                        write_fcs(fcs_file, data.to_numpy(dtype=np.float64), list(data.columns), val_range)
                else:
                    with open(os.path.join(output_dir, filename), 'x', encoding='utf-8', newline='') as csv_file:
                        data.to_csv(csv_file, sep=';', decimal=',', index=False)
                exported_rows.append((sample_id, category, machines, filename, len(data)))
        pd.DataFrame(
            exported_rows,
            columns=['sample_id', 'category', 'machine', 'file', 'observations'],
        ).to_csv(exported_files_path, sep=';', decimal=',', index=False)
        print(f'Exported files list saved to {exported_files_path}')
        return summary_path
    finally:
        adata.file.close()


def main():
    summary_path = export_samples(
        input_path, output_path, categories, max_samples_category_machine, selected_machines=machines,
        fcs_output=fcs_output, val_range=fcs_val_range
    )
    print(f'Export summary saved to {summary_path}')


if __name__ == '__main__':
    main()

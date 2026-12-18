"""Export randomly selected H5AD samples as German-formatted CSV files."""

import os
import random
from datetime import datetime

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from check_input import sample_counts_by_category, sample_counts_by_column


input_path = './data/training'
output_path = './results/preselection'
categories = ['AML-PB']
max_samples_per_category = 10


def filename_part(value, field):
    text = str(value)
    if (not text or text in ('.', '..') or '/' in text or '\\' in text
            or any(ord(char) < 32 for char in text)):
        raise ValueError(f'Invalid {field} for an output filename: {text!r}')
    return text


def export_samples(input_dir, output_dir, selected_categories, max_samples, rng=None):
    if not isinstance(max_samples, int) or isinstance(max_samples, bool) or max_samples < 0:
        raise ValueError('max_samples must be a non-negative integer')
    if len(set(selected_categories)) != len(selected_categories):
        raise ValueError('Selected categories must not contain duplicates')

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
        missing = [column for column in ('sample_id', 'category', 'modality') if column not in obs]
        if missing:
            raise ValueError(f"Missing required obs columns: {', '.join(missing)}")
        if not adata.var_names.is_unique or any(name in adata.var_names for name in ('category', 'machine')):
            raise ValueError("Variable names must be unique and must not contain 'category' or 'machine'")

        counts = sample_counts_by_category(obs)
        category_numbers = {category: number for number, category in enumerate(counts.index, 1)}
        machine_numbers = None
        if 'machine' in obs:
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
        selected = []
        selections = []
        for requested, category in zip(selected_categories, resolved_categories):
            matches = obs.loc[obs['category'].eq(category).fillna(False), 'sample_id'].dropna().unique()
            sample_ids = rng.sample(list(matches), min(max_samples, len(matches)))
            selections.append((requested, category, len(matches), len(sample_ids)))
            for sample_id in sample_ids:
                mask = obs['sample_id'].eq(sample_id).fillna(False).to_numpy()
                sample_obs = obs.loc[mask, ['category', 'modality']]
                if sample_obs['category'].isna().any() or sample_obs['category'].nunique() != 1:
                    raise ValueError(f'Sample {sample_id!r} has missing or multiple categories')
                if sample_obs['modality'].isna().any() or sample_obs['modality'].nunique() != 1:
                    raise ValueError(f'Sample {sample_id!r} has missing or multiple modalities')
                modality = sample_obs['modality'].iloc[0]
                filename = (
                    f"{filename_part(modality, 'modality')}-sample_"
                    f"{filename_part(sample_id, 'sample_id')}_"
                    f"{filename_part(category, 'category')}.csv"
                )
                selected.append((sample_id, category, filename, np.flatnonzero(mask)))

        filenames = [item[2] for item in selected]
        if len(set(filenames)) != len(filenames):
            raise ValueError('Selected samples produce duplicate output filenames')
        os.makedirs(output_dir, exist_ok=True)
        for filename in filenames:
            if os.path.exists(os.path.join(output_dir, filename)):
                raise FileExistsError(f'Output file already exists: {os.path.join(output_dir, filename)}')

        summary_name = f"export_from_h5ad_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S-%f')}.txt"
        summary_path = os.path.join(output_dir, summary_name)
        with open(summary_path, 'x', encoding='utf-8') as summary:
            summary.write(f'Input: {input_file}\nMaximum samples per category: {max_samples}\n')
            summary.write(f"Observations with missing sample_id: {obs['sample_id'].isna().sum()}\n")
            summary.write('\nCategory numbers (same as check_input):\n')
            for category, number in category_numbers.items():
                summary.write(f'{number}\t{category}\n')
            if machine_numbers is None:
                summary.write("\nMachine metadata unavailable (no 'machine' column in obs).\n")
            else:
                summary.write('\nMachine numbers (same as check_input):\n')
                for machine, number in machine_numbers.items():
                    summary.write(f'{number}\t{machine}\n')
            summary.write('\nSelection (category: available, selected):\n')
            for requested, category, available, count in selections:
                label = str(requested) if requested == category else f'{requested} -> {category}'
                summary.write(f'{label}: {available}, {count}\n')
            summary.write('\nExported samples (sample_id, category, machine, file, observations):\n')
            for sample_id, category, filename, rows in selected:
                matrix = adata[rows, :].X
                if sparse.issparse(matrix):
                    matrix = matrix.toarray()
                data = pd.DataFrame(np.asarray(matrix), columns=adata.var_names)
                data['category'] = category_numbers[category]
                if machine_numbers is None:
                    data['machine'] = pd.Series(pd.NA, index=data.index, dtype='Int64')
                    machines = ''
                else:
                    sample_machines = obs['machine'].iloc[rows]
                    data['machine'] = pd.array(sample_machines.map(machine_numbers), dtype='Int64')
                    machines = ', '.join(map(str, sample_machines.dropna().unique()))
                missing_machines = int(data['machine'].isna().sum())
                if missing_machines:
                    message = f'Warning: {filename}: machine missing for {missing_machines} observations'
                    print(message)
                    summary.write(message + '\n')
                with open(os.path.join(output_dir, filename), 'x', encoding='utf-8', newline='') as csv_file:
                    data.to_csv(csv_file, sep=';', decimal=',', index=False)
                summary.write(f'{sample_id}\t{category}\t{machines}\t{filename}\t{len(data)}\n')
        return summary_path
    finally:
        adata.file.close()


def main():
    summary_path = export_samples(input_path, output_path, categories, max_samples_per_category)
    print(f'Export summary saved to {summary_path}')


if __name__ == '__main__':
    main()

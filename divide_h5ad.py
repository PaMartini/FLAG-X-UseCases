"""Extract the observations of selected categories from an H5AD file into a new H5AD file.
An optional `Mapping*.csv` beside the input adds an `obs['machine']` column matched by `sample_id`. 
Both comma- and semicolon-separated CSVs are supported. 
Unmapped samples receive a missing value and a warning; 
multiple mapping files, duplicate IDs, and an existing `machine` column are rejected."""

import os

import anndata as ad
import pandas as pd

from check_input import csv_format

input_path = './data/training'
output_path = './data/divided'  # keep separate from input_path, which must contain exactly one H5AD file
categories = ['ALL-PB', 'AML-PB', 'Bacterial', 'CLL-PB', 'CMML-PB', 'CR-PB', 'INFEKT LI-PB', 'KEIN BEFALL-PB', 
              'LI VERSCH REAKTIV-PB', 'LYMPHO REAKTIV-PB', 'MDS-PB', 'MPN-PB', 'NHL-PB', 'NORMAL-PB', 'Viral', 'post-reactive']


def resolve_categories(available, requested):
    resolved = []
    for name in requested:
        match = name
        if name not in available and isinstance(name, str):
            matches = [v for v in available if isinstance(v, str) and v.casefold() == name.casefold()]
            if len(matches) > 1:
                raise ValueError(f'Ambiguous case-insensitive category: {name!r}')
            if not matches:
                raise ValueError(f'Category {name!r} not found. Available: {list(available)}')
            match = matches[0]
        elif name not in available:
            raise ValueError(f'Category {name!r} not found. Available: {list(available)}')
        if match in resolved:
            raise ValueError(f'Selected categories resolve to the same category: {match!r}')
        resolved.append(match)
    return resolved


def divide_h5ad(input_dir, output_dir, selected_categories):
    input_files = sorted(
        name for name in os.listdir(input_dir)
        if name.lower().endswith('.h5ad') and os.path.isfile(os.path.join(input_dir, name))
    )
    if len(input_files) != 1:
        raise ValueError(f'Expected exactly one H5AD file in {input_dir}; found {len(input_files)}')
    mapping_files = sorted(
        name for name in os.listdir(input_dir)
        if name.startswith('Mapping') and name.lower().endswith('.csv')
        and os.path.isfile(os.path.join(input_dir, name))
    )
    if len(mapping_files) > 1:
        raise ValueError(f'Expected at most one Mapping CSV in {input_dir}; found {len(mapping_files)}')
    if os.path.abspath(output_dir) == os.path.abspath(input_dir):
        raise ValueError('output_path must differ from input_path')
    if not selected_categories:
        raise ValueError('No categories selected')

    input_file = os.path.join(input_dir, input_files[0])
    print(f'Found H5AD file: {input_file}', flush=True)
    adata = ad.read_h5ad(input_file, backed='r')
    try:
        if 'category' not in adata.obs:
            raise ValueError("Missing 'category' column in obs")
        mapping = None
        if mapping_files:
            if 'sample_id' not in adata.obs:
                raise ValueError("Mapping requires a 'sample_id' column in obs")
            if 'machine' in adata.obs:
                raise ValueError("'machine' already exists in obs; refusing to overwrite it")
            mapping_file = os.path.join(input_dir, mapping_files[0])
            mapping = pd.read_csv(mapping_file, **csv_format(mapping_file), dtype=str, keep_default_na=False)
            id_column = 'sample_id' if 'sample_id' in mapping.columns else 'index'
            missing = [column for column in (id_column, 'machine') if column not in mapping.columns]
            if missing:
                raise ValueError(f"Mapping CSV requires 'sample_id' (or 'index') and 'machine' columns: {mapping_file}")
            if mapping[id_column].str.strip().eq('').any():
                raise ValueError(f'Mapping CSV contains empty sample IDs: {mapping_file}')
            if mapping[id_column].duplicated().any():
                raise ValueError(f'Mapping CSV contains duplicate sample IDs: {mapping_file}')
            mapping = mapping.set_index(id_column)['machine'].replace('', pd.NA)
            print(f'Found mapping CSV: {mapping_file}', flush=True)
        resolved = resolve_categories(set(adata.obs['category'].dropna().unique()), selected_categories)
        counts = adata.obs['category'].value_counts()
        for category in resolved:
            print(f'Selected category {category}: {counts[category]} observations', flush=True)
        mask = adata.obs['category'].isin(resolved).to_numpy()
        stem = os.path.splitext(input_files[0])[0]
        output_file = os.path.join(output_dir, f"{stem}_short.h5ad")
        os.makedirs(output_dir, exist_ok=True)
        if os.path.exists(output_file):
            raise FileExistsError(f'Output file already exists: {output_file}')
        subset = adata[mask].to_memory()
        # Subsetting drops unused categories; restore the original categorical definitions
        # of all columns except 'category', which lists only the extracted categories.
        for name, table in (('obs', adata.obs), ('var', adata.var)):
            for column, dtype in table.dtypes.items():
                if isinstance(dtype, pd.CategoricalDtype) and not (name == 'obs' and column == 'category'):
                    target = getattr(subset, name)
                    target[column] = target[column].astype(dtype)
        if mapping is not None:
            sample_ids = subset.obs['sample_id'].unique()
            sample_machines = pd.Series(sample_ids, dtype='string').map(mapping)
            machine_by_sample = dict(zip(sample_ids, sample_machines))
            machines = subset.obs['sample_id'].map(machine_by_sample)
            missing_count = machines.isna().sum()
            if missing_count:
                missing_samples = subset.obs.loc[machines.isna(), 'sample_id'].nunique(dropna=False)
                print(f'Warning: machine unavailable for {missing_samples} selected sample IDs '
                      f'({missing_count} observations)', flush=True)
            subset.obs['machine'] = pd.Categorical(machines)
    finally:
        adata.file.close()
    subset.write_h5ad(output_file)
    print(f'Extracted {subset.n_obs} of {len(mask)} observations ({", ".join(map(str, resolved))})')
    return output_file


def main():
    print(f'Saved to {divide_h5ad(input_path, output_path, categories)}')


if __name__ == '__main__':
    main()

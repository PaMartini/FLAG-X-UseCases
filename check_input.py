# Check channel names and FCS/LMD compensation matrices without loading event data.
# Useful to check if a list of files contains identical channels and channel names.
# It also writes a concise metadata summary for `.h5ad` files, including declared and
#   observed modalities, categories and machines, and sample counts per category and machine.
#   A sample appearing in multiple categories or machines is counted in each.
# CSV files may use English (comma-separated) or German (semicolon-separated) format.
# Change input_path to select the folder to check.

import csv
import os
from collections import Counter
from datetime import datetime

import pandas as pd

# !! define input and output paths for checking files !!
input_path = './data/training'
output_path = './results'

def csv_format(path):
    # Inspect the header only, so decimal commas in data rows cannot affect detection.
    with open(path, encoding='utf-8-sig', newline='') as f:
        header = f.readline()
    if not header:
        raise ValueError(f'CSV file is empty: {path}')

    comma_columns = next(csv.reader([header], delimiter=','))
    semicolon_columns = next(csv.reader([header], delimiter=';'))
    if len(comma_columns) > 1 and len(semicolon_columns) > 1:
        raise ValueError(f'Cannot determine CSV delimiter from header in {path}')
    separator = ';' if len(semicolon_columns) > 1 else ','
    decimal = ',' if separator == ';' else '.'
    return {'sep': separator, 'decimal': decimal}


def csv_channels(path):
    return pd.read_csv(path, **csv_format(path), nrows=0).columns.tolist()

def input_details(data_path, filename):
    extension = os.path.splitext(filename)[1].lower()
    if extension == '.csv':
        return csv_channels(os.path.join(data_path, filename)), None
    if extension not in ('.fcs', '.lmd'):
        raise ValueError(f'Unsupported input file: {filename}')

    import flowio
    from flagx.io.io_utils import _flowdata_meta_data_dict_to_df, _spillover_mat_from_str

    datasets = flowio.read_multiple_data_sets(os.path.join(data_path, filename), only_text=True)
    if extension == '.lmd':
        versions = {data.version: data for data in datasets}
        missing = [version for version in ('2.0', '3.0') if version not in versions]
        if missing:
            raise ValueError(f"File '{filename}' is missing FCS version(s): {', '.join(missing)}")
        data = versions['3.0']
        fcs2_var = _flowdata_meta_data_dict_to_df(versions['2.0'].text)
    else:
        data = datasets[0]

    var = _flowdata_meta_data_dict_to_df(data.text)
    pnn = var['PnN']
    if extension == '.lmd':
        if 'PnS' in fcs2_var.columns:
            from import_lmd_stubb import lmd_channel_mapping

            channels = pnn.map(lmd_channel_mapping(fcs2_var, var)).tolist()
        else:
            channels = pnn.tolist()
    elif 'PnS' in var.columns:
        pns = var['PnS'].where(var['PnS'] != '', pnn)
        channels = (pns if pns.is_unique else pnn).tolist()
    else:
        channels = pnn.tolist()

    has_compensation = False
    for key in ('spill', 'spillover'):
        if key in data.text:
            _spillover_mat_from_str(data.text[key])
            has_compensation = True
    return channels, has_compensation


def sample_counts_by_column(obs, column):
    return obs.groupby(column, observed=False)['sample_id'].nunique()


def sample_counts_by_category(obs):
    return sample_counts_by_column(obs, 'category')


def h5ad_details(path, report, sample_categories_path=None):
    import anndata as ad

    adata = ad.read_h5ad(path, backed='r')
    try:
        report.write(f"AnnData shape: {adata.n_obs} observations x {adata.n_vars} variables\n")
        for name, table in (('obs', adata.obs), ('var', adata.var)):
            report.write(f"\n{name} metadata columns and dtypes:\n")
            if table.columns.empty:
                report.write("(none)\n")
            else:
                for column, dtype in table.dtypes.items():
                    report.write(f"{column}: {dtype}\n")
            report.write(f"{name} preview (first 5 rows):\n{table.head().to_string()}\n")

        for column, label in (('modality', 'modalities'), ('category', 'categories'), ('machine', 'machines')):
            if column in adata.obs:
                values = adata.obs[column]
                occurring = values.dropna().unique().tolist()
                if isinstance(values.dtype, pd.CategoricalDtype):
                    all_values = values.cat.categories.tolist()
                else:
                    all_values = occurring
                report.write(f"\nAll {label}: {all_values}\n")
                report.write(f"{label.capitalize()} occurring in file (non-null): {occurring}\n")
            else:
                report.write(f"\nAll {label}: unavailable (no '{column}' column in obs)\n")
                report.write(f"{label.capitalize()} occurring in file: unavailable\n")

        if 'sample_id' in adata.obs:
            report.write(f"\nNumber of samples (distinct non-null sample_id): "
                         f"{adata.obs['sample_id'].nunique()}\n")
            if sample_categories_path is not None:
                sample_categories = adata.obs[['sample_id']].copy()
                if 'category' in adata.obs:
                    sample_categories['category'] = adata.obs['category']
                else:
                    sample_categories['category'] = pd.NA
                sample_categories = sample_categories.dropna(
                    subset=['sample_id']
                ).drop_duplicates()
                sample_categories.to_csv(
                    sample_categories_path, sep=';', decimal=',', index=False
                )
                report.write(f"Sample/category CSV: {sample_categories_path}\n")
        else:
            report.write("\nNumber of samples: unavailable (no 'sample_id' column in obs)\n")
            if sample_categories_path is not None:
                report.write("Sample/category CSV: unavailable "
                             "(no 'sample_id' column in obs)\n")

        for column, plural in (('category', 'categories'), ('machine', 'machines')):
            if column in adata.obs and 'sample_id' in adata.obs:
                counts = sample_counts_by_column(adata.obs, column)
                report.write(f"\nSamples per {column} (distinct non-null sample_id; "
                             f"missing {plural} excluded):\n")
                if counts.empty:
                    report.write("(none)\n")
                else:
                    table = counts.reset_index(name='sample_count')
                    table.insert(0, 'No.', range(1, len(table) + 1))
                    report.write(table.to_string(index=False) + '\n')
            else:
                report.write(f"\nSamples per {column}: unavailable "
                             f"(requires '{column}' and 'sample_id' columns in obs)\n")

        report.write(f"\nuns keys: {list(adata.uns.keys())}\n")
        for key, value in adata.uns.items():
            description = repr(value)
            if len(description) > 1000:
                description = description[:997] + '...'
            report.write(f"uns[{key!r}]: {description}\n")

        for name in ('layers', 'obsm', 'varm', 'obsp', 'varp'):
            report.write(f"{name} keys: {list(getattr(adata, name).keys())}\n")
        return adata.var_names.tolist()
    finally:
        adata.file.close()


def main():
    input_list = sorted(
        name for name in os.listdir(input_path)
        if os.path.isfile(os.path.join(input_path, name))
        and name.lower().endswith(('.csv', '.fcs', '.lmd', '.h5ad'))
    )
    if not input_list:
        raise FileNotFoundError(f'No CSV, FCS, LMD or H5AD files found in {input_path}')
    print(input_list)
    os.makedirs(output_path, exist_ok=True)
    date_time_str = datetime.now().strftime("%Y-%m-%d_%H-%M")
    report_path = os.path.join(
        output_path, f'check_input_{date_time_str}.txt'
    )
    combination_counts = Counter()
    combination_channels = {}
    with open(report_path, 'a', encoding='utf-8') as f:
        if f.tell() == 0:
            f.write(f"check_input_{date_time_str} list of files, channels and metadata\n\n")
        for filename in input_list:
            f.write(filename + "\n")
            if filename.lower().endswith('.h5ad'):
                sample_categories_path = os.path.join(
                    output_path,
                    f"sample_categories_{os.path.splitext(filename)[0]}_{date_time_str}.csv",
                )
                channels = h5ad_details(
                    os.path.join(input_path, filename), f, sample_categories_path
                )
                has_compensation = None
            else:
                channels, has_compensation = input_details(input_path, filename)
            combination = frozenset(Counter(channels).items())
            combination_counts[combination] += 1
            combination_channels.setdefault(combination, channels)
            if has_compensation is not None:
                status = 'with compensation matrix' if has_compensation else 'no compensation matrix'
                f.write(status + "\n")
            f.write(str(channels) + "\n")
        f.write("\nChannel combinations (this run; channel order ignored):\n")
        for combination, count in combination_counts.items():
            f.write(f"{count} files with channel combination: \n"
                    f"{combination_channels[combination]}\n")
    print(f'Channel list saved to {report_path}')

if __name__ == '__main__':
    main()

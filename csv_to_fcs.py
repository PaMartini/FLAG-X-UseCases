"""Convert CSV files to FCS without modifying their channels or event values.
Converts CSV files in `path_unsup_training` to FCS files in `save_path_unsup_training`, 
passing the CSV columns and values directly to the FCS writer without adding, removing, 
or transforming event data. The FCS writer stores values as 32-bit floats. 
English and German CSV delimiters and decimal notation are detected automatically.
"""

import csv
import os
from datetime import datetime

import flowio
import numpy as np
import pandas as pd
import yaml

from check_input import csv_format


CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config_Sysmex.yml')
# predefined paths: CSV files in `path_unsup_training` to FCS files in `save_path_unsup_training`


def write_fcs(output, events, channel_names, val_range):
    metadata = {
        f'P{index}R': str(val_range[1])
        for index in range(1, len(channel_names) + 1)
    }
    flowio.create_fcs(output, events.ravel().tolist(), channel_names, channel_names, metadata)


def convert_csv(input_path, output_path, val_range):
    started = datetime.now()
    if len(val_range) != 2 or val_range[1] <= 0:
        raise ValueError('val_range must contain a positive upper bound')

    filenames = sorted(
        name for name in os.listdir(input_path)
        if name.lower().endswith('.csv') and os.path.isfile(os.path.join(input_path, name))
    )
    if not filenames:
        raise FileNotFoundError(f'No CSV files found in {input_path}')
    os.makedirs(output_path, exist_ok=True)

    converted = []
    for filename in filenames:
        input_file = os.path.join(input_path, filename)
        read_options = csv_format(input_file)
        with open(input_file, encoding='utf-8-sig', newline='') as csv_file:
            channel_names = next(csv.reader(csv_file, delimiter=read_options['sep']), [])
        if not channel_names or len(set(channel_names)) != len(channel_names):
            raise ValueError(f'{filename}: CSV must have non-empty, unique channel names')

        dataframe = pd.read_csv(input_file, **read_options)
        if dataframe.empty:
            raise ValueError(f'{filename}: CSV contains no events')
        try:
            events = dataframe.to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError(f'{filename}: CSV event values must be numeric') from error

        output_file = os.path.join(output_path, os.path.splitext(filename)[0] + '.fcs')
        with open(output_file, 'wb') as output:
            write_fcs(output, events, channel_names, val_range)
        converted.append((filename, os.path.basename(output_file), len(events), len(channel_names)))

    summary_path = os.path.join(
        output_path, f'csv_to_fcs_{started:%Y-%m-%d_%Hh%M%S_%f}.txt'
    )
    with open(summary_path, 'x', encoding='utf-8') as summary:
        summary.write(f'CSV to FCS summary: {started:%Y-%m-%d %H:%M:%S}\n')
        summary.write(f'Input path: {input_path}\nOutput path: {output_path}\n')
        summary.write(f'FCS value range: {val_range}\n')
        summary.write(f'Files converted: {len(converted)}\n')
        for csv_name, fcs_name, event_count, channel_count in converted:
            summary.write(
                f'{csv_name!r} -> {fcs_name!r}: '
                f'events={event_count}, channels={channel_count}\n'
            )
        summary.write(f'Total conversion time: {datetime.now() - started}\n')
    print(f'Conversion summary saved to {summary_path}')


def main():
    with open(CONFIG_PATH, encoding='utf-8') as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f'{CONFIG_PATH}: expected a YAML mapping')
    convert_csv(
        config['path_unsup_training'],
        config['save_path_unsup_training'],
        config['val_range'],
    )


if __name__ == '__main__':
    main()

import os
import runpy
import tempfile
import unittest
from unittest.mock import patch

import flowio
import numpy as np
import pandas as pd
import yaml
from flagx.io import FlowDataManager


class LoadingComplete(Exception):
    pass


class LabelledCsvLoadingTests(unittest.TestCase):
    def test_mixed_formats_are_loaded_numerically_in_order(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, 'config_Imstat.yml'), encoding='utf-8') as f:
            config = yaml.safe_load(f)
        with tempfile.TemporaryDirectory() as directory:
            config['path_sup_training'] = directory
            config['save_path_sup_training'] = os.path.join(directory, 'results')
            for name, contents in [
                ('a.csv', 'channel,population,sample_idx\n1.5,1,10\n'),
                ('b.csv', 'channel;population;sample_idx\n2,75;2;20\n'),
            ]:
                with open(os.path.join(directory, name), 'w', encoding='utf-8') as f:
                    f.write(contents)

            loaded = []
            dataframes = []
            read_csv = pd.read_csv

            def record_read(*args, **kwargs):
                dataframe = read_csv(*args, **kwargs)
                dataframes.append(dataframe)
                return dataframe

            def stop_after_loading(manager, **kwargs):
                self.assertEqual(manager.data_file_type, 'csv')
                loaded.extend(manager.anndata_list_)
                raise LoadingComplete()

            with patch('yaml.safe_load', return_value=config), \
                    patch('pandas.read_csv', side_effect=record_read), \
                    patch.object(FlowDataManager, 'check_sample_sizes', stop_after_loading), \
                    self.assertRaises(LoadingComplete):
                runpy.run_path(os.path.join(root, 'training_labelled_csv_vs2.py'))

            self.assertEqual([a.uns['filename'] for a in loaded], ['a.csv', 'b.csv'])
            self.assertEqual([a.var_names.tolist() for a in loaded], [
                ['channel', 'population', 'sample_idx'],
                ['channel', 'population', 'sample_idx'],
            ])
            np.testing.assert_array_equal(loaded[0].X, [[1.5, 1, 10]])
            np.testing.assert_array_equal(loaded[1].X, [[2.75, 2, 20]])
            np.testing.assert_array_equal(dataframes[0].to_numpy(), [[1.5, 1, 10]])
            np.testing.assert_array_equal(dataframes[1].to_numpy(), [[2.75, 2, 20]])

    def test_optional_flowsom_meta_is_scaled_in_export(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for present in (False, True):
            for calc_tsne in (False, True):
                with self.subTest(present=present, calc_tsne=calc_tsne), \
                        tempfile.TemporaryDirectory() as directory:
                    input_dir = os.path.join(directory, 'input')
                    os.mkdir(input_dir)
                    for index, value in enumerate((2, 8), start=1):
                        data = {'channel': [index], 'population': [index],
                                'sample_idx': [index]}
                        if present:
                            data['FlowSOM_meta'] = [value]
                        pd.DataFrame(data).to_csv(os.path.join(input_dir, f'{index}.csv'), index=False)
                    config = {
                        'path_sup_training': input_dir,
                        'save_path_sup_training': os.path.join(directory, 'results'),
                        'trainchannels': ['channel'],
                        'size_per_sample': 10,
                        'SOM_dim': [2, 2],
                        'SOM_epochs': 1,
                        'val_range': [0, 1000],
                        'trafo_arcsinh': True,
                        'arcsinh_div': 1,
                        'multiply_FSSS': False,
                        'upscale_val': {},
                        'calcTSNE': calc_tsne,
                    }
                    with patch('yaml.safe_load', return_value=config), \
                            patch('flagx.gating.SOMClassifier') as som, \
                            patch('flagx.gating.MLPClassifier') as mlp, \
                            patch('openTSNE.TSNE') as tsne:
                        som.return_value.transform.return_value = (None, np.zeros((2, 2)), None, None)
                        som.return_value.predict.return_value = np.array([1, 2])
                        mlp.return_value.predict.return_value = np.array([1, 2])
                        tsne.return_value.fit.return_value = np.zeros((2, 2))
                        runpy.run_path(os.path.join(root, 'training_labelled_csv_vs2.py'))

                    output_dir = config['save_path_sup_training']
                    filename = next(name for name in os.listdir(output_dir) if name.endswith('.fcs'))
                    output = flowio.FlowData(os.path.join(output_dir, filename))
                    names = [output.text[f'p{i}n'] for i in range(1, output.channel_count + 1)]
                    self.assertEqual('FlowSOM_meta' in names, present)
                    if present:
                        events = np.array(output.events).reshape(output.event_count, output.channel_count)
                        np.testing.assert_allclose(events[:, names.index('FlowSOM_meta')], [50, 950])


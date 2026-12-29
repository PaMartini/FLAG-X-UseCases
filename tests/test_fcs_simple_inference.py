import os
import tempfile
import unittest
from unittest.mock import patch

import flowio
import numpy as np
import pandas as pd

import fcs_simple_inference as inference


class SimpleInferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.input_path = os.path.join(self.temp.name, 'input')
        self.output_path = os.path.join(self.temp.name, 'output')
        os.mkdir(self.input_path)
        self.config = {
            'path_inference': self.input_path,
            'save_path_inference': self.output_path,
            'path_models': self.temp.name,
            'val_range': [0, 1000],
            'trainchannels': ['X', 'Y'],
            'delete_channels': ['extra'],
            'harmonize_channels': True,
            'all_channels': ['X', 'Y'],
            'train_uncomp': False,
            'trafo_arcsinh': True,
            'arcsinh_div': 2,
            'multiply_FSSS': False,
            'size_per_sample': 1,
        }

    def write_fcs(self, name='sample.fcs', spill='2,A,B,1,0.5,0,1'):
        values = np.array([[10, 10, 7], [20, 10, 8], [30, 10, 9]])
        metadata = {'SPILLOVER': spill} if spill else {}
        with open(os.path.join(self.input_path, name), 'wb') as output:
            flowio.create_fcs(output, values.ravel().tolist(), ['A', 'B', 'extra'], metadata_dict=metadata)
        return values

    def read_mapped(self, name):
        data = flowio.FlowData(os.path.join(self.output_path, name))
        names = [data.text[f'p{i}n'] for i in range(1, data.channel_count + 1)]
        return data, names, np.asarray(data.events).reshape(data.event_count, data.channel_count)

    def run_with_model(self):
        inputs = []

        class Model:
            def predict(self, data):
                inputs.append(data.copy())
                return np.where(data[:, 0] > np.arcsinh(15 / 2), 7, 2)

        with patch.object(inference, 'load_model', return_value=Model()):
            inference.run_inference(self.config)
        return inputs

    def test_compensated_export_and_counts_keep_all_events_and_channels(self):
        original = self.write_fcs()
        with open(os.path.join(self.input_path, 'other.csv'), 'w', encoding='utf-8') as file:
            file.write('A;B;extra\n1,5;2,5;3\n')
        inputs = self.run_with_model()
        data, names, events = self.read_mapped('mapped_sample.fcs')
        self.assertEqual(names, ['A', 'B', 'extra', 'population'])
        expected = np.linalg.solve(np.array([[1, 0.5], [0, 1]]).T, original[:, :2].T).T
        np.testing.assert_allclose(events[:, :2], expected)
        np.testing.assert_array_equal(events[:, 2:], [[7, 2], [8, 7], [9, 7]])
        np.testing.assert_allclose(inputs[1], np.arcsinh(expected / 2))
        self.assertNotIn('spillover', data.text)
        _, _, csv_events = self.read_mapped('mapped_other.fcs')
        np.testing.assert_array_equal(csv_events, [[1.5, 2.5, 3, 2]])
        counts_name = next(name for name in os.listdir(self.output_path) if name.endswith('.csv'))
        counts = pd.read_csv(os.path.join(self.output_path, counts_name), sep=';').set_index('sample')
        self.assertEqual(counts.loc['sample.fcs', 'mlp_2'], 1)
        self.assertEqual(counts.loc['sample.fcs', 'mlp_7'], 2)
        self.assertEqual(counts.loc['other.csv', 'mlp_7'], 0)

    def test_uncompensated_export_preserves_spillover(self):
        original = self.write_fcs()
        self.config['train_uncomp'] = True
        inputs = self.run_with_model()
        data, _, events = self.read_mapped('mapped_sample.fcs')
        np.testing.assert_array_equal(events[:, :3], original)
        np.testing.assert_allclose(inputs[0], np.arcsinh(original[:, :2] / 2))
        self.assertIn('spillover', data.text)

    def test_population_count_columns_are_sorted_numerically_across_files(self):
        for name, rows in [('a.csv', 3), ('b.csv', 2)]:
            with open(os.path.join(self.input_path, name), 'w', encoding='utf-8') as file:
                file.write('A,B,extra\n' + '1,2,3\n' * rows)
        with patch.object(inference, 'load_model') as load:
            load.return_value.predict.side_effect = [
                np.array([10, 2, 2]), np.array([1, 10]),
            ]
            inference.run_inference(self.config)
        counts_name = next(name for name in os.listdir(self.output_path) if name.endswith('.csv'))
        counts = pd.read_csv(os.path.join(self.output_path, counts_name), sep=';')
        self.assertEqual(list(counts.columns), ['sample', 'mlp_1', 'mlp_2', 'mlp_10'])
        self.assertEqual(counts.iloc[:, 1:].values.tolist(), [[0, 2, 1], [1, 0, 1]])

    def test_compensation_failure_is_reported(self):
        self.write_fcs(spill='2,A,B,1,1,1,1')
        with self.assertRaisesRegex(ValueError, 'compensation failed'):
            self.run_with_model()
        self.assertFalse(os.path.exists(os.path.join(self.output_path, 'mapped_sample.fcs')))

    def test_existing_population_and_duplicate_output_names_are_rejected(self):
        with open(os.path.join(self.input_path, 'sample.csv'), 'w', encoding='utf-8') as file:
            file.write('A,B,population\n1,2,3\n')
        self.config.update(delete_channels=['population'])
        with self.assertRaisesRegex(ValueError, 'must not contain population'):
            self.run_with_model()
        self.write_fcs()
        with self.assertRaisesRegex(ValueError, 'duplicate mapped FCS filenames'):
            self.run_with_model()

    def test_lmd_uses_lmd_loader(self):
        with patch.object(inference, 'add_pns_to_fcs30') as loader:
            loader.return_value.anndata_list_ = [object()]
            inference.load_sample(self.input_path, 'sample.lmd')
        loader.assert_called_once_with(data_path=self.input_path, lmd_fns=['sample.lmd'], verbosity=1)


if __name__ == '__main__':
    unittest.main()

import contextlib
import csv
import io
import os
import runpy
import tempfile
import unittest
from unittest.mock import patch

import flowio
import numpy as np
from flagx.io import FlowDataManager


SCRIPT = os.path.join(os.path.dirname(__file__), '..', 'training_from_fcs.py')


class TrainingSpilloverTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.input_path = os.path.join(self.temp.name, 'input')
        os.mkdir(self.input_path)
        self.config = {
            'save_path_unsup_training': self.temp.name,
            'path_unsup_training': self.input_path,
            'delete_channels': [],
            'harmonize_channels': False,
            'trainchannels': ['A', 'B'],
            'size_per_sample': 10,
            'SOM_dim': [2, 2],
            'SOM_epochs': 1,
            'val_range': [0, 1000],
            'train_uncomp': True,
            'trafo_arcsinh': True,
            'arcsinh_div': 1,
            'multiply_FSSS': False,
            'upscale_val': {},
            'calcTSNE': False,
            'calcPARC': False,
        }

    def write_sample(self, filename, spill, channels=('A', 'B')):
        metadata = {} if spill is None else {'SPILLOVER': spill}
        with open(os.path.join(self.input_path, filename), 'wb') as output:
            flowio.create_fcs(
                output, [10, 20, 7, 30, 40, 8], [*channels, 'event_nr'],
                metadata_dict=metadata,
            )

    def run_training(self, count):
        output = io.StringIO()
        with patch('yaml.safe_load', return_value=self.config), \
                patch('flagx.gating.SOMClassifier') as classifier, \
                contextlib.redirect_stdout(output):
            classifier.return_value.transform.return_value = (None, np.zeros((count, 2)), None, None)
            runpy.run_path(SCRIPT, run_name='__main__')
        filename = next(name for name in os.listdir(self.temp.name) if name.endswith('.fcs'))
        data = flowio.FlowData(os.path.join(self.temp.name, filename))
        summary_name = next(name for name in os.listdir(self.temp.name) if name.endswith('.txt'))
        with open(os.path.join(self.temp.name, summary_name), encoding='utf-8') as summary_file:
            summary = summary_file.read()
        return data, summary, output.getvalue()

    def test_empty_matrix_is_not_exported_and_is_reported(self):
        self.write_sample('one.fcs', '2,A,B,0,0,0,0')
        data, summary, output = self.run_training(2)
        self.assertNotIn('spillover', data.text)
        self.assertIn('"spillover matrix found": False', summary)
        self.assertIn('spillover matrix empty, probably compensated data', summary)
        self.assertIn('spillover matrix empty, probably compensated data', output)

    def test_missing_matrix_is_reported(self):
        self.write_sample('one.fcs', None)
        data, summary, output = self.run_training(2)
        self.assertNotIn('spillover', data.text)
        self.assertIn('"spillover matrix found": False', summary)
        self.assertIn('no spillover matrix available, data probably already compensated', summary)
        self.assertIn('no spillover matrix available, data probably already compensated', output)

    def test_small_nonzero_matrix_is_not_empty(self):
        self.write_sample('one.fcs', '2,A,B,0,1e-10,0,0')
        data, summary, _ = self.run_training(2)
        self.assertEqual(data.text['spillover'], '2,A,B,0.0,1e-10,0.0,0.0')
        self.assertIn('"spillover matrix found": True', summary)
        self.assertNotIn('spillover matrix empty', summary)

    def test_first_matrix_exported_and_different_matrix_reported(self):
        self.write_sample('one.fcs', '2,A,B,1,0.5,0,1')
        self.write_sample('two.fcs', '2,A,B,1,0.25,0,1')
        self.config.update(harmonize_channels=True, all_channels=['X', 'Y', 'event_nr'],
                           trainchannels=['X', 'Y'])
        data, summary, output = self.run_training(4)
        self.assertEqual(data.text['spillover'], '2,X,Y,1.0,0.5,0.0,1.0')
        names = [data.text[f'p{i}n'] for i in range(1, data.channel_count + 1)]
        self.assertEqual(names, ['X', 'Y', 'event_nr', 'SOM_1', 'SOM_2', 'sample_id'])
        events = np.array(data.events).reshape(data.event_count, data.channel_count)
        np.testing.assert_array_equal(events[:, :3], [[10, 20, 7], [30, 40, 8]] * 2)
        np.testing.assert_array_equal(events[:, -1], [50, 50, 950, 950])
        self.assertIn('"spillover matrix found": True', summary)
        self.assertIn('two.fcs', output)
        comparison_dir = os.path.join(self.temp.name, 'data_handling')
        filename = next(name for name in os.listdir(comparison_dir) if name.endswith('.csv'))
        with open(os.path.join(comparison_dir, filename), newline='', encoding='utf-8') as file:
            rows = list(csv.reader(file))
        self.assertIn(['File: one.fcs'], rows)
        self.assertIn(['File: two.fcs'], rows)
        self.assertIn(['A', '1.0', '0.5'], rows)
        self.assertIn(['A', '1.0', '0.25'], rows)

    def test_zero_matrix_is_reported_even_when_another_is_valid(self):
        self.write_sample('one.fcs', '2,A,B,0,0,0,0')
        self.write_sample('two.fcs', '2,A,B,1,0,0,1')
        data, summary, output = self.run_training(4)
        self.assertNotIn('spillover', data.text)
        self.assertIn('"spillover matrix found": True', summary)
        self.assertIn('one.fcs: spillover matrix empty, probably compensated data', summary)
        self.assertIn('one.fcs: spillover matrix empty, probably compensated data', output)

    def test_equal_matrices_and_deleted_channel(self):
        self.write_sample('one.fcs', '2,A,B,1,0.5,0,1')
        self.write_sample('two.fcs', '2,A,B,1.0,0.50,0.0,1.0')
        self.config.update(delete_channels=['B'], harmonize_channels=True,
                           all_channels=['X', 'event_nr'], trainchannels=['X'])
        data, _, _ = self.run_training(4)
        self.assertEqual(data.text['spillover'], '1,X,1.0')
        self.assertFalse(any(
            name.startswith('spillover_matrix_comparison_')
            for name in os.listdir(os.path.join(self.temp.name, 'data_handling'))
        ))

    def test_same_matrix_values_with_different_channel_names(self):
        self.write_sample('one.fcs', '2,A,B,1,0.5,0,1')
        self.write_sample('two.fcs', '2,C,D,1,0.5,0,1', channels=('C', 'D'))
        self.config.update(harmonize_channels=True, all_channels=['X', 'Y', 'event_nr'],
                           trainchannels=['X', 'Y'])
        data, _, _ = self.run_training(4)
        self.assertEqual(data.text['spillover'], '2,X,Y,1.0,0.5,0.0,1.0')
        self.assertFalse(any(
            name.startswith('spillover_matrix_comparison_')
            for name in os.listdir(os.path.join(self.temp.name, 'data_handling'))
        ))

    def test_similar_matrix_values_are_not_reported(self):
        self.write_sample('one.fcs', '2,A,B,1,0.5,0,1')
        self.write_sample('two.fcs', '2,A,B,1,0.500001,0,1')
        self.run_training(4)
        self.assertFalse(any(
            name.startswith('spillover_matrix_comparison_')
            for name in os.listdir(os.path.join(self.temp.name, 'data_handling'))
        ))

    def test_differently_sized_matrices_are_reported(self):
        self.write_sample('one.fcs', '1,A,1')
        self.write_sample('two.fcs', '2,A,B,1,0,0,1')
        _, _, output = self.run_training(4)
        self.assertIn("['two.fcs'] different from file one.fcs", output)
        self.assertTrue(any(
            name.startswith('spillover_matrix_comparison_')
            for name in os.listdir(os.path.join(self.temp.name, 'data_handling'))
        ))

    def test_compensated_training_does_not_export_matrix(self):
        self.write_sample('one.fcs', '2,A,B,1,0.5,0,1')
        self.config['train_uncomp'] = False
        data, summary, output = self.run_training(2)
        self.assertNotIn('spillover', data.text)
        events = np.array(data.events).reshape(data.event_count, data.channel_count)
        np.testing.assert_allclose(events[:, :3], [[10, 15, 7], [30, 25, 8]])
        self.assertIn('compensation applied successfully', output)
        self.assertNotIn('"spillover matrix found":', summary)

    def test_first_matrix_missing_is_reference(self):
        self.write_sample('one.fcs', None)
        self.write_sample('two.fcs', '2,A,B,1,0,0,1')
        data, _, output = self.run_training(4)
        self.assertNotIn('spillover', data.text)
        self.assertIn("['two.fcs'] different from file one.fcs", output)
        comparison_dir = os.path.join(self.temp.name, 'data_handling')
        filename = next(name for name in os.listdir(comparison_dir) if name.endswith('.csv'))
        with open(os.path.join(comparison_dir, filename), newline='', encoding='utf-8') as file:
            rows = list(csv.reader(file))
        self.assertIn(['File: one.fcs'], rows)
        self.assertIn(['no spillover matrix'], rows)
        self.assertIn(['File: two.fcs'], rows)

    def test_population_mapping_on_downsampled_fcs(self):
        self.write_sample('one.fcs', '2,A,B,1,0.5,0,1')
        self.write_sample('two.fcs', '2,A,B,1,0.5,0,1')
        mapping_path = os.path.join(self.temp.name, 'mapping')
        os.mkdir(mapping_path)
        with open(os.path.join(mapping_path, 'pop_assign.csv'), 'w', encoding='utf-8') as file:
            file.write('sample_idx,event_nr,population\n1,7,10\n1,8,1\n2,8,2\n')
        self.config.update(map_populations=True, path_models=mapping_path)

        def retain_second_event(manager, **kwargs):
            manager.anndata_list_ = [adata[[1]].copy() for adata in manager.anndata_list_]

        with patch.object(FlowDataManager, 'sample_wise_downsampling', retain_second_event):
            data, summary, _ = self.run_training(2)
        names = [data.text[f'p{i}n'] for i in range(1, data.channel_count + 1)]
        events = np.array(data.events).reshape(data.event_count, data.channel_count)
        np.testing.assert_array_equal(events[:, names.index('event_nr')], [8, 8])
        np.testing.assert_array_equal(events[:, names.index('pop_old')], [50, 950])
        self.assertIn('"events without population assignment": 0', summary)
        self.assertEqual(data.text['spillover'], '2,A,B,1.0,0.5,0.0,1.0')


if __name__ == '__main__':
    unittest.main()

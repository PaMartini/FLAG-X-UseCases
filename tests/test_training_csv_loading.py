import contextlib
import io
import os
import runpy
import tempfile
import unittest
from unittest.mock import patch

import flowio
import numpy as np
from sklearn.cluster import AgglomerativeClustering


SCRIPT = os.path.join(os.path.dirname(__file__), '..', 'training_from_fcs.py')


class TrainingCsvLoadingTests(unittest.TestCase):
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

    def write_csv(self, filename, content):
        with open(os.path.join(self.input_path, filename), 'w', encoding='utf-8') as file:
            file.write(content)

    def test_mixed_formats_are_exported_as_numeric_values_in_sample_order(self):
        self.write_csv('sample2.csv', 'A,B,event_nr\n1.5,2.25,7\n')
        self.write_csv('sample10.csv', 'A;B;event_nr\n3,75;4,5;8\n')
        with patch('yaml.safe_load', return_value=self.config), \
                patch('flagx.gating.SOMClassifier') as classifier:
            classifier.return_value.transform.return_value = (None, np.zeros((2, 2)), None, None)
            runpy.run_path(SCRIPT, run_name='__main__')

        filename = next(name for name in os.listdir(self.temp.name) if name.endswith('.fcs'))
        data = flowio.FlowData(os.path.join(self.temp.name, filename))
        names = [data.text[f'p{i}n'] for i in range(1, data.channel_count + 1)]
        self.assertEqual(names, ['A', 'B', 'event_nr', 'SOM_1', 'SOM_2', 'sample_id'])
        events = np.array(data.events).reshape(data.event_count, data.channel_count)
        np.testing.assert_array_equal(events[:, :3], [[1.5, 2.25, 7], [3.75, 4.5, 8]])
        np.testing.assert_array_equal(events[:, -1], [50, 950])

    def test_som_coordinates_are_scaled_to_five_and_ninety_five_percent(self):
        self.write_csv('sample.csv', 'A,B,event_nr\n1,2,7\n3,4,8\n5,6,9\n')
        with patch('yaml.safe_load', return_value=self.config), \
                patch('flagx.gating.SOMClassifier') as classifier:
            classifier.return_value.transform.return_value = (
                None, np.array([[0, 3], [1, 3], [2, 3]]), None, None
            )
            runpy.run_path(SCRIPT, run_name='__main__')

        filename = next(name for name in os.listdir(self.temp.name) if name.endswith('.fcs'))
        data = flowio.FlowData(os.path.join(self.temp.name, filename))
        names = [data.text[f'p{i}n'] for i in range(1, data.channel_count + 1)]
        events = np.array(data.events).reshape(data.event_count, data.channel_count)
        np.testing.assert_allclose(events[:, names.index('SOM_1')], [50, 500, 950])
        np.testing.assert_allclose(events[:, names.index('SOM_2')], [950, 950, 950])
        np.testing.assert_array_equal(events[:, names.index('sample_id')], [950, 950, 950])
        np.testing.assert_array_equal(events[:, :3], [[1, 2, 7], [3, 4, 8], [5, 6, 9]])

    def test_flowsom_metaclustering_exports_scaled_labels_in_event_order(self):
        self.write_csv('sample2.csv', 'A,B,event_nr\n1,2,7\n3,4,8\n')
        self.write_csv('sample10.csv', 'A,B,event_nr\n5,6,9\n7,8,10\n')
        self.config.update(calcFlowSOM_meta=True, FlowSOM_meta_clusters=20, SOM_dim=[4, 6])
        codes = np.arange(48, dtype=float).reshape(4, 6, 2)
        unit_ids = np.array([1, 24, 1, 24])
        with patch('yaml.safe_load', return_value=self.config), \
                patch('flagx.gating.SOMClassifier') as classifier:
            classifier.return_value.som_.codebook = codes
            classifier.return_value.transform.return_value = (None, np.zeros((4, 2)), unit_ids, None)
            runpy.run_path(SCRIPT, run_name='__main__')

        filename = next(name for name in os.listdir(self.temp.name) if name.endswith('.fcs'))
        data = flowio.FlowData(os.path.join(self.temp.name, filename))
        names = [data.text[f'p{i}n'] for i in range(1, data.channel_count + 1)]
        events = np.array(data.events).reshape(data.event_count, data.channel_count)
        labels = AgglomerativeClustering(n_clusters=20, linkage='average').fit_predict(codes.reshape(-1, 2))
        event_labels = labels[unit_ids - 1]
        expected = np.interp(event_labels, (event_labels.min(), event_labels.max()), (50, 950))
        np.testing.assert_allclose(events[:, names.index('FlowSOM_meta')], expected)
        self.assertEqual(set(expected), {50, 950})
        np.testing.assert_array_equal(events[:, names.index('sample_id')], [50, 50, 950, 950])
        summary_name = next(name for name in os.listdir(self.temp.name) if name.endswith('.txt'))
        with open(os.path.join(self.temp.name, summary_name), encoding='utf-8') as summary:
            self.assertIn('"calculateFlowSOM metaclustering": True', summary.read())

    def test_flowsom_metaclustering_requires_20_som_nodes(self):
        self.config['calcFlowSOM_meta'] = True
        with patch('yaml.safe_load', return_value=self.config), \
                self.assertRaisesRegex(ValueError, 'at least 20 SOM nodes'):
            runpy.run_path(SCRIPT, run_name='__main__')

    def test_flowsom_metaclustering_rejects_existing_output_channel(self):
        self.write_csv('sample.csv', 'A,B,FlowSOM_meta\n1,2,3\n')
        self.config.update(calcFlowSOM_meta=True, SOM_dim=[4, 5])
        with patch('yaml.safe_load', return_value=self.config), \
                self.assertRaisesRegex(ValueError, 'FlowSOM_meta already exists'):
            runpy.run_path(SCRIPT, run_name='__main__')

    def test_ambiguous_header_is_reported(self):
        self.write_csv('ambiguous.csv', 'A,B;event_nr\n1,2;3\n')
        with patch('yaml.safe_load', return_value=self.config), \
                self.assertRaisesRegex(ValueError, 'Cannot determine CSV delimiter.*ambiguous.csv'):
            runpy.run_path(SCRIPT, run_name='__main__')

    def test_population_mapping_uses_sample_and_event_and_scales(self):
        self.write_csv('sample2.csv', 'A,B,event_nr\n1,2,7\n3,4,8\n')
        self.write_csv('sample10.csv', 'A,B,event_nr\n5,6,7\n7,8,9\n')
        mapping_path = os.path.join(self.temp.name, 'mapping')
        os.mkdir(mapping_path)
        with open(os.path.join(mapping_path, 'pop_assign.csv'), 'w', encoding='utf-8') as file:
            file.write('sample_idx;event_nr;population\n200;7;2\n10;7;1\n10;99;3\n')
        self.config.update(map_populations=True, path_models=mapping_path)
        output = io.StringIO()
        with patch('yaml.safe_load', return_value=self.config), \
                patch('flagx.gating.SOMClassifier') as classifier, \
                contextlib.redirect_stdout(output):
            classifier.return_value.transform.return_value = (None, np.zeros((4, 2)), None, None)
            runpy.run_path(SCRIPT, run_name='__main__')

        filename = next(name for name in os.listdir(self.temp.name) if name.endswith('.fcs'))
        data = flowio.FlowData(os.path.join(self.temp.name, filename))
        names = [data.text[f'p{i}n'] for i in range(1, data.channel_count + 1)]
        events = np.array(data.events).reshape(data.event_count, data.channel_count)
        np.testing.assert_array_equal(events[:, names.index('pop_old')], [500, 0, 950, 0])
        np.testing.assert_array_equal(events[:, names.index('sample_id')], [50, 50, 950, 950])
        self.assertIn('2 exported events have no population assignment', output.getvalue())
        summary_name = next(name for name in os.listdir(self.temp.name) if name.endswith('.txt'))
        with open(os.path.join(self.temp.name, summary_name), encoding='utf-8') as summary:
            self.assertIn('"events without population assignment": 2', summary.read())

    def test_all_unmatched_events_remain_zero_after_scaling(self):
        self.write_csv('sample.csv', 'A,B,event_nr\n1,2,7\n')
        mapping_path = os.path.join(self.temp.name, 'mapping')
        os.mkdir(mapping_path)
        with open(os.path.join(mapping_path, 'pop_assign.csv'), 'w', encoding='utf-8') as file:
            file.write('sample_idx,event_nr,population\n1,9,2\n')
        self.config.update(map_populations=True, path_models=mapping_path)
        with patch('yaml.safe_load', return_value=self.config), \
                patch('flagx.gating.SOMClassifier') as classifier:
            classifier.return_value.transform.return_value = (None, np.zeros((1, 2)), None, None)
            runpy.run_path(SCRIPT, run_name='__main__')
        filename = next(name for name in os.listdir(self.temp.name) if name.endswith('.fcs'))
        data = flowio.FlowData(os.path.join(self.temp.name, filename))
        names = [data.text[f'p{i}n'] for i in range(1, data.channel_count + 1)]
        self.assertEqual(data.events[names.index('pop_old')], 0)

    def test_population_mapping_rejects_missing_multiple_and_duplicate_assignments(self):
        self.write_csv('sample.csv', 'A,B,event_nr\n1,2,7\n')
        mapping_path = os.path.join(self.temp.name, 'mapping')
        os.mkdir(mapping_path)
        self.config.update(map_populations=True, path_models=mapping_path)
        with patch('yaml.safe_load', return_value=self.config):
            with self.assertRaisesRegex(ValueError, 'exactly one pop_assign CSV.*found 0'):
                runpy.run_path(SCRIPT, run_name='__main__')
            for name in ('pop_assign1.csv', 'pop_assign2.csv'):
                with open(os.path.join(mapping_path, name), 'w', encoding='utf-8') as file:
                    file.write('sample_idx,event_nr,population\n1,7,1\n')
            with self.assertRaisesRegex(ValueError, 'exactly one pop_assign CSV.*found 2'):
                runpy.run_path(SCRIPT, run_name='__main__')
            os.remove(os.path.join(mapping_path, 'pop_assign2.csv'))
            with open(os.path.join(mapping_path, 'pop_assign1.csv'), 'a', encoding='utf-8') as file:
                file.write('1,7,2\n')
            with self.assertRaisesRegex(ValueError, 'duplicate sample_idx and event_nr'):
                runpy.run_path(SCRIPT, run_name='__main__')
            with open(os.path.join(mapping_path, 'pop_assign1.csv'), 'w', encoding='utf-8') as file:
                file.write('sample_idx,event_nr\n1,7\n')
            with self.assertRaisesRegex(ValueError, 'missing required columns.*population'):
                runpy.run_path(SCRIPT, run_name='__main__')

    def test_population_mapping_requires_event_nr(self):
        self.write_csv('sample.csv', 'A,B\n1,2\n')
        mapping_path = os.path.join(self.temp.name, 'mapping')
        os.mkdir(mapping_path)
        with open(os.path.join(mapping_path, 'pop_assign.csv'), 'w', encoding='utf-8') as file:
            file.write('sample_idx,event_nr,population\n1,7,1\n')
        self.config.update(map_populations=True, path_models=mapping_path)
        with patch('yaml.safe_load', return_value=self.config), \
                self.assertRaisesRegex(ValueError, 'sample.csv: event_nr is required'):
            runpy.run_path(SCRIPT, run_name='__main__')


if __name__ == '__main__':
    unittest.main()

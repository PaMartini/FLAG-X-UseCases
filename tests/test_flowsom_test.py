import os
import runpy
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import flowio
import numpy as np


SCRIPT = os.path.join(os.path.dirname(__file__), '..', 'flowSom_test.py')


class FlowSomCsvTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.input_path = os.path.join(self.temp.name, 'input')
        os.mkdir(self.input_path)
        self.config = {
            'path_unsup_training': self.input_path,
            'save_path_unsup_training': self.temp.name,
            'trainchannels': ['A', 'B'],
            'SOM_dim': [2, 3],
            'SOM_epochs': 4,
            'size_per_sample': 10,
            'arcsinh_div': 2,
            'val_range': [0, 1000],
            'delete_channels': [],
            'harmonize_channels': False,
        }

    def write_csv(self, filename, content):
        with open(os.path.join(self.input_path, filename), 'w', encoding='utf-8') as file:
            file.write(content)

    def test_exports_raw_events_and_flowsom_metaclusters(self):
        self.write_csv('sample2.csv', 'A,B,event_nr\n2,4,7\n')
        self.write_csv('sample10.csv', 'A;B;event_nr\n6,8;10,12;9\n')
        observed = {}
        flowsom_module = types.ModuleType('flowsom')

        def fake_clustering(adata, **kwargs):
            observed['transformed'] = adata.X.copy()
            observed['kwargs'] = kwargs
            adata.obs['FlowSOM_clusters'] = [0, 1]
            adata.obs['FlowSOM_metaclusters'] = [3, 19]
            return adata

        flowsom_module.flowsom_clustering = fake_clustering
        with patch.dict(sys.modules, {'flowsom': flowsom_module}), \
                patch('yaml.safe_load', return_value=self.config):
            runpy.run_path(SCRIPT, run_name='__main__')

        np.testing.assert_allclose(
            observed['transformed'],
            np.arcsinh(np.array([[2, 4, 7], [6.8, 10.12, 9]]) / 2),
        )
        self.assertEqual(
            observed['kwargs'],
            {
                'cols_to_use': ['A', 'B'],
                'n_clusters': 20,
                'xdim': 2,
                'ydim': 3,
                'rlen': 4,
            },
        )
        filename = next(name for name in os.listdir(self.temp.name) if name.endswith('.fcs'))
        data = flowio.FlowData(os.path.join(self.temp.name, filename))
        names = [data.text[f'p{i}n'] for i in range(1, data.channel_count + 1)]
        events = np.array(data.events).reshape(data.event_count, data.channel_count)
        self.assertEqual(
            names,
            ['A', 'B', 'event_nr', 'FlowSOM_clusters', 'FlowSOM_metaclusters', 'sample_id'],
        )
        np.testing.assert_allclose(events[:, :3], [[2, 4, 7], [6.8, 10.12, 9]])
        np.testing.assert_array_equal(events[:, names.index('FlowSOM_metaclusters')], [3, 19])
        np.testing.assert_array_equal(events[:, names.index('sample_id')], [1, 2])


if __name__ == '__main__':
    unittest.main()

import contextlib
import io
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import flowio
import numpy as np
import pandas as pd
from anndata import AnnData

import uncomp_pop_csv


class UncompPopulationCsvTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.input_path = os.path.join(self.temp.name, 'input')
        self.map_path = os.path.join(self.temp.name, 'mapping')
        self.output_path = os.path.join(self.temp.name, 'output')
        os.mkdir(self.input_path)
        os.mkdir(self.map_path)
        self.config = {
            'path_unsup_training': self.input_path,
            'path_models': self.map_path,
            'save_path_concat': self.output_path,
            'csv_out_english': False,
        }

    def write_fcs(self, name, values, names=('A', 'B', 'event_nr')):
        with open(os.path.join(self.input_path, name), 'wb') as file:
            flowio.create_fcs(
                file, np.asarray(values).ravel().tolist(), list(names),
                metadata_dict={'SPILLOVER': '2,A,B,1,0.5,0,1'},
            )

    def write_assignments(self, contents):
        with open(os.path.join(self.map_path, 'pop_assign.csv'), 'w', encoding='utf-8') as file:
            file.write(contents)

    def test_raw_values_natural_sample_order_and_nonzero_populations(self):
        self.write_fcs('sample2.fcs', [[10.5, 20.25, 7], [30, 40, 8], [50, 60, 9]])
        self.write_fcs('sample10.fcs', [[70, 80, 7], [90, 100, 8]])
        self.write_assignments(
            'sample_idx;event_nr;population\n200;7;2\n10;7;1\n10;8;0\n200;99;3\n'
        )
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            output_file = uncomp_pop_csv.export_uncompensated_populations(self.config)
        with open(output_file, encoding='utf-8') as file:
            self.assertIn('10,5;20,25;7,0;1;1,0', file.read())
        df = pd.read_csv(output_file, sep=';', decimal=',')
        self.assertEqual(df.columns.tolist(), ['A', 'B', 'event_nr', 'sample_idx', 'population'])
        np.testing.assert_array_equal(df.to_numpy(), [[10.5, 20.25, 7, 1, 1], [70, 80, 7, 2, 2]])
        self.assertIn('sample2.fcs: 1 events have no population assignment', output.getvalue())
        self.assertIn('1 assignment rows did not match', output.getvalue())
        summary_path = os.path.splitext(output_file)[0] + '.txt'
        with open(summary_path, encoding='utf-8') as file:
            summary = file.read()
        self.assertIn(f'Output CSV: {output_file}\n', summary)
        self.assertIn('Exported events: 2\n', summary)
        self.assertIn('Events with missing assignments: 2\n', summary)
        self.assertIn('Assignment rows without a matching input event: 1\n', summary)
        self.assertIn(
            'sample2.fcs: sample_idx=1, input events=3, exported events=1, '
            'events with missing assignments=1\n', summary
        )
        self.assertIn(
            'sample10.fcs: sample_idx=2, input events=2, exported events=1, '
            'events with missing assignments=1\n', summary
        )
        self.assertEqual(summary.count("  channels: ['A', 'B', 'event_nr']\n"), 2)

    def test_lmd_uses_lmd_loader_and_english_export(self):
        open(os.path.join(self.input_path, 'sample.lmd'), 'wb').close()
        self.write_assignments('sample_idx,event_nr,population\n10,7,3\n')
        self.config['csv_out_english'] = True
        adata = AnnData(
            X=np.array([[1.5, 2.5, 7]]),
            var=pd.DataFrame(index=['A', 'B', 'event_nr']),
            uns={'filename': 'sample.lmd'},
        )
        with patch('preprocess_fcs.add_pns_to_fcs30', return_value=SimpleNamespace(
            anndata_list_=[adata]
        )) as loader:
            output = uncomp_pop_csv.export_uncompensated_populations(self.config)
        loader.assert_called_once_with(
            data_path=self.input_path, lmd_fns=['sample.lmd'],
            save_path=self.output_path, verbosity=1,
        )
        np.testing.assert_array_equal(pd.read_csv(output).to_numpy(), [[1.5, 2.5, 7, 1, 3]])

    def test_missing_event_number_and_conflicting_channels_rejected(self):
        self.write_assignments('sample_idx,event_nr,population\n1,7,1\n')
        self.write_fcs('one.fcs', [[1, 2]], names=('A', 'B'))
        with self.assertRaisesRegex(ValueError, 'event_nr is required'):
            uncomp_pop_csv.export_uncompensated_populations(self.config)
        self.write_fcs('one.fcs', [[1, 2, 7, 4]], names=('A', 'B', 'event_nr', 'population'))
        with self.assertRaisesRegex(ValueError, 'reserved output columns'):
            uncomp_pop_csv.export_uncompensated_populations(self.config)
        self.write_fcs('one.fcs', [[1, 2, 7, 4]], names=('A', 'B', 'event_nr', 'sample_idx'))
        with self.assertRaisesRegex(ValueError, 'sample_idx and population are reserved'):
            uncomp_pop_csv.export_uncompensated_populations(self.config)

    def test_existing_sample_id_is_preserved(self):
        self.write_assignments('sample_idx,event_nr,population\n1,7,3\n')
        self.write_fcs('one.fcs', [[1, 2, 7, 42]], names=('A', 'B', 'event_nr', 'sample_id'))
        output = uncomp_pop_csv.export_uncompensated_populations(self.config)
        data = pd.read_csv(output, sep=';', decimal=',')
        self.assertEqual(data[['sample_id', 'sample_idx']].values.tolist(), [[42, 1]])

    def test_duplicate_events_and_different_channels_rejected(self):
        self.write_assignments('sample_idx,event_nr,population\n1,7,1\n2,7,2\n')
        self.write_fcs('one.fcs', [[1, 2, 7], [3, 4, 7]])
        with self.assertRaisesRegex(ValueError, 'event_nr must contain unique'):
            uncomp_pop_csv.export_uncompensated_populations(self.config)
        self.write_fcs('one.fcs', [[1, 2, 7]])
        self.write_fcs('two.fcs', [[1, 2, 7, 9]], names=('A', 'B', 'event_nr', 'extra'))
        with self.assertRaisesRegex(ValueError, 'channel names do not match'):
            uncomp_pop_csv.export_uncompensated_populations(self.config)

    def test_no_nonzero_assignments_exports_empty_table(self):
        self.write_fcs('one.fcs', [[1, 2, 7]])
        self.write_assignments('sample_idx,event_nr,population\n1,7,0\n')
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = uncomp_pop_csv.export_uncompensated_populations(self.config)
        self.assertTrue(pd.read_csv(result, sep=';', decimal=',').empty)
        self.assertIn('no events with nonzero population assignments', output.getvalue())

    def test_main_reads_yaml_and_exports(self):
        self.write_fcs('one.fcs', [[1, 2, 7]])
        self.write_assignments('sample_idx,event_nr,population\n1,7,1\n')
        with patch('yaml.safe_load', return_value=self.config):
            uncomp_pop_csv.main()
        self.assertEqual(len(os.listdir(self.output_path)), 2)


if __name__ == '__main__':
    unittest.main()

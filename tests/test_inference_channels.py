import contextlib
import csv
import io
import os
import runpy
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import flowio
from anndata import AnnData
from flagx.io import FlowDataManager, export_to_fcs


SCRIPT = os.path.join(os.path.dirname(__file__), '..', 'fcs_inference_w_calc.py')


class InferenceChannelTests(unittest.TestCase):
    def run_inference(self, directory, config, lmd_loader=None, actual_export=False):
        for name in ('som_classifier.pkl', 'mlp_classifier.pkl'):
            open(os.path.join(directory, name), 'w').close()

        with patch('yaml.safe_load', return_value=config), \
                patch('flagx.gating.SOMClassifier') as som, \
                patch('flagx.gating.MLPClassifier') as mlp, \
                patch('flagx.io.export_to_fcs', wraps=export_to_fcs if actual_export else None) as export, \
                patch('import_lmd_stubb.add_pns_to_fcs30', side_effect=lmd_loader):
            som.load.return_value.predict.side_effect = lambda x: np.ones(len(x), dtype=int)
            mlp.load.return_value.predict.side_effect = lambda x: np.ones(len(x), dtype=int)
            runpy.run_path(SCRIPT, run_name='__main__')
            return export.call_args_list, mlp.load.return_value.predict.call_args_list

    def config(self, directory):
        return {
            'path_inference': os.path.join(directory, 'input'),
            'path_models': directory,
            'save_path_inference': directory,
            'delete_channels': ['drop', 'unused', 'drop'],
            'harmonize_channels': True,
            'all_channels': ['A', 'B'],
            'trainchannels': ['A', 'B'],
            'size_per_sample': 10,
            'max_rows_per_batch': 3,
            'SOM_dim': [2, 2],
            'SOM_epochs': 1,
            'val_range': [0, 1000],
            'trafo_arcsinh': True,
            'arcsinh_div': 1,
            'multiply_FSSS': False,
            'upscale_val': {},
            'calcTSNE': False,
            'show_SOM': False,
            'calcchannels': ['B'],
            'calc_populations': None,
        }

    def summary(self, directory):
        names = [name for name in os.listdir(directory) if name.startswith('fcs_inference_')]
        self.assertEqual(len(names), 1)
        with open(os.path.join(directory, names[0]), encoding='utf-8') as f:
            return f.read()

    def test_multiple_batches_harmonize_before_prediction_statistics_and_export(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            os.mkdir(config['path_inference'])
            for name, columns in (
                ('one.csv', {'drop': [9, 9], 'old_a': [1, 2], 'old_b': [3, 4]}),
                ('two.csv', {'different_a': [5, 6], 'different_b': [7, 8]}),
                ('three.csv', {'drop': [9, 9], 'third_a': [11, 12], 'third_b': [13, 14]}),
            ):
                pd.DataFrame(columns).to_csv(os.path.join(config['path_inference'], name), index=False)
            exports, predictions = self.run_inference(directory, config)

            self.assertEqual(len(exports), 2)
            self.assertEqual(len(predictions), 2)
            samples = [adata for call in exports for adata in call.kwargs['data_list']]
            self.assertEqual([adata.uns['filename'] for adata in samples], ['one.csv', 'three.csv', 'two.csv'])
            for adata in samples:
                self.assertEqual(list(adata.var_names), ['A', 'B'])
            np.testing.assert_array_equal(samples[0].layers['no_trafo'], [[1, 3], [2, 4]])
            np.testing.assert_array_equal(samples[1].layers['no_trafo'], [[11, 13], [12, 14]])
            np.testing.assert_allclose(predictions[0].args[0], np.arcsinh([[1, 3], [2, 4], [11, 13], [12, 14]]))
            summary = self.summary(directory)
            self.assertEqual(summary.count('"deleted_channels":'), 1)
            self.assertIn('"deleted_channels": [\'drop\']\n', summary)
            # Pre-existing: test expects substring but output includes event counts
            self.assertIn('two.csv (2 events)\n"original channels": [\'different_a\', \'different_b\']', summary)
            self.assertIn('"harmonized channels": [\'A\', \'B\']', summary)
            # Pre-existing: results file is named pop_calc_results_, not df_calc_results_
            result_file = next(name for name in os.listdir(directory) if name.startswith('pop_calc_results_'))
            results = pd.read_csv(os.path.join(directory, result_file), sep=';', decimal=',')
            self.assertEqual(dict(zip(results['sample'], results['mlp_1_B_median'])),
                             {'one.csv': 3.5, 'three.csv': 13.5, 'two.csv': 7.5})

    def test_disabled_harmonization_retains_names_and_reports_no_deletions(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            config.update(delete_channels=['absent'], harmonize_channels=False, all_channels=None)
            os.mkdir(config['path_inference'])
            pd.DataFrame({'A': [1, 2], 'B': [3, 4]}).to_csv(
                os.path.join(config['path_inference'], 'one.csv'), index=False
            )
            exports, _ = self.run_inference(directory, config)
            self.assertEqual(list(exports[0].kwargs['data_list'][0].var_names), ['A', 'B'])
            summary = self.summary(directory)
            self.assertIn('"deleted_channels": none\n', summary)
            self.assertNotIn('"original channels":', summary)
            self.assertNotIn('"harmonized channels":', summary)

    def test_lmd_loader_data_are_prepared(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            os.mkdir(config['path_inference'])
            open(os.path.join(config['path_inference'], 'sample.lmd'), 'w').close()
            fdm = FlowDataManager(data_file_names=['sample.lmd'], data_file_path=config['path_inference'])
            spill = pd.DataFrame(
                [[1.0, 0.5], [0.0, 1.0]],
                index=['drop', 'old_a'], columns=['drop', 'old_a'],
            )
            fdm.anndata_list_ = [AnnData(
                X=np.array([[9., 1., 3.], [9., 2., 4.]]),
                var=pd.DataFrame(index=['drop', 'old_a', 'old_b']),
                uns={'filename': 'sample.lmd', 'meta': {'spill': spill}},
            )]
            exports, _ = self.run_inference(directory, config, lmd_loader=lambda **kwargs: fdm)
            result = exports[0].kwargs['data_list'][0]
            self.assertEqual(list(result.var_names), ['A', 'B'])
            np.testing.assert_array_equal(result.layers['no_trafo'], [[-3.5, 3], [-2.5, 4]])
            self.assertIn('"deleted_channels": [\'drop\']', self.summary(directory))

    def test_uncompensated_data_used_for_all_batches_predictions_statistics_and_export(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            config.update(train_uncomp=True, max_rows_per_batch=3, calcchannels=['A'])
            os.mkdir(config['path_inference'])
            for name in ('one.lmd', 'two.lmd', 'three.lmd'):
                open(os.path.join(config['path_inference'], name), 'w').close()

            def load_lmd(data_path, lmd_fns, verbosity):
                filename = lmd_fns[0]
                fdm = FlowDataManager(data_file_names=[filename], data_file_path=data_path)
                spill = pd.DataFrame(
                    [[1.0, 0.5], [0.0, 1.0]],
                    index=['drop', 'old_a'], columns=['drop', 'old_a'],
                )
                fdm.anndata_list_ = [AnnData(
                    X=np.array([[9., 1., 3.], [9., 2., 4.]]),
                    var=pd.DataFrame(index=['drop', 'old_a', 'old_b']),
                    uns={'filename': filename, 'meta': {'spill': spill}},
                )]
                return fdm

            with patch.object(FlowDataManager, 'sample_wise_compensation', autospec=True) as compensate:
                exports, predictions = self.run_inference(
                    directory, config, lmd_loader=load_lmd, actual_export=True
                )
            compensate.assert_not_called()
            self.assertEqual(len(exports), 2)
            for call, prediction in zip(exports, predictions):
                samples = call.kwargs['data_list']
                for sample in samples:
                    np.testing.assert_array_equal(sample.layers['no_trafo'], [[1, 3], [2, 4]])
                raw = np.concatenate([sample.layers['no_trafo'] for sample in samples])
                np.testing.assert_allclose(prediction.args[0], np.arcsinh(raw))
            result_file = next(name for name in os.listdir(directory) if name.startswith('pop_calc_results_'))
            results = pd.read_csv(os.path.join(directory, result_file), sep=';', decimal=',')
            self.assertEqual(list(results['mlp_1_A_median']), [1.5, 1.5, 1.5])
            self.assertIn('"inference with uncompensated data": True\n', self.summary(directory))

    def test_spillover_export_and_comparison_across_batches(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            config.update(train_uncomp=True, delete_channels=['drop'], harmonize_channels=True,
                          all_channels=['X', 'Y'], trainchannels=['X', 'Y'], calcchannels=['X'])
            os.mkdir(config['path_inference'])
            for name, spill in (
                ('one.fcs', '3,drop,A,B,1,0,0,0,1,0.5,0,0,1'),
                ('three.fcs', '3,drop,A,B,1,0,0,0,1,0.5,0,0,1'),
                ('two.fcs', '3,drop,A,B,1,0,0,0,1,0.25,0,0,1'),
            ):
                with open(os.path.join(config['path_inference'], name), 'wb') as output:
                    flowio.create_fcs(output, [9, 10, 20, 9, 30, 40], ['drop', 'A', 'B'],
                                      metadata_dict={'spillover': spill})
            console = io.StringIO()
            with contextlib.redirect_stdout(console):
                self.run_inference(directory, config, actual_export=True)
            output_files = sorted(name for name in os.listdir(directory) if name.endswith('.fcs'))
            self.assertEqual(len(output_files), 2)
            for name in output_files:
                data = flowio.FlowData(os.path.join(directory, name))
                self.assertEqual(data.text['spillover'], '2,X,Y,1.0,0.5,0.0,1.0')
                self.assertEqual(data.pnn_labels, ['X', 'Y', 'pred_som', 'pred_mlp', 'sample_id'])
                events = np.array(data.events).reshape(data.event_count, data.channel_count)
                np.testing.assert_array_equal(events[:, :2], [[10, 20], [30, 40]] * (data.event_count // 2))
                np.testing.assert_array_equal(events[:, 2:4], 50)
            self.assertIn('two.fcs differ from first file one.fcs', console.getvalue())
            comparison = next(name for name in os.listdir(directory) if name.startswith('spillover_matrix_comparison_'))
            with open(os.path.join(directory, comparison), newline='', encoding='utf-8') as file:
                rows = list(csv.reader(file))
            self.assertIn(['File: one.fcs'], rows)
            self.assertIn(['File: two.fcs'], rows)
            self.assertNotIn(['File: three.fcs'], rows)
            self.assertIn(['A', '0.0', '1.0', '0.25'], rows)
            self.assertIn('"files with different spillover matrices": [\'two.fcs\']', self.summary(directory))
            self.assertIn('"spillover matrix export batches": [1, 2]', self.summary(directory))

    def test_missing_or_zero_first_spillover_and_compensated_export(self):
        for first_spill, train_uncomp in (
            (None, True), ('2,A,B,0,0,0,0', True), ('2,A,B,1,0.5,0,1', False)
        ):
            with self.subTest(first_spill=first_spill, train_uncomp=train_uncomp), \
                    tempfile.TemporaryDirectory() as directory:
                config = self.config(directory)
                config.update(train_uncomp=train_uncomp, delete_channels=[], harmonize_channels=False,
                              trainchannels=['A', 'B'])
                os.mkdir(config['path_inference'])
                for name, spill in (('one.fcs', first_spill), ('two.fcs', '2,A,B,1,0.5,0,1')):
                    metadata = {} if spill is None else {'spillover': spill}
                    with open(os.path.join(config['path_inference'], name), 'wb') as output:
                        flowio.create_fcs(output, [10, 20, 30, 40], ['A', 'B'], metadata_dict=metadata)
                self.run_inference(directory, config, actual_export=True)
                name = next(name for name in os.listdir(directory) if name.endswith('.fcs'))
                data = flowio.FlowData(os.path.join(directory, name))
                self.assertNotIn('spillover', data.text)
                self.assertIn('"spillover matrix exported": False', self.summary(directory))
                comparisons = [name for name in os.listdir(directory) if name.startswith('spillover_matrix_comparison_')]
                self.assertEqual(bool(comparisons), first_spill != '2,A,B,1,0.5,0,1')

    def test_same_spillover_values_with_different_channel_names_not_reported_as_different(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            config.update(train_uncomp=True, delete_channels=[], harmonize_channels=True,
                          all_channels=['A', 'B'], trainchannels=['A', 'B'])
            os.mkdir(config['path_inference'])
            for name, channels in (('one.fcs', ['A', 'B']), ('two.fcs', ['C', 'D'])):
                with open(os.path.join(config['path_inference'], name), 'wb') as output:
                    flowio.create_fcs(output, [10, 20, 30, 40], channels,
                                      metadata_dict={'spillover': f'2,{channels[0]},{channels[1]},1,0.5,0,1'})
            console = io.StringIO()
            with contextlib.redirect_stdout(console):
                self.run_inference(directory, config, actual_export=True)
            self.assertNotIn('differ', console.getvalue())
            self.assertIn('All spillover matrices match', console.getvalue())
            comparisons = [name for name in os.listdir(directory) if name.startswith('spillover_matrix_comparison_')]
            self.assertEqual(len(comparisons), 0)
            self.assertIn('"files with different spillover matrices": []', self.summary(directory))

    def test_differently_sized_spillover_matrices_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            config.update(train_uncomp=True, delete_channels=[], harmonize_channels=False,
                          trainchannels=['A', 'B'])
            os.mkdir(config['path_inference'])
            for name, spill in (('one.fcs', '1,A,1'), ('two.fcs', '2,A,B,1,0,0,1')):
                with open(os.path.join(config['path_inference'], name), 'wb') as output:
                    flowio.create_fcs(output, [10, 20, 30, 40], ['A', 'B'],
                                      metadata_dict={'spillover': spill})
            self.run_inference(directory, config, actual_export=True)
            self.assertIn('"files with different spillover matrices": [\'two.fcs\']', self.summary(directory))

    def test_deleted_spill_channel_is_not_reintroduced_by_harmonization(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            config.update(train_uncomp=True, delete_channels=['drop'], all_channels=['drop', 'B'],
                          trainchannels=['drop', 'B'])
            os.mkdir(config['path_inference'])
            with open(os.path.join(config['path_inference'], 'one.fcs'), 'wb') as output:
                flowio.create_fcs(output, [9, 10, 20, 9, 30, 40], ['drop', 'A', 'B'],
                                  metadata_dict={'spillover': '1,drop,1'})
            self.run_inference(directory, config, actual_export=True)
            name = next(name for name in os.listdir(directory) if name.endswith('.fcs'))
            self.assertNotIn('spillover', flowio.FlowData(os.path.join(directory, name)).text)
            self.assertIn('"spillover matrix exported": False', self.summary(directory))

    def test_channel_count_mismatch_fails_with_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            os.mkdir(config['path_inference'])
            pd.DataFrame({'only': [1, 2]}).to_csv(
                os.path.join(config['path_inference'], 'bad.csv'), index=False
            )
            with self.assertRaisesRegex(ValueError, "bad.csv.*1 channels.*2 names"):
                self.run_inference(directory, config)

    def test_downsampling_applies_per_file_to_predictions_statistics_and_export(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            config.update(size_per_sample=3, max_rows_per_batch=4)
            os.mkdir(config['path_inference'])
            for name, count in (('one.csv', 7), ('two.csv', 3), ('three.csv', 2)):
                pd.DataFrame({'A': np.arange(count), 'B': np.arange(count) + 10}).to_csv(
                    os.path.join(config['path_inference'], name), index=False
                )
            exports, predictions = self.run_inference(directory, config)

            self.assertEqual(len(exports), 2)
            samples = [adata for call in exports for adata in call.kwargs['data_list']]
            self.assertEqual({adata.uns['filename']: adata.n_obs for adata in samples},
                             {'one.csv': 3, 'two.csv': 3, 'three.csv': 2})
            by_filename = {adata.uns['filename']: adata for adata in samples}
            np.testing.assert_array_equal(by_filename['two.csv'].layers['no_trafo'], [[0, 10], [1, 11], [2, 12]])
            np.testing.assert_array_equal(by_filename['three.csv'].layers['no_trafo'], [[0, 10], [1, 11]])
            for call, prediction in zip(exports, predictions):
                data = call.kwargs['data_list']
                raw = np.concatenate([adata.layers['no_trafo'] for adata in data])
                np.testing.assert_allclose(prediction.args[0], np.arcsinh(raw))
            # Pre-existing: results file is named pop_calc_results_, not df_calc_results_
            result_file = next(name for name in os.listdir(directory) if name.startswith('pop_calc_results_'))
            results = pd.read_csv(os.path.join(directory, result_file), sep=';', decimal=',')
            self.assertEqual(dict(zip(results['sample'], results['mlp_1'])),
                             {'one.csv': 3, 'two.csv': 3, 'three.csv': 2})
            for _, row in results.iterrows():
                retained = by_filename[row['sample']].layers['no_trafo']
                self.assertEqual(row['mlp_1_B_median'], np.median(retained[:, 1]))
            self.assertIn('"large samples downsampled to": 3\n', self.summary(directory))

    def test_batching_and_compensation_use_downsampled_events(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            config.update(size_per_sample=2, max_rows_per_batch=5)
            os.mkdir(config['path_inference'])
            for name in ('one.csv', 'two.csv', 'three.csv', 'four.csv'):
                pd.DataFrame({'A': np.arange(9), 'B': np.arange(9) + 10}).to_csv(
                    os.path.join(config['path_inference'], name), index=False
                )
            compensate = FlowDataManager.sample_wise_compensation
            observed_counts = []

            def record_compensation(manager):
                observed_counts.append([adata.n_obs for adata in manager.anndata_list_])
                return compensate(manager)

            with patch.object(FlowDataManager, 'sample_wise_compensation', autospec=True,
                              side_effect=record_compensation):
                exports, predictions = self.run_inference(directory, config)
            self.assertEqual(observed_counts, [[2, 2, 2], [2]])
            self.assertEqual([len(call.kwargs['data_list']) for call in exports], [3, 1])
            self.assertEqual([len(call.args[0]) for call in predictions], [6, 2])
            self.assertIn('"processed in" 2 "batches"', self.summary(directory))


if __name__ == '__main__':
    unittest.main()

import os
import random
import tempfile
import unittest
from io import StringIO

import flowio
import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

import check_input
import export_from_h5ad


class ExportH5adTests(unittest.TestCase):
    def make_input(self, input_dir, matrix, obs):
        os.mkdir(input_dir)
        AnnData(
            X=matrix,
            obs=obs,
            var=pd.DataFrame(index=['A', 'B']),
        ).write_h5ad(os.path.join(input_dir, 'input.h5ad'))

    def test_selection_export_and_category_numbers_for_dense_and_sparse(self):
        for use_sparse in (False, True):
            with self.subTest(sparse=use_sparse), tempfile.TemporaryDirectory() as directory:
                input_dir = os.path.join(directory, 'input')
                output_dir = os.path.join(directory, 'output')
                obs = pd.DataFrame({
                    'sample_id': ['s1', 's1', 's2', 's3', 's4'],
                    'category': pd.Categorical(
                        ['NORMAL-PB', 'NORMAL-PB', 'NORMAL-PB', 'AML-PB', 'other'],
                        categories=['unused', 'NORMAL-PB', 'AML-PB', 'other'],
                    ),
                    'modality': ['WDF'] * 5,
                    'machine': pd.Categorical(
                        ['M1', 'M1', 'M1', 'M2', 'M2'],
                        categories=['unused', 'M2', 'M1'],
                    ),
                }, index=['c1', 'c2', 'c3', 'c4', 'c5'])
                matrix = np.array([[1.5, 2], [3.5, 4], [5.5, 6], [7.5, 8], [9.5, 10]])
                self.make_input(input_dir, sparse.csr_matrix(matrix) if use_sparse else matrix, obs)
                report = StringIO()
                check_input.h5ad_details(os.path.join(input_dir, 'input.h5ad'), report)

                summary = export_from_h5ad.export_samples(
                    input_dir, output_dir, ['normal-pb', 'AML-PB', 'absent'], 1, random.Random(1)
                )

                self.assertRegex(report.getvalue(), r'2\s+NORMAL-PB\s+2\n\s*3\s+AML-PB\s+1')
                self.assertRegex(report.getvalue(), r'1\s+unused\s+0\n\s*2\s+M2\s+2\n\s*3\s+M1\s+2')
                with open(os.path.join(output_dir, 'WDF-sample_s1_NORMAL-PB.csv'), encoding='utf-8') as f:
                    self.assertEqual(f.read(), 'A;B;category;machine\n1,5;2,0;2;3\n3,5;4,0;2;3\n')
                with open(os.path.join(output_dir, 'WDF-sample_s3_AML-PB.csv'), encoding='utf-8') as f:
                    self.assertEqual(f.read(), 'A;B;category;machine\n7,5;8,0;3;2\n')
                with open(summary, encoding='utf-8') as f:
                    text = f.read()
                self.assertIn('normal-pb -> NORMAL-PB, M1: 2, 1', text)
                self.assertIn('normal-pb -> NORMAL-PB, M2: 0, 0', text)
                self.assertIn('absent, M1: 0, 0', text)
                self.assertIn('Machine numbers (same as check_input):\n1\tunused\n2\tM2\n3\tM1\n', text)
                exported_files = [
                    name for name in os.listdir(output_dir)
                    if name.startswith('exported_files_') and name.endswith('.csv')
                ]
                self.assertEqual(len(exported_files), 1)
                exported_path = os.path.join(output_dir, exported_files[0])
                with open(exported_path, encoding='utf-8') as f:
                    exported_text = f.read()
                self.assertIn(
                    'sample_id;category;machine;file;observations\n',
                    exported_text,
                )
                self.assertIn(
                    's1;NORMAL-PB;M1;WDF-sample_s1_NORMAL-PB.csv;2',
                    exported_text,
                )
                self.assertIn(
                    's3;AML-PB;M2;WDF-sample_s3_AML-PB.csv;1',
                    exported_text,
                )
                self.assertNotIn('Exported samples', text)
                self.assertEqual(len([name for name in os.listdir(output_dir) if name.endswith('.csv')]), 3)

    def test_missing_machine_column_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            input_dir = os.path.join(directory, 'input')
            output_dir = os.path.join(directory, 'output')
            obs = pd.DataFrame({
                'sample_id': ['s1'], 'category': ['normal-pb'], 'modality': ['WDF'],
            }, index=['c1'])
            self.make_input(input_dir, np.array([[1.5, 2]]), obs)
            with self.assertRaisesRegex(ValueError, 'Missing required obs columns: machine'):
                export_from_h5ad.export_samples(input_dir, output_dir, ['normal-pb'], 10)

    def test_fcs_output_preserves_channels_values_and_export_list(self):
        for use_sparse in (False, True):
            with self.subTest(sparse=use_sparse), tempfile.TemporaryDirectory() as directory:
                input_dir = os.path.join(directory, 'input')
                output_dir = os.path.join(directory, 'output')
                obs = pd.DataFrame({
                    'sample_id': ['s1', 's1'],
                    'category': ['A', 'A'],
                    'modality': ['WDF', 'WDF'],
                    'machine': ['M1', 'M1'],
                }, index=['c1', 'c2'])
                matrix = np.array([[1.5, -2.25], [3.5, 4.25]])
                self.make_input(input_dir, sparse.csr_matrix(matrix) if use_sparse else matrix, obs)

                export_from_h5ad.export_samples(
                    input_dir, output_dir, ['A'], 1, selected_machines=['M1'],
                    fcs_output=True, val_range=[0, 1000],
                )

                filename = 'WDF-sample_s1_A.fcs'
                fcs = flowio.FlowData(os.path.join(output_dir, filename))
                self.assertEqual(
                    [fcs.text[f'p{i}n'] for i in range(1, fcs.channel_count + 1)],
                    ['A', 'B', 'category', 'machine'],
                )
                self.assertEqual([fcs.text[f'p{i}r'] for i in range(1, 5)], ['1000'] * 4)
                np.testing.assert_array_equal(
                    np.asarray(fcs.events).reshape(fcs.event_count, fcs.channel_count),
                    [[1.5, -2.25, 1, 1], [3.5, 4.25, 1, 1]],
                )
                self.assertFalse(os.path.exists(os.path.join(output_dir, 'WDF-sample_s1_A.csv')))
                export_lists = [name for name in os.listdir(output_dir) if name.startswith('exported_files_')]
                self.assertEqual(len(export_lists), 1)
                exported = pd.read_csv(os.path.join(output_dir, export_lists[0]), sep=';', decimal=',')
                self.assertEqual(exported.iloc[0]['file'], filename)
                self.assertEqual(exported.iloc[0]['observations'], 2)

    def test_existing_fcs_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            input_dir = os.path.join(directory, 'input')
            output_dir = os.path.join(directory, 'output')
            obs = pd.DataFrame({
                'sample_id': ['s1'], 'category': ['A'], 'modality': ['WDF'], 'machine': ['M1'],
            }, index=['c1'])
            self.make_input(input_dir, np.zeros((1, 2)), obs)
            os.mkdir(output_dir)
            path = os.path.join(output_dir, 'WDF-sample_s1_A.fcs')
            with open(path, 'wb') as f:
                f.write(b'existing')
            with self.assertRaises(FileExistsError):
                export_from_h5ad.export_samples(
                    input_dir, output_dir, ['A'], 1, fcs_output=True, val_range=[0, 256]
                )
            with open(path, 'rb') as f:
                self.assertEqual(f.read(), b'existing')

    def test_fcs_output_requires_valid_range(self):
        for value in (None, [], [0, 0]):
            with self.subTest(val_range=value), self.assertRaisesRegex(ValueError, 'val_range'):
                export_from_h5ad.export_samples(
                    'unused', 'unused', ['A'], 1, fcs_output=True, val_range=value
                )

    def test_machine_channel_collision_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            input_dir = os.path.join(directory, 'input')
            os.mkdir(input_dir)
            obs = pd.DataFrame({
                'sample_id': ['s1'], 'category': ['A'], 'modality': ['WDF'], 'machine': ['M1'],
            }, index=['c1'])
            AnnData(X=np.zeros((1, 1)), obs=obs, var=pd.DataFrame(index=['machine'])).write_h5ad(
                os.path.join(input_dir, 'input.h5ad')
            )
            with self.assertRaisesRegex(ValueError, "must not contain 'category' or 'machine'"):
                export_from_h5ad.export_samples(input_dir, os.path.join(directory, 'out'), ['A'], 10)

    def test_numeric_machine_values_follow_report_numbering(self):
        with tempfile.TemporaryDirectory() as directory:
            input_dir = os.path.join(directory, 'input')
            output_dir = os.path.join(directory, 'output')
            obs = pd.DataFrame({
                'sample_id': ['s1', 's1', 's2'],
                'category': ['A', 'A', 'A'],
                'modality': ['WDF', 'WDF', 'WDF'],
                'machine': [20.0, 20.0, 10.0],
            }, index=['c1', 'c2', 'c3'])
            self.make_input(input_dir, np.zeros((3, 2)), obs)
            report = StringIO()
            check_input.h5ad_details(os.path.join(input_dir, 'input.h5ad'), report)
            export_from_h5ad.export_samples(input_dir, output_dir, ['A'], 10)
            self.assertRegex(report.getvalue(), r'1\s+10\.0\s+1\n\s*2\s+20\.0\s+1')
            with open(os.path.join(output_dir, 'WDF-sample_s1_A.csv'), encoding='utf-8') as f:
                self.assertEqual(f.read(), 'A;B;category;machine\n0,0;0,0;1;2\n0,0;0,0;1;2\n')

    def test_rejects_mixed_or_missing_machine_metadata(self):
        for machine_values in (['M1', 'M2'], ['M1', None], [None, None]):
            with self.subTest(machines=machine_values), tempfile.TemporaryDirectory() as directory:
                input_dir = os.path.join(directory, 'input')
                output_dir = os.path.join(directory, 'output')
                obs = pd.DataFrame({
                    'sample_id': ['s1', 's1'],
                    'category': ['A', 'A'],
                    'modality': ['WDF', 'WDF'],
                    'machine': pd.Categorical(machine_values, categories=['M1', 'M2']),
                }, index=['c1', 'c2'])
                self.make_input(input_dir, np.zeros((2, 2)), obs)
                with self.assertRaisesRegex(ValueError, 'missing or multiple machines'):
                    export_from_h5ad.export_samples(
                        input_dir, output_dir, ['A'], 10, selected_machines=['M1']
                    )
                self.assertFalse(os.path.exists(output_dir))

    def test_limits_each_category_machine_and_skips_missing_combinations(self):
        with tempfile.TemporaryDirectory() as directory:
            input_dir = os.path.join(directory, 'input')
            output_dir = os.path.join(directory, 'output')
            obs = pd.DataFrame({
                'sample_id': ['s1', 's2', 's3', 's4', 's5', 's6', 's7'],
                'category': ['A', 'A', 'A', 'A', 'B', 'B', 'A'],
                'modality': ['WDF'] * 7,
                'machine': ['M1', 'M1', 'M2', 'M2', 'M1', 'M1', 'M3'],
            }, index=[f'c{i}' for i in range(7)])
            self.make_input(input_dir, np.zeros((7, 2)), obs)
            summary = export_from_h5ad.export_samples(
                input_dir, output_dir, ['A', 'B', 'absent'], 1, random.Random(1),
                selected_machines=['M1', 'M2', 'missing'],
            )
            with open(summary, encoding='utf-8') as f:
                text = f.read()
            self.assertIn('A, M1: 2, 1', text)
            self.assertIn('A, M2: 2, 1', text)
            self.assertIn('B, M1: 2, 1', text)
            self.assertIn('B, M2: 0, 0', text)
            self.assertIn('A, missing: 0, 0', text)
            self.assertIn('absent, M1: 0, 0', text)
            exported_files = [
                name for name in os.listdir(output_dir)
                if name.startswith('exported_files_') and name.endswith('.csv')
            ]
            exported = pd.read_csv(os.path.join(output_dir, exported_files[0]), sep=';', decimal=',')
            self.assertEqual(len(exported), 3)
            self.assertEqual(
                set(zip(exported['category'], exported['machine'])),
                {('A', 'M1'), ('A', 'M2'), ('B', 'M1')},
            )
            self.assertNotIn('s7', exported['sample_id'].tolist())

            other_output = os.path.join(directory, 'other_output')
            other_summary = export_from_h5ad.export_samples(
                input_dir, other_output, ['A', 'B'], 3, random.Random(1),
                selected_machines=['M1', 'M2'],
            )
            with open(other_summary, encoding='utf-8') as f:
                other_text = f.read()
            self.assertIn('A, M1: 2, 2', other_text)
            self.assertIn('A, M2: 2, 2', other_text)
            self.assertIn('B, M1: 2, 2', other_text)
            self.assertEqual(len([name for name in os.listdir(other_output) if name.endswith('.csv')]), 7)

    def test_zero_limit_produces_empty_export_list(self):
        with tempfile.TemporaryDirectory() as directory:
            input_dir = os.path.join(directory, 'input')
            output_dir = os.path.join(directory, 'output')
            obs = pd.DataFrame({
                'sample_id': ['s1'], 'category': ['A'], 'modality': ['WDF'], 'machine': ['M1'],
            }, index=['c1'])
            self.make_input(input_dir, np.zeros((1, 2)), obs)
            summary = export_from_h5ad.export_samples(
                input_dir, output_dir, ['A'], 0, selected_machines=['M1']
            )
            with open(summary, encoding='utf-8') as f:
                self.assertIn('A, M1: 1, 0', f.read())
            csv_files = [name for name in os.listdir(output_dir) if name.endswith('.csv')]
            self.assertEqual(len(csv_files), 1)
            exported = pd.read_csv(os.path.join(output_dir, csv_files[0]), sep=';')
            self.assertTrue(exported.empty)
            self.assertEqual(
                list(exported.columns), ['sample_id', 'category', 'machine', 'file', 'observations']
            )

    def test_invalid_machine_selection_is_rejected(self):
        for selected_machines in ('M1', ['M1', 'M1'], [None]):
            with self.subTest(machines=selected_machines):
                with self.assertRaisesRegex(ValueError, 'Selected machines'):
                    export_from_h5ad.export_samples(
                        'unused', 'unused', ['A'], 1, selected_machines=selected_machines
                    )

    def test_rejects_mixed_sample_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            input_dir = os.path.join(directory, 'input')
            obs = pd.DataFrame({
                'sample_id': ['s1', 's1'],
                'category': ['normal-pb', 'AML-PB'],
                'modality': ['WDF', 'WDF'],
                'machine': ['M1', 'M1'],
            }, index=['c1', 'c2'])
            self.make_input(input_dir, np.zeros((2, 2)), obs)
            with self.assertRaisesRegex(ValueError, 'missing or multiple categories'):
                export_from_h5ad.export_samples(input_dir, os.path.join(directory, 'out'), ['normal-pb'], 10)

    def test_rejects_ambiguous_case_insensitive_category(self):
        with tempfile.TemporaryDirectory() as directory:
            input_dir = os.path.join(directory, 'input')
            obs = pd.DataFrame({
                'sample_id': ['s1', 's2'],
                'category': ['normal-pb', 'NORMAL-PB'],
                'modality': ['WDF', 'WDF'],
                'machine': ['M1', 'M1'],
            }, index=['c1', 'c2'])
            self.make_input(input_dir, np.zeros((2, 2)), obs)
            with self.assertRaisesRegex(ValueError, 'Ambiguous case-insensitive category'):
                export_from_h5ad.export_samples(input_dir, os.path.join(directory, 'out'), ['Normal-Pb'], 10)

    def test_existing_csv_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            input_dir = os.path.join(directory, 'input')
            output_dir = os.path.join(directory, 'out')
            obs = pd.DataFrame({
                'sample_id': ['s1'], 'category': ['normal-pb'], 'modality': ['WDF'], 'machine': ['M1'],
            }, index=['c1'])
            self.make_input(input_dir, np.zeros((1, 2)), obs)
            os.mkdir(output_dir)
            path = os.path.join(output_dir, 'WDF-sample_s1_normal-pb.csv')
            with open(path, 'w', encoding='utf-8') as f:
                f.write('existing')
            with self.assertRaises(FileExistsError):
                export_from_h5ad.export_samples(input_dir, output_dir, ['normal-pb'], 10)
            with open(path, encoding='utf-8') as f:
                self.assertEqual(f.read(), 'existing')


if __name__ == '__main__':
    unittest.main()

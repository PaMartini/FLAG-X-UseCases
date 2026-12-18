import os
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO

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
                        ['M1', None, 'M1', 'M2', 'M2'],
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
                    self.assertEqual(f.read(), 'A;B;category;machine\n1,5;2,0;2;3\n3,5;4,0;2;\n')
                with open(os.path.join(output_dir, 'WDF-sample_s3_AML-PB.csv'), encoding='utf-8') as f:
                    self.assertEqual(f.read(), 'A;B;category;machine\n7,5;8,0;3;2\n')
                with open(summary, encoding='utf-8') as f:
                    text = f.read()
                self.assertIn('normal-pb -> NORMAL-PB: 2, 1', text)
                self.assertIn('absent: 0, 0', text)
                self.assertIn('Exported samples (sample_id, category, machine, file, observations):', text)
                self.assertIn('s1\tNORMAL-PB\tM1\tWDF-sample_s1_NORMAL-PB.csv\t2', text)
                self.assertIn('s3\tAML-PB\tM2\tWDF-sample_s3_AML-PB.csv\t1', text)
                self.assertIn('Machine numbers (same as check_input):\n1\tunused\n2\tM2\n3\tM1\n', text)
                self.assertIn('machine missing for 1 observations', text)
                self.assertEqual(len([name for name in os.listdir(output_dir) if name.endswith('.csv')]), 2)

    def test_missing_machine_column_exports_blanks(self):
        with tempfile.TemporaryDirectory() as directory:
            input_dir = os.path.join(directory, 'input')
            output_dir = os.path.join(directory, 'output')
            obs = pd.DataFrame({
                'sample_id': ['s1'], 'category': ['normal-pb'], 'modality': ['WDF'],
            }, index=['c1'])
            self.make_input(input_dir, np.array([[1.5, 2]]), obs)
            progress = StringIO()
            with redirect_stdout(progress):
                summary = export_from_h5ad.export_samples(input_dir, output_dir, ['normal-pb'], 10)
            self.assertTrue(progress.getvalue().startswith(
                f"Found H5AD file: {os.path.join(input_dir, 'input.h5ad')}. Starting processing.\n"
            ))
            with open(os.path.join(output_dir, 'WDF-sample_s1_normal-pb.csv'), encoding='utf-8') as f:
                self.assertEqual(f.read(), 'A;B;category;machine\n1,5;2,0;1;\n')
            with open(summary, encoding='utf-8') as f:
                text = f.read()
            self.assertIn("Machine metadata unavailable (no 'machine' column in obs).", text)
            self.assertIn('s1\tnormal-pb\t\tWDF-sample_s1_normal-pb.csv\t1', text)

    def test_machine_channel_collision_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            input_dir = os.path.join(directory, 'input')
            os.mkdir(input_dir)
            obs = pd.DataFrame({
                'sample_id': ['s1'], 'category': ['A'], 'modality': ['WDF'],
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
                'machine': [20.0, np.nan, 10.0],
            }, index=['c1', 'c2', 'c3'])
            self.make_input(input_dir, np.zeros((3, 2)), obs)
            report = StringIO()
            check_input.h5ad_details(os.path.join(input_dir, 'input.h5ad'), report)
            export_from_h5ad.export_samples(input_dir, output_dir, ['A'], 10)
            self.assertRegex(report.getvalue(), r'1\s+10\.0\s+1\n\s*2\s+20\.0\s+1')
            with open(os.path.join(output_dir, 'WDF-sample_s1_A.csv'), encoding='utf-8') as f:
                self.assertEqual(f.read(), 'A;B;category;machine\n0,0;0,0;1;2\n0,0;0,0;1;\n')

    def test_summary_lists_multiple_machines_for_one_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            input_dir = os.path.join(directory, 'input')
            output_dir = os.path.join(directory, 'output')
            obs = pd.DataFrame({
                'sample_id': ['s1', 's1', 's1'],
                'category': ['A', 'A', 'A'],
                'modality': ['WDF', 'WDF', 'WDF'],
                'machine': ['M1', 'M2', None],
            }, index=['c1', 'c2', 'c3'])
            self.make_input(input_dir, np.zeros((3, 2)), obs)
            summary = export_from_h5ad.export_samples(input_dir, output_dir, ['A'], 10)
            with open(summary, encoding='utf-8') as f:
                text = f.read()
            self.assertIn('s1\tA\tM1, M2\tWDF-sample_s1_A.csv\t3', text)
            self.assertIn('machine missing for 1 observations', text)

    def test_rejects_mixed_sample_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            input_dir = os.path.join(directory, 'input')
            obs = pd.DataFrame({
                'sample_id': ['s1', 's1'],
                'category': ['normal-pb', 'AML-PB'],
                'modality': ['WDF', 'WDF'],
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
            }, index=['c1', 'c2'])
            self.make_input(input_dir, np.zeros((2, 2)), obs)
            with self.assertRaisesRegex(ValueError, 'Ambiguous case-insensitive category'):
                export_from_h5ad.export_samples(input_dir, os.path.join(directory, 'out'), ['Normal-Pb'], 10)

    def test_existing_csv_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            input_dir = os.path.join(directory, 'input')
            output_dir = os.path.join(directory, 'out')
            obs = pd.DataFrame({
                'sample_id': ['s1'], 'category': ['normal-pb'], 'modality': ['WDF'],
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

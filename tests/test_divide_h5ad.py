import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO

import anndata as ad
import numpy as np
import pandas as pd
from anndata import AnnData

import divide_h5ad


class DivideH5adTests(unittest.TestCase):
    def test_extracts_selected_categories_and_keeps_structure(self):
        with tempfile.TemporaryDirectory() as directory:
            input_dir = os.path.join(directory, 'in')
            output_dir = os.path.join(directory, 'out')
            os.mkdir(input_dir)
            obs = pd.DataFrame({
                'sample_id': [1, 1, 2, 3],
                'category': pd.Categorical(
                    ['ALL-PB', 'CLL-PB', 'other', 'ALL-PB'],
                    categories=['unused', 'ALL-PB', 'CLL-PB', 'other'],
                ),
                'modality': pd.Categorical(['WDF'] * 4, categories=['WDF', 'unused']),
            }, index=['c1', 'c2', 'c3', 'c4'])
            AnnData(
                X=np.arange(8, dtype=float).reshape(4, 2), obs=obs,
                var=pd.DataFrame({'kind': ['a', 'b']}, index=['A', 'B']),
                uns={'source': 'test'},
            ).write_h5ad(os.path.join(input_dir, 'data.h5ad'))

            progress = StringIO()
            with redirect_stdout(progress):
                output = divide_h5ad.divide_h5ad(input_dir, output_dir, ['all-pb', 'CLL-PB'])

            result = ad.read_h5ad(output)
            self.assertIn(f'Found H5AD file: {os.path.join(input_dir, "data.h5ad")}\n', progress.getvalue())
            self.assertIn('Selected category ALL-PB: 2 observations\n', progress.getvalue())
            self.assertIn('Selected category CLL-PB: 1 observations\n', progress.getvalue())
            self.assertEqual(os.path.basename(output), 'data_short.h5ad')
            self.assertEqual(result.obs_names.tolist(), ['c1', 'c2', 'c4'])
            self.assertEqual(result.var_names.tolist(), ['A', 'B'])
            self.assertEqual(result.X.tolist(), [[0, 1], [2, 3], [6, 7]])
            self.assertEqual(result.obs['category'].cat.categories.tolist(), ['ALL-PB', 'CLL-PB'])
            self.assertEqual(result.obs['modality'].cat.categories.tolist(), ['WDF', 'unused'])
            self.assertNotIn('machine', result.obs)
            self.assertEqual(result.var['kind'].tolist(), ['a', 'b'])
            self.assertEqual(result.uns['source'], 'test')
            with self.assertRaises(FileExistsError):
                divide_h5ad.divide_h5ad(input_dir, output_dir, ['ALL-PB', 'CLL-PB'])

    def test_unknown_category_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            AnnData(
                X=np.zeros((1, 1)),
                obs=pd.DataFrame({'category': ['A']}, index=['c1']),
            ).write_h5ad(os.path.join(directory, 'data.h5ad'))
            with self.assertRaisesRegex(ValueError, 'not found'):
                divide_h5ad.divide_h5ad(directory, os.path.join(directory, 'out'), ['B'])

    def test_mapping_adds_machine_and_reports_unmatched_samples(self):
        for header, separator in [('sample_id', ','), ('index', ';')]:
            with self.subTest(header=header), tempfile.TemporaryDirectory() as directory:
                obs = pd.DataFrame({
                    'category': ['A', 'A', 'A', 'other'],
                    'sample_id': [1, 2, 1, 3],
                }, index=['c1', 'c2', 'c3', 'c4'])
                AnnData(X=np.arange(4).reshape(4, 1), obs=obs).write_h5ad(
                    os.path.join(directory, 'data.h5ad')
                )
                with open(os.path.join(directory, 'Mapping machines.csv'), 'w', encoding='utf-8') as f:
                    f.write(f'{header}{separator}machine\n1{separator}M1\n3{separator}M3\n')
                progress = StringIO()
                with redirect_stdout(progress):
                    output = divide_h5ad.divide_h5ad(directory, os.path.join(directory, 'out'), ['A'])
                result = ad.read_h5ad(output)
                self.assertEqual(result.obs['machine'].astype(object).fillna('').tolist(), ['M1', '', 'M1'])
                self.assertEqual(result.obs_names.tolist(), ['c1', 'c2', 'c3'])
                self.assertEqual(result.X[:, 0].tolist(), [0, 1, 2])
                self.assertIn('machine unavailable for 1 selected sample IDs (1 observations)', progress.getvalue())

    def test_mapping_rejects_duplicate_ids_and_existing_machine(self):
        for existing_machine in (False, True):
            with self.subTest(existing_machine=existing_machine), tempfile.TemporaryDirectory() as directory:
                obs = pd.DataFrame({'category': ['A'], 'sample_id': [1]}, index=['c1'])
                if existing_machine:
                    obs['machine'] = ['original']
                AnnData(X=np.zeros((1, 1)), obs=obs).write_h5ad(os.path.join(directory, 'data.h5ad'))
                with open(os.path.join(directory, 'Mapping.csv'), 'w', encoding='utf-8') as f:
                    f.write('sample_id;machine\n1;M1\n1;M2\n')
                expected = 'already exists' if existing_machine else 'duplicate sample IDs'
                with self.assertRaisesRegex(ValueError, expected):
                    divide_h5ad.divide_h5ad(directory, os.path.join(directory, 'out'), ['A'])

    def test_string_sample_ids_keep_leading_zeros(self):
        with tempfile.TemporaryDirectory() as directory:
            obs = pd.DataFrame({'category': ['A', 'A'], 'sample_id': ['01', '1']}, index=['c1', 'c2'])
            AnnData(X=np.zeros((2, 1)), obs=obs).write_h5ad(os.path.join(directory, 'data.h5ad'))
            with open(os.path.join(directory, 'Mapping.csv'), 'w', encoding='utf-8') as f:
                f.write('sample_id;machine\n01;M01\n1;M1\n')
            output = divide_h5ad.divide_h5ad(directory, os.path.join(directory, 'out'), ['A'])
            self.assertEqual(ad.read_h5ad(output).obs['machine'].tolist(), ['M01', 'M1'])

    def test_multiple_mapping_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            AnnData(X=np.zeros((1, 1))).write_h5ad(os.path.join(directory, 'data.h5ad'))
            for name in ('Mapping1.csv', 'Mapping2.csv'):
                with open(os.path.join(directory, name), 'w', encoding='utf-8') as f:
                    f.write('sample_id;machine\n1;M1\n')
            with self.assertRaisesRegex(ValueError, 'at most one Mapping CSV'):
                divide_h5ad.divide_h5ad(directory, os.path.join(directory, 'out'), ['A'])


if __name__ == '__main__':
    unittest.main()

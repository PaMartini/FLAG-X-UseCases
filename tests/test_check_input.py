import os
import tempfile
import unittest
import warnings
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from anndata import AnnData

import check_input
from import_lmd_stubb import add_pns_to_fcs30


class CheckInputTests(unittest.TestCase):
    def test_csv_formats_and_quoted_delimiters(self):
        examples = [
            ('english.csv', '"CD, marker",CD3\n1.5,2.5\n', ['CD, marker', 'CD3']),
            ('german.csv', '"CD; marker";CD3\n1,5;2,5\n', ['CD; marker', 'CD3']),
            ('single.csv', 'channel\n1,5\n', ['channel']),
        ]
        with tempfile.TemporaryDirectory() as directory:
            for name, content, expected in examples:
                path = os.path.join(directory, name)
                with open(path, 'w', encoding='utf-8') as f:
                    f.write(content)
                with self.subTest(name=name):
                    self.assertEqual(check_input.input_details(directory, name), (expected, None))

    def test_ambiguous_and_empty_csv_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, content in [('ambiguous.csv', 'a,b;c\n'), ('empty.csv', '')]:
                path = os.path.join(directory, name)
                with open(path, 'w', encoding='utf-8') as f:
                    f.write(content)
                with self.subTest(name=name), self.assertRaises(ValueError):
                    check_input.input_details(directory, name)

    def test_fcs_and_lmd_matrix_presence(self):
        for extension in ('fcs', 'lmd'):
            for spill_key in (None, 'spill', 'spillover'):
                data = SimpleNamespace(version='3.0', text={'p1n': 'FL1-A', 'p1s': 'CD3'})
                if spill_key:
                    data.text[spill_key] = '1,FL1-A,1'
                fcs2 = SimpleNamespace(version='2.0', text={'p1n': 'FL1 INT LOG', 'p1s': 'CD3'})
                datasets = [fcs2, data] if extension == 'lmd' else [data]
                with self.subTest(extension=extension, spill_key=spill_key), \
                        patch('flowio.read_multiple_data_sets', return_value=datasets) as read:
                    self.assertEqual(
                        check_input.input_details('/input', f'sample.{extension}'),
                        (['CD3'], spill_key is not None),
                    )
                    read.assert_called_once_with(f'/input/sample.{extension}', only_text=True)

    def test_fcs_duplicate_pns_falls_back_to_pnn(self):
        data = SimpleNamespace(text={'p1n': 'FL1', 'p1s': 'CD3', 'p2n': 'FL2', 'p2s': 'CD3'})
        with patch('flowio.read_multiple_data_sets', return_value=[data]):
            self.assertEqual(check_input.input_details('/input', 'sample.fcs'), (['FL1', 'FL2'], False))

    def test_lmd_fallback_and_missing_version(self):
        fcs2 = SimpleNamespace(version='2.0', text={'p1n': 'FL1 INT LOG'})
        fcs3 = SimpleNamespace(version='3.0', text={'p1n': 'FL1-A'})
        with patch('flowio.read_multiple_data_sets', return_value=[fcs2, fcs3]):
            self.assertEqual(check_input.input_details('/input', 'sample.lmd'), (['FL1-A'], False))
        with patch('flowio.read_multiple_data_sets', return_value=[fcs3]), self.assertRaisesRegex(ValueError, '2.0'):
            check_input.input_details('/input', 'sample.lmd')

    def test_lmd_mapping_uses_channel_identifiers(self):
        fcs2 = SimpleNamespace(version='2.0', text={
            'p1n': 'FS INT LIN', 'p1s': 'FS INT LIN',
            'p2n': 'FL1 INT LOG', 'p2s': 'CD3',
            'p3n': 'FS PEAK LIN', 'p3s': 'FS PEAK LIN',
            'p4n': 'FL4 INT LOG', 'p4s': '',
        })
        fcs3 = SimpleNamespace(version='3.0', text={
            'p1n': 'FS-H', 'p2n': 'FS-A', 'p3n': 'FL1-A', 'p4n': 'FL4-A', 'p5n': 'OTHER',
        })
        with patch('flowio.read_multiple_data_sets', return_value=[fcs2, fcs3]):
            self.assertEqual(
                check_input.input_details('/input', 'sample.lmd'),
                (['FS PEAK', 'FS INT', 'CD3', 'FL4 INT', 'OTHER'], False),
            )

    def test_malformed_spillover_is_reported(self):
        data = SimpleNamespace(text={'p1n': 'FL1', 'spillover': 'not a matrix'})
        with patch('flowio.read_multiple_data_sets', return_value=[data]), self.assertRaises(ValueError):
            check_input.input_details('/input', 'sample.fcs')

    def test_lmd_loader_without_spillover_matrix(self):
        def make_sample(pnn, pns=None):
            var = pd.DataFrame({'PnN': [pnn]})
            if pns is not None:
                var['PnS'] = [pns]
            return AnnData(
                X=np.zeros((1, 1)),
                var=var,
                uns={'filename': 'sample.LMD', 'meta': {'spill': None}},
            )

        fcs3 = SimpleNamespace(
            anndata_list_=[make_sample('FL1-A')],
            load_data_files_to_anndata=lambda **kwargs: None,
        )
        fcs2 = SimpleNamespace(
            anndata_list_=[make_sample('FL1 INT LOG', 'CD3')],
            load_data_files_to_anndata=lambda **kwargs: None,
        )
        with patch('flagx.io.FlowDataManager', side_effect=[fcs3, fcs2]):
            loaded = add_pns_to_fcs30('/input', ['sample.LMD'], verbosity=0)
        self.assertEqual(loaded.anndata_list_[0].var_names.tolist(), ['CD3'])
        self.assertIsNone(loaded.anndata_list_[0].uns['meta']['spill'])

    def test_lmd_missing_fcs3_pns_uses_fcs2_annotations_without_warning(self):
        fcs3 = AnnData(
            X=np.zeros((1, 1)), var=pd.DataFrame({'PnN': ['FL1-A']}),
            uns={'filename': 'sample.LMD', 'meta': {'spill': None}},
        )
        fcs2 = AnnData(
            X=np.zeros((1, 1)), var=pd.DataFrame({'PnN': ['FL1 INT LOG'], 'PnS': ['CD3']}),
            uns={'filename': 'sample.LMD', 'meta': {'spill': None}},
        )

        def load_fcs3(**kwargs):
            warnings.warn('PnS not found. Cannot reindex.')

        manager3 = SimpleNamespace(anndata_list_=[fcs3], load_data_files_to_anndata=load_fcs3)
        manager2 = SimpleNamespace(anndata_list_=[fcs2], load_data_files_to_anndata=lambda **kwargs: None)
        with patch('flagx.io.FlowDataManager', side_effect=[manager3, manager2]), \
                warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            loaded = add_pns_to_fcs30('/input', ['sample.LMD'])
        self.assertEqual(loaded.anndata_list_[0].var_names.tolist(), ['CD3'])
        self.assertFalse(any('PnS not found' in str(item.message) for item in caught))

    def test_lmd_reports_pns_missing_from_both_sections(self):
        def manager(pnn):
            sample = AnnData(
                X=np.zeros((1, 1)), var=pd.DataFrame({'PnN': [pnn]}),
                uns={'filename': 'sample.LMD', 'meta': {'spill': None}},
            )
            return SimpleNamespace(anndata_list_=[sample], load_data_files_to_anndata=lambda **kwargs: None)

        with patch('flagx.io.FlowDataManager', side_effect=[manager('FL1-A'), manager('FL1 INT LOG')]), \
                self.assertWarnsRegex(UserWarning, 'absent in both LMD sections'):
            add_pns_to_fcs30('/input', ['sample.LMD'])

    def test_summary_from_csv_files(self):
        with tempfile.TemporaryDirectory() as directory:
            input_dir = os.path.join(directory, 'input')
            output_dir = os.path.join(directory, 'output')
            os.mkdir(input_dir)
            for name, header in [('a.csv', 'A,B'), ('b.csv', 'B,A'), ('c.csv', 'A,C')]:
                with open(os.path.join(input_dir, name), 'w', encoding='utf-8') as f:
                    f.write(header + '\n1,2\n')
            with patch.object(check_input, 'input_path', input_dir), patch.object(check_input, 'output_path', output_dir):
                check_input.main()
            report_path = next(
                os.path.join(output_dir, name)
                for name in os.listdir(output_dir)
                if name.endswith('.txt')
            )
            with open(report_path, encoding='utf-8') as f:
                report = f.read()
            self.assertTrue(report.endswith(
                "\nChannel combinations (this run; channel order ignored):\n"
                "2 files with channel combination: \n"
                "['A', 'B']\n"
                "1 files with channel combination: \n"
                "['A', 'C']\n"
            ))

    def test_summary_includes_h5ad_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            input_dir = os.path.join(directory, 'input')
            output_dir = os.path.join(directory, 'output')
            os.mkdir(input_dir)
            AnnData(
                X=np.zeros((2, 2)),
                obs=pd.DataFrame({
                    'sample_id': ['s1', 's2'],
                    'modality': pd.Categorical(['RNA', 'RNA'], categories=['RNA', 'ATAC']),
                    'category': pd.Categorical(['normal', 'normal'], categories=['normal', 'unused']),
                }, index=['cell1', 'cell2']),
                var=pd.DataFrame({'kind': ['scatter', 'fluorescence']}, index=['FSC', 'CD3']),
                uns={'source': 'test'},
            ).write_h5ad(os.path.join(input_dir, 'sample.h5ad'))

            with patch.object(check_input, 'input_path', input_dir), \
                    patch.object(check_input, 'output_path', output_dir):
                check_input.main()

            report_path = next(
                os.path.join(output_dir, name)
                for name in os.listdir(output_dir)
                if name.endswith('.txt')
            )
            with open(report_path, encoding='utf-8') as f:
                report = f.read()
            self.assertIn('sample.h5ad\nAnnData shape: 2 observations x 2 variables', report)
            self.assertIn('sample_id: object', report)
            self.assertIn('kind: object', report)
            self.assertIn("uns['source']: 'test'", report)
            self.assertIn("All modalities: ['RNA', 'ATAC']", report)
            self.assertIn("Modalities occurring in file (non-null): ['RNA']", report)
            self.assertIn("All categories: ['normal', 'unused']", report)
            self.assertIn("Categories occurring in file (non-null): ['normal']", report)
            self.assertIn("Number of samples (distinct non-null sample_id): 2", report)
            self.assertRegex(
                report, r"No\.\s+category\s+sample_count\n\s*1\s+normal\s+2\n\s*2\s+unused\s+0\n"
            )
            self.assertIn("['FSC', 'CD3']", report)

    def test_multiple_h5ad_reports_identify_each_metadata_section(self):
        with tempfile.TemporaryDirectory() as directory:
            input_dir = os.path.join(directory, 'input')
            output_dir = os.path.join(directory, 'output')
            os.mkdir(input_dir)
            for filename, rows in [('a.h5ad', 1), ('b.h5ad', 2)]:
                AnnData(X=np.zeros((rows, 1))).write_h5ad(os.path.join(input_dir, filename))
            with patch.object(check_input, 'input_path', input_dir), \
                    patch.object(check_input, 'output_path', output_dir):
                check_input.main()
            report_path = next(
                os.path.join(output_dir, name)
                for name in os.listdir(output_dir)
                if name.endswith('.txt')
            )
            with open(report_path, encoding='utf-8') as f:
                report = f.read()
            self.assertIn('a.h5ad\nAnnData shape: 1 observations x 1 variables', report)
            self.assertIn('b.h5ad\nAnnData shape: 2 observations x 1 variables', report)
            self.assertEqual(report.count('a.h5ad\n'), 1)
            self.assertEqual(report.count('b.h5ad\n'), 1)

    def test_h5ad_exports_distinct_sample_category_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            input_dir = os.path.join(directory, 'input')
            output_dir = os.path.join(directory, 'output')
            os.mkdir(input_dir)
            AnnData(
                X=np.zeros((5, 1)),
                obs=pd.DataFrame({
                    'sample_id': [1.5, 1.5, 2.0, None, 2.0],
                    'category': ['A', 'B', 'A', 'C', None],
                }, index=['c1', 'c2', 'c3', 'c4', 'c5']),
            ).write_h5ad(os.path.join(input_dir, 'sample.h5ad'))

            with patch.object(check_input, 'input_path', input_dir), \
                    patch.object(check_input, 'output_path', output_dir), \
                    patch.object(check_input, 'datetime') as clock:
                clock.now.return_value = datetime(2026, 11, 7, 16, 58)
                check_input.main()

            csv_path = os.path.join(output_dir, 'sample_categories_sample_2026-11-07_16-58.csv')
            with open(csv_path, encoding='utf-8') as f:
                self.assertEqual(
                    f.read(),
                    'sample_id;category\n'
                    '1,5;A\n'
                    '1,5;B\n'
                    '2,0;A\n'
                    '2,0;\n',
                )

    def test_h5ad_categories_and_samples_missing_or_non_categorical(self):
        from io import StringIO

        with tempfile.TemporaryDirectory() as directory:
            for name, obs, expected in [
                ('absent', pd.DataFrame(index=['c1']), [
                    "All categories: unavailable (no 'category' column in obs)",
                    "All machines: unavailable (no 'machine' column in obs)",
                    "Number of samples: unavailable (no 'sample_id' column in obs)",
                    "Samples per category: unavailable",
                    "Samples per machine: unavailable",
                ]),
                ('numeric', pd.DataFrame({
                    'category': [1.0, 2.0, np.nan, 1.0],
                    'sample_id': [10.0, 10.0, np.nan, 20.0],
                }, index=['c1', 'c2', 'c3', 'c4']), [
                    "All categories: [1.0, 2.0]",
                    "Categories occurring in file (non-null): [1.0, 2.0]",
                    "Number of samples (distinct non-null sample_id): 2",
                    " No.  category  sample_count\n"
                    "   1       1.0             2\n   2       2.0             1\n",
                ]),
            ]:
                with self.subTest(name=name):
                    path = os.path.join(directory, name + '.h5ad')
                    AnnData(X=np.zeros((len(obs), 1)), obs=obs).write_h5ad(path)
                    report = StringIO()
                    check_input.h5ad_details(path, report)
                    for line in expected:
                        self.assertIn(line, report.getvalue())

    def test_h5ad_samples_per_category_counts_unique_non_null_ids(self):
        from io import StringIO

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'sample.h5ad')
            obs = pd.DataFrame({
                'category': pd.Categorical(
                    ['A', 'A', 'A', 'B', 'B', None],
                    categories=['A', 'B', 'unused'],
                ),
                'sample_id': [1.0, 1.0, 2.0, 1.0, np.nan, 3.0],
            }, index=['c1', 'c2', 'c3', 'c4', 'c5', 'c6'])
            AnnData(X=np.zeros((len(obs), 1)), obs=obs).write_h5ad(path)
            report = StringIO()
            check_input.h5ad_details(path, report)
            self.assertRegex(
                report.getvalue(),
                r"No\.\s+category\s+sample_count\n"
                r"\s*1\s+A\s+2\n\s*2\s+B\s+1\n\s*3\s+unused\s+0\n",
            )

    def test_h5ad_machine_summary_counts_distinct_samples(self):
        from io import StringIO

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'sample.h5ad')
            obs = pd.DataFrame({
                'machine': pd.Categorical(
                    ['M1', 'M1', 'M2', 'M2', None],
                    categories=['M1', 'M2', 'unused'],
                ),
                'sample_id': ['s1', 's1', 's1', None, 's2'],
            }, index=['c1', 'c2', 'c3', 'c4', 'c5'])
            AnnData(X=np.zeros((len(obs), 1)), obs=obs).write_h5ad(path)
            report = StringIO()
            check_input.h5ad_details(path, report)
            text = report.getvalue()
            self.assertIn("All machines: ['M1', 'M2', 'unused']", text)
            self.assertIn("Machines occurring in file (non-null): ['M1', 'M2']", text)
            self.assertIn("Samples per machine (distinct non-null sample_id; missing machines excluded):", text)
            self.assertRegex(
                text, r"No\.\s+machine\s+sample_count\n"
                r"\s*1\s+M1\s+1\n\s*2\s+M2\s+1\n\s*3\s+unused\s+0\n",
            )

    def test_h5ad_machine_summary_without_sample_ids(self):
        from io import StringIO

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'sample.h5ad')
            obs = pd.DataFrame({'machine': [1.0, 2.0, np.nan]}, index=['c1', 'c2', 'c3'])
            AnnData(X=np.zeros((len(obs), 1)), obs=obs).write_h5ad(path)
            report = StringIO()
            check_input.h5ad_details(path, report)
            self.assertIn("All machines: [1.0, 2.0]", report.getvalue())
            self.assertIn("Samples per machine: unavailable", report.getvalue())

    def test_report_includes_supported_files_and_ignores_other_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            input_dir = os.path.join(directory, 'input')
            output_dir = os.path.join(directory, 'output')
            os.mkdir(input_dir)
            for name in ['a.CSV', 'b.FCS', 'c.LMD', 'notes.txt']:
                with open(os.path.join(input_dir, name), 'w', encoding='utf-8') as f:
                    f.write('FS INT,CD3\n1.5,2.5\n')
            os.mkdir(os.path.join(input_dir, 'folder.csv'))
            with (
                patch.object(check_input, 'input_path', input_dir),
                patch.object(check_input, 'output_path', output_dir),
                patch.object(
                    check_input, 'input_details',
                    side_effect=[
                        (['FS INT', 'CD3'], None),
                        (['CD3', 'FS INT'], True),
                        (['FS INT', 'CD4'], False),
                    ] * 2,
                ) as load,
                patch.object(check_input, 'datetime') as clock,
            ):
                clock.now.return_value = datetime(2026, 11, 7, 16, 58)
                check_input.main()
                check_input.main()
            self.assertEqual(
                [call.args[1] for call in load.call_args_list],
                ['a.CSV', 'b.FCS', 'c.LMD'] * 2,
            )
            report_path = next(
                os.path.join(output_dir, name)
                for name in os.listdir(output_dir)
                if name.endswith('.txt')
            )
            with open(report_path, encoding='utf-8') as f:
                self.assertEqual(
                    f.read(),
                    "check_input_2026-11-07_16-58 list of files, channels and metadata\n\n"
                    + (
                        "a.CSV\n['FS INT', 'CD3']\n"
                        "b.FCS\nwith compensation matrix\n['CD3', 'FS INT']\n"
                        "c.LMD\nno compensation matrix\n['FS INT', 'CD4']\n"
                        "\nChannel combinations (this run; channel order ignored):\n"
                        "2 files with channel combination: \n"
                        "['FS INT', 'CD3']\n"
                        "1 files with channel combination: \n"
                        "['FS INT', 'CD4']\n"
                    ) * 2,
                )


if __name__ == '__main__':
    unittest.main()

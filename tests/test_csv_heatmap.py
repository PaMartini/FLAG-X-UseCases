import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list

from csv_heatmap import (column_linkage, create_heatmaps, normalize_columns, read_matrix,
                         sort_by_gvh_correlation)


class CsvHeatmapTests(unittest.TestCase):
    def test_arcsinh_and_piecewise_percentile_scaling(self):
        transformed = np.arange(41) / 10
        matrix = pd.DataFrame({"A": 5 * np.sinh(transformed)})
        result = normalize_columns(matrix)["A"]
        np.testing.assert_allclose(
            result.iloc[[0, 2, 20, 38, 39, 40]],
            [0, 0, 0.45, 0.9, 0.95, 1],
            atol=1e-12,
        )

    def test_constant_sparse_and_tied_maximum_columns(self):
        matrix = pd.DataFrame({
            "constant": [3] * 100,
            "sparse": [0] * 99 + [10],
            "tied_max": list(range(10)) + [10] * 90,
        })
        result = normalize_columns(matrix)
        self.assertTrue(np.isfinite(result.to_numpy()).all())
        self.assertTrue((result["constant"] == 0).all())
        self.assertTrue((result["sparse"].iloc[:-1] == 0).all())
        self.assertEqual(result["sparse"].iloc[-1], 1)
        self.assertTrue((result["tied_max"].iloc[10:] == 1).all())

    def test_multiple_formats_produce_separate_plots_including_single_row(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inputs = root / "inputs"
            inputs.mkdir()
            (inputs / "english.csv").write_text("sample,A,B\nx,1.5,2\ny,3.5,2\n")
            (inputs / "german.CSV").write_text("sample;A;B\nz;1,5;2,5\n")
            self.assertEqual(read_matrix(inputs / "german.CSV").iloc[0, 0], 1.5)
            output = root / "output"
            create_heatmaps(inputs, output)
            self.assertEqual(
                {p.name for p in output.iterdir()},
                {"english_heatmap.png", "english_clustermap.png",
                 "german_heatmap.png", "german_clustermap.png"},
            )
            self.assertTrue(all(p.stat().st_size > 0 for p in output.iterdir()))

    def test_rejects_missing_or_nonnumeric_values(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.csv"
            for value in ("", "text"):
                with self.subTest(value=value):
                    path.write_text(f"sample,A,B\nx,1,{value}\n")
                    with self.assertRaisesRegex(ValueError, "population values"):
                        read_matrix(path)

    def test_numeric_gvh_is_pinned_and_other_columns_are_clustered(self):
        matrix = pd.DataFrame({
            "GvH": [1, 1, 1], "A": [0, 0, 0], "B": [10, 10, 10],
            "C": [0.1, 0.1, 0.1],
        })
        clusters = column_linkage(matrix)
        self.assertIsNotNone(clusters)
        order = matrix.columns[leaves_list(clusters)].tolist()
        self.assertEqual(order[0], "GvH")
        self.assertEqual(set(order), set(matrix.columns))
        self.assertEqual(abs(order.index("A") - order.index("C")), 1)

    def test_columns_sorted_by_signed_gvh_correlation(self):
        raw = pd.DataFrame({"GvH": [0, 0, 1, 1], "weak": [1, 3, 2, 4],
                            "negative": [4, 3, 2, 1], "flat": [5, 5, 5, 5],
                            "positive": [1, 2, 3, 4]})
        result = sort_by_gvh_correlation(raw, raw)
        self.assertEqual(result.columns.tolist(),
                         ["GvH", "positive", "weak", "negative", "flat"])

    def test_gvh_input_and_plot_clustering(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inputs = root / "inputs"
            inputs.mkdir()
            label_file = inputs / "labels.csv"
            label_file.write_text("GvH,A,B\nn1,1,2\nn2,3,4\n")
            numeric_file = inputs / "numeric.csv"
            numeric_file.write_text("GvH,A,B,C\n1,1,9,2\n2,2,8,3\n")
            self.assertEqual(read_matrix(label_file).index.tolist(), ["n1", "n2"])
            self.assertEqual(read_matrix(numeric_file).columns.tolist(), ["GvH", "A", "B", "C"])
            import seaborn as sns
            with patch("csv_heatmap.sns.clustermap", wraps=sns.clustermap) as plot:
                create_heatmaps(inputs, root / "out")
            self.assertTrue((root / "out" / "numeric_sorted_heatmap.png").exists())
            self.assertFalse((root / "out" / "labels_sorted_heatmap.png").exists())
            first, second = plot.call_args_list
            self.assertTrue(first.kwargs["row_cluster"])
            self.assertTrue(first.kwargs["col_cluster"])
            self.assertIsNone(first.kwargs["col_linkage"])
            self.assertTrue(second.kwargs["row_cluster"])
            self.assertTrue(second.kwargs["col_cluster"])
            order = leaves_list(second.kwargs["col_linkage"])
            self.assertEqual(second.args[0].columns[order[0]], "GvH")

    def test_single_numeric_gvh_with_another_column(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inputs = root / "inputs"
            inputs.mkdir()
            (inputs / "data.csv").write_text("sample,A,GvH\nx,1,2\ny,2,3\n")
            import seaborn as sns
            with patch("csv_heatmap.sns.clustermap", wraps=sns.clustermap) as plot:
                create_heatmaps(inputs, root / "out")
            self.assertEqual(plot.call_args.args[0].columns.tolist(), ["GvH", "A"])
            self.assertFalse(plot.call_args.kwargs["col_cluster"])


if __name__ == "__main__":
    unittest.main()

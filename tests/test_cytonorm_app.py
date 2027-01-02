"""Train and re-apply CytoNorm; needs the flowsom-test environment."""

import glob
import importlib.util
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import flowio
import matplotlib.axes
import matplotlib.figure
import numpy as np
import pandas as pd
import seaborn as sns

import cytonorm_app

CHANNELS = ["SSC", "SFL", "FSC", "FSCW", "population"]


class CytoNormSavedModelTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.train_dir, self.output_dir = (
            os.path.join(temp.name, name) for name in ("input", "out")
        )
        os.mkdir(self.train_dir)

        rng = np.random.default_rng(1)
        rows = []
        # String batch labels are renumbered internally by cytonormpy.
        for index, batch in enumerate(["monday", "monday", "friday", "friday"]):
            events = rng.normal(500 if batch == "monday" else 700, 80, (400, 4))
            population = rng.integers(1, 3, (400, 1))
            events += population * 100
            self.write_fcs(f"s{index}.fcs", np.column_stack((events, population)))
            rows.append(f"s{index}.fcs;other;{batch}")
        self.write_metadata(self.train_dir, "file_name;reference;batch", rows)

        for name, value in (("INPUT_DIRECTORY", self.train_dir),
                            ("OUTPUT_DIRECTORY", self.output_dir),
                            ("SPLINE_GOAL", 0),
                            ("apply_prev_model", False)):
            patcher = mock.patch.object(cytonorm_app, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        cytonorm_app.main()
        model_path, = glob.glob(os.path.join(self.output_dir, "cytonorm_model_*.pkl"))
        shutil.copy(model_path, self.train_dir)

    def write_fcs(self, name, events):
        with open(os.path.join(self.train_dir, name), "wb") as file:
            flowio.create_fcs(file, events.ravel(), CHANNELS)

    def write_metadata(self, directory, header, rows):
        with open(os.path.join(directory, "metadata.csv"), "w", encoding="utf-8") as file:
            file.write("\n".join([header, *rows]) + "\n")

    def read_events(self, directory, name):
        return np.asarray(flowio.FlowData(os.path.join(directory, name)).events)

    def apply(self):
        with mock.patch.object(cytonorm_app, "apply_prev_model", True):
            cytonorm_app.main()

    def test_saved_model_reproduces_training_normalization(self):
        histogram_files = glob.glob(os.path.join(self.output_dir, "plots", "histogram_*.png"))
        spline_files = glob.glob(os.path.join(self.output_dir, "plots", "spline_*.png"))
        self.assertEqual(len(histogram_files), 2)
        self.assertEqual(len(spline_files), 2)
        summary_path, = glob.glob(os.path.join(self.output_dir, "cytonorm_summary_*.txt"))
        with open(summary_path, encoding="utf-8") as summary:
            summary_text = summary.read()
        for path in histogram_files + spline_files:
            self.assertIn(os.path.basename(path), summary_text)
        # Later files, one of them reusing a training file name for another batch.
        shutil.copy(os.path.join(self.train_dir, "s2.fcs"), os.path.join(self.train_dir, "s0.fcs"))
        shutil.copy(os.path.join(self.train_dir, "s1.fcs"), os.path.join(self.train_dir, "new.fcs"))
        self.write_metadata(self.train_dir, "file_name;batch", ["s0.fcs;friday", "new.fcs;monday"])

        self.apply()

        for new_name, trained_name in (("s0.fcs", "s2.fcs"), ("new.fcs", "s1.fcs")):
            np.testing.assert_array_equal(
                self.read_events(self.output_dir, f"Norm_{new_name}"),
                self.read_events(self.output_dir, f"Norm_{trained_name}"),
            )
        self.assertEqual(len(glob.glob(os.path.join(self.output_dir, "*apply_summary*.txt"))), 1)

    def test_rejects_batch_unknown_to_the_model(self):
        self.write_metadata(self.train_dir, "file_name;batch", ["s0.fcs;sunday"])

        with self.assertRaisesRegex(ValueError, "not part of the model"):
            self.apply()

        self.assertFalse(glob.glob(os.path.join(self.output_dir, "*apply_summary*.txt")))


@unittest.skipUnless(
    all(importlib.util.find_spec(name) for name in ("skfda", "KDEpy", "detecta")),
    "FDA dependencies are not installed",
)
class FDASavedModelTests(CytoNormSavedModelTests):
    def setUp(self):
        patcher = mock.patch.object(cytonorm_app, "SPLINE_METHOD", "fda")
        patcher.start()
        self.addCleanup(patcher.stop)
        super().setUp()

    def test_saved_model_reproduces_training_normalization(self):
        from cytonorm_fda_module import FDAMapping
        from cytonorm_model_module import load_cytonorm_model

        model_path, = glob.glob(os.path.join(self.output_dir, "cytonorm_model_*.pkl"))
        cn = load_cytonorm_model(model_path)["model"]
        mapping = cn.splinefuncs.get_spline(cn.batches[1], cn.clusters[0], cn.channels[0])
        self.assertIsInstance(mapping, FDAMapping)
        self.assertIsNotNone(mapping.grid)
        super().test_saved_model_reproduces_training_normalization()


class CytoNormModelDiscoveryTests(unittest.TestCase):
    def test_apply_requires_one_model_in_input_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            output_directory = os.path.join(directory, "output")
            with self.assertRaisesRegex(FileNotFoundError, "No cytonorm_model_"):
                cytonorm_app.apply_model(directory, output_directory)

            for name in ("cytonorm_model_one.pkl", "cytonorm_model_two.pkl"):
                with open(os.path.join(directory, name), "wb"):
                    pass
            with self.assertRaisesRegex(ValueError, "Expected one saved model"):
                cytonorm_app.apply_model(directory, output_directory)
            self.assertFalse(os.path.exists(output_directory))


class CytoNormSplinePlotTests(unittest.TestCase):
    def test_x_axes_are_shared_across_clusters_per_channel(self):
        index = pd.MultiIndex.from_tuples(
            [(0, 1)] * 2 + [(0, 2)] * 2, names=["batch", "clusters"]
        )
        reference_data = pd.DataFrame(
            {"A": [1., 2., 3., 4.], "B": [100., 200., 300., 400.]},
            index=index,
        )
        spline = SimpleNamespace(transform=lambda values: values)
        cn = SimpleNamespace(
            batches=[0], clusters=[1, 2],
            _datahandler=SimpleNamespace(get_ref_data_df=lambda: reference_data),
            splinefuncs=SimpleNamespace(get_spline=lambda **kwargs: spline),
        )
        axes_by_column = []

        def capture_figure(fig, *args, **kwargs):
            axes_by_column.append([
                [fig.axes[row * 2 + col] for row in range(2)]
                for col in range(2)
            ])

        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(matplotlib.figure.Figure, "savefig", capture_figure):
                cytonorm_app.plot_spline_mappings(cn, directory, ["A", "B"], "date")

        axes = axes_by_column[0]
        for column_axes in axes:
            self.assertTrue(column_axes[0].get_shared_x_axes().joined(*column_axes))
            self.assertEqual(column_axes[0].get_xlim(), column_axes[1].get_xlim())
        self.assertFalse(axes[0][0].get_shared_x_axes().joined(axes[0][0], axes[1][0]))


class CytoNormHistogramTests(unittest.TestCase):
    def test_histogram_x_limits_match_across_clusters_per_channel(self):
        index = pd.MultiIndex.from_tuples(
            [(0, 1)] * 3 + [(0, 2)] * 3, names=["batch", "clusters"]
        )
        reference_data = pd.DataFrame(
            {"SFL": [1., 2., 3., 20., 21., 22.],
             "SSC": [100., 110., 120., 200., 210., 220.]},
            index=index,
        )
        cn = SimpleNamespace(
            batches=[0], clusters=[1, 2], channels=["SFL", "SSC"],
            _datahandler=SimpleNamespace(get_ref_data_df=lambda: reference_data),
            splinefuncs=SimpleNamespace(
                get_spline=lambda **kwargs: SimpleNamespace(transform=lambda values: values + 5)
            ),
        )
        figures = []

        def capture_figure(fig, *args, **kwargs):
            fig.canvas.draw()
            figures.append([
                (ax.get_xlim(), [line.get_xdata() for line in ax.lines],
                 any(label.get_visible() for label in ax.get_xticklabels()))
                for ax in fig.axes
            ])

        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(matplotlib.figure.Figure, "savefig", capture_figure):
                cytonorm_app.plot_reference_histograms(cn, directory, 0, "date")

        axes = figures[0]
        for column in range(2):
            first, second = axes[column], axes[column + 2]
            self.assertEqual(first[0], second[0])
            self.assertTrue(first[2] and second[2])
            for limits, lines, _ in (first, second):
                for x_values in lines:
                    self.assertLessEqual(limits[0], np.min(x_values))
                    self.assertGreaterEqual(limits[1], np.max(x_values))
        self.assertNotEqual(axes[0][0], axes[1][0])

    def test_histograms_have_one_row_per_cluster_and_column_per_channel(self):
        index = pd.MultiIndex.from_tuples(
            [(0, 1)] * 2 + [(0, 2)] * 2, names=["batch", "clusters"]
        )
        channels = ["A", "B", "C", "D"]
        reference_data = pd.DataFrame({channel: [1., 1., 2., 2.] for channel in channels},
                                      index=index)
        spline = SimpleNamespace(transform=lambda values: values)
        cn = SimpleNamespace(
            batches=[0], clusters=[1, 2], channels=channels,
            _datahandler=SimpleNamespace(get_ref_data_df=lambda: reference_data),
            splinefuncs=SimpleNamespace(get_spline=lambda **kwargs: spline),
        )
        grids = []

        def capture_figure(fig, *args, **kwargs):
            grids.append([
                (ax.get_subplotspec().rowspan.start, ax.get_subplotspec().colspan.start,
                 ax.get_title())
                for ax in fig.axes
            ])

        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(matplotlib.figure.Figure, "savefig", capture_figure):
                paths = cytonorm_app.plot_reference_histograms(cn, directory, 0, "date")
            self.assertEqual(paths, [os.path.join(directory, "plots", "histogram_batch_0_date.png")])
        self.assertEqual(grids[0], [
            (row, col, f"Cluster {cluster} - {channel}")
            for row, cluster in enumerate([1, 2])
            for col, channel in enumerate(channels)
        ])

    def test_histograms_compare_each_batch_with_selected_goal(self):
        index = pd.MultiIndex.from_tuples(
            [(0, 1)] * 3 + [(1, 1)] * 3, names=["batch", "clusters"]
        )
        reference_data = pd.DataFrame({"A": [1., 2., 3., 10., 11., 12.]}, index=index)
        spline = SimpleNamespace(transform=lambda values: values + 100)
        cn = SimpleNamespace(
            batches=[0, 1], clusters=[1], channels=["A"],
            _datahandler=SimpleNamespace(get_ref_data_df=lambda: reference_data),
            splinefuncs=SimpleNamespace(get_spline=lambda **kwargs: spline),
            _goal_distrib=SimpleNamespace(get_quantiles=lambda **kwargs: np.array([4., 5., 6.])),
        )
        original_kde = sns.kdeplot
        calls = []

        def capture_kde(*args, **kwargs):
            calls.append((kwargs["label"], np.asarray(kwargs["x"]).copy()))
            return original_kde(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(sns, "kdeplot", capture_kde):
                paths = cytonorm_app.plot_reference_histograms(cn, directory, 1, "date")
            self.assertEqual(len(paths), 2)
            self.assertTrue(all(os.path.isfile(path) for path in paths))
            self.assertEqual([label for label, _ in calls[:3]],
                             ["Original (n=3)", "Goal batch 1 (n=3)", "Transformed (n=3)"])
            np.testing.assert_array_equal(calls[0][1], [1., 2., 3.])
            np.testing.assert_array_equal(calls[1][1], [10., 11., 12.])
            np.testing.assert_array_equal(calls[2][1], [101., 102., 103.])

            calls.clear()
            with mock.patch.object(sns, "kdeplot", capture_kde):
                cytonorm_app.plot_reference_histograms(cn, directory, "batch_mean", "date")
            self.assertEqual(calls[1][0], "Goal batch_mean (quantiles) (n=3)")
            np.testing.assert_array_equal(calls[1][1], [4., 5., 6.])

    def test_constant_distributions_are_shown_without_density_estimation(self):
        index = pd.MultiIndex.from_tuples([(0, 1)] * 2, names=["batch", "clusters"])
        reference_data = pd.DataFrame({"A": [2., 2.]}, index=index)
        spline = SimpleNamespace(transform=lambda values: values + 1)
        cn = SimpleNamespace(
            batches=[0], clusters=[1], channels=["A"],
            _datahandler=SimpleNamespace(get_ref_data_df=lambda: reference_data),
            splinefuncs=SimpleNamespace(get_spline=lambda **kwargs: spline),
        )
        original_axvline = matplotlib.axes.Axes.axvline
        lines = []

        def capture_line(ax, value, *args, **kwargs):
            lines.append((value, kwargs["label"]))
            return original_axvline(ax, value, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(sns, "kdeplot", side_effect=AssertionError("constant data")):
                with mock.patch.object(matplotlib.axes.Axes, "axvline", capture_line):
                    cytonorm_app.plot_reference_histograms(cn, directory, 0, "date")
        self.assertEqual(lines, [
            (2., "Original (n=2, constant)"),
            (2., "Goal batch 0 (n=2, constant)"),
            (3., "Transformed (n=2, constant)"),
        ])


if __name__ == "__main__":
    unittest.main()

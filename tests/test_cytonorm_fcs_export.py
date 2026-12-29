import json
import os
import tempfile
import unittest

import flowio
import numpy as np
import pandas as pd

from cytonorm_fcs_export_module import normalize_fcs_with_clusters


class FakeMetadata:
    def __init__(self, names):
        self.all_file_names = names

    def get_batch(self, file_name):
        return 1


class FakeProvider:
    def inverse_transform_data(self, data):
        return data / 2


class FakeHandler:
    def __init__(self, directory, names):
        self._input_dir = directory
        self.metadata = FakeMetadata(names)
        self._provider = FakeProvider()

    def get_dataframe(self, file_name):
        fcs = flowio.FlowData(os.path.join(self._input_dir, file_name))
        events = np.asarray(fcs.events).reshape(fcs.event_count, fcs.channel_count)
        return pd.DataFrame({"A": events[:, 0]})

    def _find_channel_indices_in_fcs(self, labels, channels):
        return [labels[channel] - 1 for channel in channels]


class FakeCytoNorm:
    def __init__(self, directory, names, clusters):
        self._datahandler = FakeHandler(directory, names)
        self.clusters = clusters

    def _normalize_file(self, data, batch):
        labels = np.where(data["A"].to_numpy() < 3, 0, 7)
        data.index = pd.MultiIndex.from_arrays(
            [labels, np.arange(len(data))], names=["clusters", "original_idx"]
        )
        return data + 10


class CytoNormFcsExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.input_dir = os.path.join(self.temp.name, "input")
        self.output_dir = os.path.join(self.temp.name, "output")
        os.mkdir(self.input_dir)

    def write_fcs(self, name, events, channels=("A", "B")):
        with open(os.path.join(self.input_dir, name), "wb") as file:
            flowio.create_fcs(file, np.asarray(events).ravel(), list(channels))

    def read_fcs(self, name):
        fcs = flowio.FlowData(os.path.join(self.output_dir, f"Norm_{name}"))
        events = np.asarray(fcs.events).reshape(fcs.event_count, fcs.channel_count)
        return fcs, events

    def test_scaled_clusters_are_aligned_and_consistent_across_files(self):
        self.write_fcs("a.fcs", [[1, 21], [4, 24], [2, 22]])
        self.write_fcs("b.fcs", [[5, 25], [1, 21]])
        cn = FakeCytoNorm(self.input_dir, ["a.fcs", "b.fcs"], [7, 0, 3])

        normalize_fcs_with_clusters(cn, self.output_dir)

        for name, expected in (
            ("a.fcs", [[5.5, 21, 2], [7, 24, 250], [6, 22, 2]]),
            ("b.fcs", [[7.5, 25, 250], [5.5, 21, 2]]),
        ):
            fcs, events = self.read_fcs(name)
            np.testing.assert_array_equal(events, expected)
            self.assertEqual(fcs.channels["3"]["PnN"], "cytonorm_cluster")
            self.assertEqual(fcs.text["p3r"], "256")
            self.assertEqual(
                json.loads(fcs.text["cytonorm_cluster_map"]),
                [
                    {"cluster": "0", "value": 2.0},
                    {"cluster": "3", "value": 126.0},
                    {"cluster": "7", "value": 250.0},
                ],
            )

    def test_single_cluster_maps_to_two(self):
        self.write_fcs("a.fcs", [[1, 21], [2, 22]])
        cn = FakeCytoNorm(self.input_dir, ["a.fcs"], [0])

        normalize_fcs_with_clusters(cn, self.output_dir)

        _, events = self.read_fcs("a.fcs")
        np.testing.assert_array_equal(events[:, -1], [2, 2])

    def test_exports_only_requested_original_files(self):
        self.write_fcs("a.fcs", [[1, 21]])
        self.write_fcs("ref.fcs", [[1, 21]])
        cn = FakeCytoNorm(self.input_dir, ["ref.fcs", "a.fcs"], [0])

        normalize_fcs_with_clusters(cn, self.output_dir, file_names=["a.fcs"])

        self.assertTrue(os.path.isfile(os.path.join(self.output_dir, "Norm_a.fcs")))
        self.assertFalse(os.path.exists(os.path.join(self.output_dir, "Norm_ref.fcs")))

    def test_rejects_existing_cluster_channel_without_overwriting(self):
        self.write_fcs("a.fcs", [[1, 21]], channels=("A", "CytoNorm_Cluster"))
        cn = FakeCytoNorm(self.input_dir, ["a.fcs"], [0])

        with self.assertRaisesRegex(ValueError, "channel already exists"):
            normalize_fcs_with_clusters(cn, self.output_dir)

        self.assertFalse(os.path.exists(os.path.join(self.output_dir, "Norm_a.fcs")))

    def test_rejects_unknown_cluster_without_overwriting(self):
        self.write_fcs("a.fcs", [[4, 21]])
        cn = FakeCytoNorm(self.input_dir, ["a.fcs"], [0])

        with self.assertRaisesRegex(ValueError, "unknown cluster labels"):
            normalize_fcs_with_clusters(cn, self.output_dir)

        self.assertFalse(os.path.exists(os.path.join(self.output_dir, "Norm_a.fcs")))


if __name__ == "__main__":
    unittest.main()

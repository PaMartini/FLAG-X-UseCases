import os
import tempfile
import unittest
from types import SimpleNamespace

import flowio
import numpy as np
import pandas as pd

from cytonorm_fcs_export_module import normalize_fcs_with_clusters
from cytonorm_predefined_clusters_module import read_cluster_labels, use_predefined_clusters
from tests.test_cytonorm_fcs_export import FakeCytoNorm


class PredefinedClusterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = self.temp.name

    def write_fcs(self, name, labels):
        with open(os.path.join(self.directory, name), "wb") as file:
            events = np.column_stack((np.arange(1, len(labels) + 1), labels))
            flowio.create_fcs(file, events.ravel(), ["A", "population"])

    def make_model(self, files):
        rows = []
        for batch, (name, labels) in enumerate(files.items(), start=1):
            self.write_fcs(name, labels)
            rows += [("ref", batch, name)] * len(labels)
        index = pd.MultiIndex.from_tuples(rows, names=["reference", "batch", "file_name"])
        handler = SimpleNamespace(
            _input_dir=self.directory,
            metadata=SimpleNamespace(sample_identifier_column="file_name"),
            ref_data_df=pd.DataFrame({"A": np.arange(len(rows))}, index=index),
        )
        return SimpleNamespace(_datahandler=handler)

    def test_reference_events_get_their_file_labels_also_on_rerun(self):
        cn = self.make_model({"a.fcs": [1, 2, 2], "b.fcs": [2, 1]})

        use_predefined_clusters(cn)
        counts = use_predefined_clusters(cn)

        index = cn._datahandler.ref_data_df.index
        self.assertEqual(list(index.get_level_values("clusters")), [1, 2, 2, 2, 1])
        self.assertEqual(index.nlevels, 4)
        self.assertEqual(counts.to_numpy().tolist(), [[1, 2], [1, 1]])

    def test_rejects_cluster_absent_from_a_batch(self):
        cn = self.make_model({"a.fcs": [1, 2], "b.fcs": [1, 1]})

        with self.assertRaisesRegex(ValueError, "absent from a batch"):
            use_predefined_clusters(cn)

    def test_rejects_non_integer_labels(self):
        self.write_fcs("a.fcs", [1.5])

        with self.assertRaisesRegex(ValueError, "integer cluster labels"):
            read_cluster_labels(os.path.join(self.directory, "a.fcs"))

    def test_export_uses_file_labels_instead_of_clusterer(self):
        self.write_fcs("a.fcs", [7, 3, 7])
        cn = FakeCytoNorm(self.directory, ["a.fcs"], [3, 7])
        flowsom = cn._clustering = object()

        def normalize(data, batch):
            labels = cn._clustering.calculate_clusters(data.to_numpy())
            data.index = pd.MultiIndex.from_arrays(
                [labels, np.arange(len(data))], names=["clusters", "original_idx"]
            )
            return data

        cn._normalize_file = normalize
        output = os.path.join(self.directory, "output")

        normalize_fcs_with_clusters(cn, output, cluster_column="population")

        fcs = flowio.FlowData(os.path.join(output, "Norm_a.fcs"))
        events = np.asarray(fcs.events).reshape(3, 3)
        np.testing.assert_array_equal(events[:, -1], [250, 2, 250])
        self.assertIs(cn._clustering, flowsom)


if __name__ == "__main__":
    unittest.main()

import os
import tempfile
import unittest

import flowio
import numpy as np
import pandas as pd

from cytonorm_balanced_reference_module import create_balanced_references


class BalancedReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = self.temp.name

    def write_sample(self, name, sample_id, count, channels=("A", "B"), metadata=None):
        values = np.column_stack((np.full(count, sample_id), np.arange(count)))
        with open(os.path.join(self.root, name), "wb") as file:
            flowio.create_fcs(file, values.ravel(), list(channels), list(channels), metadata)

    def test_capped_sampling_per_batch_and_originals_unchanged(self):
        samples = [("a.fcs", 1, 3, 1), ("b.fcs", 2, 9, 1),
                   ("c.fcs", 3, 4, 2), ("d.fcs", 4, 7, 2),
                   ("e.fcs", 5, 5, 2)]
        for name, sample_id, count, _ in samples:
            self.write_sample(name, sample_id, count, metadata={"p1r": "256", "p2r": "256"})
        metadata = pd.DataFrame([
            {"file_name": name, "reference": "other", "batch": batch, "sample_ID": sample_id}
            for name, sample_id, _, batch in samples
        ])
        original = metadata.copy(deep=True)

        result = create_balanced_references(self.root, metadata, random_seed=42, events_per_sample=5)
        result_again = create_balanced_references(
            self.root, metadata, random_seed=42, events_per_sample=5
        )

        pd.testing.assert_frame_equal(metadata, original)
        pd.testing.assert_frame_equal(
            result.iloc[:5].reset_index(drop=True), original, check_dtype=False
        )
        for batch, sample_counts in [(1, {1: 3, 2: 5}), (2, {3: 4, 4: 5, 5: 5})]:
            reference = result.loc[(result["batch"] == batch) & (result["reference"] == "ref")]
            self.assertEqual(len(reference), 1)
            path = os.path.join(self.root, reference.iloc[0]["file_name"])
            fcs = flowio.FlowData(path)
            events = np.asarray(fcs.events).reshape(fcs.event_count, fcs.channel_count)
            self.assertEqual(fcs.text["p1r"], "256")
            for sample_id, count in sample_counts.items():
                sampled = events[events[:, 0] == sample_id, 1]
                self.assertEqual(len(sampled), count)
                self.assertEqual(len(np.unique(sampled)), count)
            ref_again = result_again.loc[
                (result_again["batch"] == batch) & (result_again["reference"] == "ref")
            ].iloc[0]["file_name"]
            again = flowio.FlowData(os.path.join(self.root, ref_again))
            np.testing.assert_array_equal(fcs.events, again.events)
        self.assertNotEqual(result.iloc[-1]["file_name"], result_again.iloc[-1]["file_name"])

    def test_default_cap_is_2000(self):
        samples = [("small.fcs", 1, 1999), ("exact.fcs", 2, 2000),
                   ("large.fcs", 3, 2001)]
        for name, sample_id, count in samples:
            self.write_sample(name, sample_id, count)
        metadata = pd.DataFrame([
            {"file_name": name, "reference": "other", "batch": 1}
            for name, _, _ in samples
        ])

        result = create_balanced_references(self.root, metadata)

        fcs = flowio.FlowData(os.path.join(self.root, result.iloc[-1]["file_name"]))
        events = np.asarray(fcs.events).reshape(fcs.event_count, fcs.channel_count)
        for sample_id, count in ((1, 1999), (2, 2000), (3, 2000)):
            self.assertEqual(np.count_nonzero(events[:, 0] == sample_id), count)

    def test_reference_filenames_use_metadata_batch_labels(self):
        self.write_sample("a.fcs", 1, 3)
        self.write_sample("b.fcs", 2, 3)
        metadata = pd.DataFrame({"file_name": ["a.fcs", "b.fcs"],
                                 "reference": ["other", "other"], "batch": [3, 8]})

        result = create_balanced_references(self.root, metadata)

        for batch in (3, 8):
            reference = result.loc[(result["batch"] == batch) & (result["reference"] == "ref")]
            path = reference.iloc[0]["file_name"]
            self.assertEqual(os.path.basename(path), f"batch_{batch}.fcs")
            self.assertTrue(os.path.isfile(os.path.join(self.root, path)))

    def test_reference_filenames_escape_path_separators(self):
        self.write_sample("a.fcs", 1, 3)
        metadata = pd.DataFrame({"file_name": ["a.fcs"], "reference": ["other"],
                                 "batch": ["team/a"]})

        result = create_balanced_references(self.root, metadata)

        self.assertEqual(os.path.basename(result.iloc[-1]["file_name"]), "batch_team%2Fa.fcs")
        self.assertTrue(os.path.isfile(os.path.join(self.root, result.iloc[-1]["file_name"])))

    def test_rejects_invalid_sample_caps(self):
        metadata = pd.DataFrame({"file_name": ["a.fcs"], "reference": ["other"], "batch": [1]})
        for cap in (0, -1, 1.5, True):
            with self.subTest(cap=cap), self.assertRaisesRegex(ValueError, "positive integer"):
                create_balanced_references(self.root, metadata, events_per_sample=cap)

    def test_rejects_mismatched_metadata(self):
        self.write_sample("a.fcs", 1, 2, metadata={"p1r": "256"})
        self.write_sample("b.fcs", 2, 2, metadata={"p1r": "512"})
        metadata = pd.DataFrame({"file_name": ["a.fcs", "b.fcs"],
                                 "reference": ["other", "other"], "batch": [1, 1]})
        with self.assertRaisesRegex(ValueError, "channel metadata differs"):
            create_balanced_references(self.root, metadata)

    def test_rejects_non_original_reference_input(self):
        metadata = pd.DataFrame({"file_name": ["a.fcs"], "reference": ["ref"], "batch": [1]})
        with self.assertRaisesRegex(ValueError, "original samples"):
            create_balanced_references(self.root, metadata)


if __name__ == "__main__":
    unittest.main()

"""Train and re-apply CytoNorm; needs the flowsom-test environment."""

import glob
import os
import shutil
import tempfile
import unittest
from unittest import mock

import flowio
import numpy as np

import cytonorm_app

CHANNELS = ["SSC", "SFL", "FSC", "FSCW", "population"]


class CytoNormSavedModelTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.train_dir, self.output_dir, self.new_dir, self.apply_dir = (
            os.path.join(temp.name, name) for name in ("train", "out", "new", "applied")
        )
        os.mkdir(self.train_dir)
        os.mkdir(self.new_dir)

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
                            ("APPLY_INPUT_DIRECTORY", self.new_dir),
                            ("APPLY_OUTPUT_DIRECTORY", self.apply_dir),
                            ("apply_prev_model", False),
                            ("prev_model_path", None)):
            patcher = mock.patch.object(cytonorm_app, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        cytonorm_app.main()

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
        # Later files, one of them reusing a training file name for another batch.
        shutil.copy(os.path.join(self.train_dir, "s2.fcs"), os.path.join(self.new_dir, "s0.fcs"))
        shutil.copy(os.path.join(self.train_dir, "s1.fcs"), os.path.join(self.new_dir, "new.fcs"))
        self.write_metadata(self.new_dir, "file_name;batch", ["s0.fcs;friday", "new.fcs;monday"])

        self.apply()

        for new_name, trained_name in (("s0.fcs", "s2.fcs"), ("new.fcs", "s1.fcs")):
            np.testing.assert_array_equal(
                self.read_events(self.apply_dir, f"Norm_{new_name}"),
                self.read_events(self.output_dir, f"Norm_{trained_name}"),
            )
        self.assertEqual(len(glob.glob(os.path.join(self.apply_dir, "*apply_summary*.txt"))), 1)

    def test_rejects_batch_unknown_to_the_model(self):
        shutil.copy(os.path.join(self.train_dir, "s0.fcs"), self.new_dir)
        self.write_metadata(self.new_dir, "file_name;batch", ["s0.fcs;sunday"])

        with self.assertRaisesRegex(ValueError, "not part of the model"):
            self.apply()

        self.assertFalse(os.path.exists(self.apply_dir))


if __name__ == "__main__":
    unittest.main()

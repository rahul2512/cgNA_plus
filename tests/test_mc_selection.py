import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
import pandas as pd

from cgNA_plus.classes.cgDNAclass import cgDNA


def shape(endpoint_x):
    coordinates = np.zeros(30)
    coordinates[15] = endpoint_x
    coordinates[17] = 10
    return coordinates


class SelectMCSamplesTests(unittest.TestCase):
    def setUp(self):
        self.data = cgDNA.__new__(cgDNA)
        self.data.nbp = 2
        self.data.dofs = 30
        self.data.ground_state = shape(0)
        self.data.mc_samples = pd.DataFrame(
            np.column_stack([shape(x) for x in (0, 0.5, 1.5, 3.0)]),
            columns=[11, 22, 33, 44],
        )

    def test_cutoff_and_requested_count(self):
        original = self.data.mc_samples.copy()
        filtered = self.data.select_mc_samples(cutoff=0.1)
        self.assertEqual(list(filtered.columns), [11, 33, 44])
        limited = self.data.select_mc_samples(cutoff=0.1, n_samples=2)
        self.assertEqual(list(limited.columns), [11, 33])
        pd.testing.assert_frame_equal(self.data.mc_samples, original)

    def test_shortfall_is_reported(self):
        with self.assertWarnsRegex(UserWarning, "Selected 3 of 4"):
            result = self.data.select_mc_samples(cutoff=0.1, n_samples=4)
        self.assertEqual(list(result.columns), [11, 33, 44])

    def test_summary_distinguishes_rejected_and_unexamined_samples(self):
        output = StringIO()
        with redirect_stdout(output):
            self.data.select_mc_samples(cutoff=0.1, n_samples=2)
        summary = output.getvalue()
        self.assertIn("4 available, 3 examined, 2 selected, 1 rejected, 1 not examined", summary)
        self.assertIn("distance >= 0.1", summary)
        self.assertIn("ground-state distance = 10, minimum endpoint distance = 1", summary)
        self.assertIn("Requested number of samples: 2", summary)

        output = StringIO()
        with redirect_stdout(output):
            self.data.select_mc_samples(cutoff=0.1)
        self.assertIn("4 available, 4 examined, 3 selected, 1 rejected, 0 not examined", output.getvalue())

    def test_array_samples_and_invalid_inputs(self):
        self.data.mc_samples = self.data.mc_samples.to_numpy()
        self.assertEqual(self.data.select_mc_samples(0.1).shape, (30, 3))
        for cutoff in (0, -1, np.nan, np.inf):
            with self.subTest(cutoff=cutoff), self.assertRaises(ValueError):
                self.data.select_mc_samples(cutoff)
        with self.assertRaises(ValueError):
            self.data.select_mc_samples(0.1, n_samples=0)
        self.data.ground_state = np.zeros(30)
        with self.assertRaisesRegex(ValueError, "end-to-end"):
            self.data.select_mc_samples(0.1)
        self.data.mc_samples = None
        with self.assertRaisesRegex(ValueError, "MonteCarlo"):
            self.data.select_mc_samples(0.1)


if __name__ == "__main__":
    unittest.main()

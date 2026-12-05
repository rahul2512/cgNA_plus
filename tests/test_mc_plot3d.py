import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import plotly.graph_objects as go

from cgNA_plus.classes.cgDNAclass import cgDNA
from cgNA_plus.modules import cgDNAUtils as tools


class MonteCarloPlotTests(unittest.TestCase):
    def setUp(self):
        self.data = cgDNA.__new__(cgDNA)
        self.ground = np.arange(30, dtype=float) / 100
        self.samples = np.column_stack((self.ground, self.ground + 0.1))

    def test_sample_and_ground_state_geometry_and_style(self):
        with patch.object(go.Figure, "show", autospec=True) as show:
            self.assertIsNone(self.data.plot_mc_samples_3D(self.samples, self.ground))
        show.assert_called_once()
        fig = show.call_args.args[0]
        self.assertEqual(len(fig.data), 2)
        samples, ground = fig.data
        self.assertEqual(samples.line.color, "blue")
        self.assertEqual(ground.line.color, "red")
        self.assertGreaterEqual(ground.line.width, 3 * samples.line.width)
        for i in range(2):
            _, positions, *_ = tools.frames(self.samples[:, i])
            expected = np.array([positions[k] for k in sorted(positions)])
            start = i * (len(expected) + 1)
            actual = np.column_stack((samples.x[start:start + len(expected)],
                                      samples.y[start:start + len(expected)],
                                      samples.z[start:start + len(expected)]))
            np.testing.assert_allclose(actual.astype(float), expected)
            self.assertIsNone(samples.x[start + len(expected)])
        _, positions, *_ = tools.frames(self.ground)
        expected = np.array([positions[k] for k in sorted(positions)])
        np.testing.assert_allclose(np.column_stack((ground.x, ground.y, ground.z)), expected)
        self.assertEqual(fig.layout.scene.aspectmode, "data")

    def test_empty_samples_and_optional_save(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples"
            with patch.object(go.Figure, "show", autospec=True) as show:
                self.data.plot_mc_samples_3D(self.samples[:, :0], self.ground)
                self.assertEqual(len(show.call_args.args[0].data), 1)
                self.assertEqual(list(Path(directory).iterdir()), [])
                self.data.plot_mc_samples_3D(self.samples, self.ground, savename=path)
            html = path.with_suffix(".html").read_text(encoding="utf-8")
            self.assertIn('class="plotly-graph-div"', html)
            self.assertIn("MC samples", html)
            self.assertIn("Ground state", html)

    def test_static_image_save_is_forwarded(self):
        with patch.object(go.Figure, "show", autospec=True), \
             patch.object(go.Figure, "write_image", autospec=True) as write_image:
            self.data.plot_mc_samples_3D(self.samples, self.ground, savename="samples.png")
        self.assertEqual(write_image.call_args.args[1], "samples.png")


if __name__ == "__main__":
    unittest.main()

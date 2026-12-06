import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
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

    def test_dataframe_samples_plot_like_numpy(self):
        samples = pd.DataFrame(self.samples, columns=["first", "second"])
        with patch.object(go.Figure, "show", autospec=True) as show:
            self.data.plot_mc_samples_3D(samples, self.ground)
            self.data.plot_mc_samples_3D(self.samples, self.ground)
        dataframe_fig, array_fig = (call.args[0] for call in show.call_args_list)
        for dataframe_trace, array_trace in zip(dataframe_fig.data, array_fig.data):
            self.assertEqual(list(dataframe_trace.x), list(array_trace.x))
            self.assertEqual(list(dataframe_trace.y), list(array_trace.y))
            self.assertEqual(list(dataframe_trace.z), list(array_trace.z))

    def test_monte_carlo_and_trimmed_ttc_dataframe(self):
        data = cgDNA.__new__(cgDNA)
        data.nbp = 5
        data.dofs = 24 * data.nbp - 18
        data.ground_state = np.arange(data.dofs, dtype=float) / 1000
        data.stiff = np.eye(data.dofs)
        offsets = np.arange(2 * data.dofs, dtype=float).reshape(2, data.dofs) / 10000
        expected = data.ground_state[:, None] + offsets.T
        with patch("numpy.random.multivariate_normal", return_value=offsets):
            self.assertIs(data.MonteCarlo(2), data)
        self.assertIsInstance(data.mc_samples, pd.DataFrame)
        self.assertEqual(data.mc_samples.index.name, "coordinate")
        self.assertEqual(data.mc_samples.columns.name, "sample")
        np.testing.assert_allclose(data.mc_samples.to_numpy(), expected)

        with patch.object(data, "MonteCarlo"), patch("matplotlib.pyplot.show"):
            trimmed, ttc, tt0 = data.ttc_plot(2, Drop_base=1)
        self.assertIsInstance(trimmed, pd.DataFrame)
        np.testing.assert_allclose(trimmed.to_numpy(), expected[24:78])
        expected_ttc = sum(
            tools.TanTan(expected[24:78, i], np.eye(3)) for i in range(2)
        ) / 2
        np.testing.assert_allclose(ttc, expected_ttc)
        np.testing.assert_allclose(tt0, tools.TanTan(data.ground_state[24:78], np.eye(3)))

        with patch("numpy.random.multivariate_normal", return_value=offsets[:1]):
            data.MonteCarlo(1)
        self.assertEqual(data.mc_samples.shape, (data.dofs, 1))
        np.testing.assert_allclose(data.mc_samples.to_numpy(), expected[:, :1])

    def test_white_background_and_axes_visibility(self):
        """Test white background and show_axes parameter."""
        with patch.object(go.Figure, "show", autospec=True) as show:
            # Test with axes visible
            self.data.plot_mc_samples_3D(self.samples, self.ground, show_axes=True)
            fig_with_axes = show.call_args.args[0]
            self.assertEqual(fig_with_axes.layout.plot_bgcolor, "white")
            self.assertEqual(fig_with_axes.layout.paper_bgcolor, "white")
            # When axes are shown, they have titles
            self.assertIn("x", str(fig_with_axes.layout.scene.xaxis.title))
            self.assertIn("y", str(fig_with_axes.layout.scene.yaxis.title))
            self.assertIn("z", str(fig_with_axes.layout.scene.zaxis.title))
            
            # Test without axes
            self.data.plot_mc_samples_3D(self.samples, self.ground, show_axes=False)
            fig_no_axes = show.call_args.args[0]
            self.assertEqual(fig_no_axes.layout.plot_bgcolor, "white")
            self.assertEqual(fig_no_axes.layout.paper_bgcolor, "white")
            self.assertFalse(fig_no_axes.layout.scene.xaxis.visible)
            self.assertFalse(fig_no_axes.layout.scene.yaxis.visible)
            self.assertFalse(fig_no_axes.layout.scene.zaxis.visible)

    def test_default_show_axes_is_true(self):
        """Test that show_axes defaults to True."""
        with patch.object(go.Figure, "show", autospec=True) as show:
            # Call without show_axes parameter
            self.data.plot_mc_samples_3D(self.samples, self.ground)
            fig = show.call_args.args[0]
            # Should have axis titles (indicating axes are visible)
            self.assertIn("x", str(fig.layout.scene.xaxis.title))
            self.assertIn("y", str(fig.layout.scene.yaxis.title))
            self.assertIn("z", str(fig.layout.scene.zaxis.title))


if __name__ == "__main__":
    unittest.main()

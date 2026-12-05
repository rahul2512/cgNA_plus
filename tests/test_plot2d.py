import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import plotly.graph_objects as go

from cgNA_plus.classes.cgDNAclass import cgDNA
from cgNA_plus.modules.cgDNAUtils import DecomposeCoord


class Plot2DTests(unittest.TestCase):
    def make_structure(self, length=3, offset=0):
        data = cgDNA.__new__(cgDNA)
        data.nbp = length
        data.seq = "A" * length
        data.ground_state = np.arange(24 * length - 18, dtype=float) + offset
        return data

    def test_positions_values_and_four_figures(self):
        data = self.make_structure()
        coords = DecomposeCoord(data.ground_state)
        with patch.object(go.Figure, "show", autospec=True) as show:
            self.assertIsNone(data.plot2D())
        figures = [call.args[0] for call in show.call_args_list]
        self.assertEqual(len(figures), 4)
        for fig, x, rotation, translation in zip(
            figures,
            ([1, 2, 3], [1.5, 2.5], [2, 3], [1, 2]),
            (coords[0], coords[4], coords[6], coords[2]),
            (coords[1], coords[5], coords[7], coords[3]),
        ):
            self.assertEqual(len(fig.data), 6)
            for i, trace in enumerate(fig.data):
                np.testing.assert_array_equal(trace.x, x)
                np.testing.assert_array_equal(trace.y, rotation[i] if i < 3 else translation[i - 3])

    def test_comparison_and_degrees_include_phosphates(self):
        first = self.make_structure()
        second = self.make_structure(length=2, offset=100)
        with patch.object(go.Figure, "show", autospec=True) as show:
            first.plot2D(second, RotDeg=1, LineWidth=2)
        figures = [call.args[0] for call in show.call_args_list]
        for fig, index in zip(figures, (0, 4, 6, 2)):
            self.assertEqual(len(fig.data), 12)
            for n, data in enumerate((first, second)):
                traces = fig.data[n * 6:(n + 1) * 6]
                expected = DecomposeCoord(data.ground_state)[index]
                np.testing.assert_allclose(traces[0].y, expected[0] * 36 / np.pi)
                self.assertEqual({trace.line.width for trace in traces}, {2})
                self.assertEqual(len({trace.line.color for trace in traces}), 1)
                self.assertEqual(sum(bool(trace.showlegend) for trace in traces), 1)
            self.assertNotEqual(fig.data[0].line.color, fig.data[6].line.color)
            self.assertEqual(fig.layout.yaxis.title.text, "degrees")
            self.assertEqual(fig.layout.yaxis4.title.text, "angstrom")
            for axis in (fig.layout.yaxis2, fig.layout.yaxis3, fig.layout.yaxis5, fig.layout.yaxis6):
                self.assertIsNone(axis.title.text)

    def test_optional_html_save_and_invalid_inputs(self):
        data = self.make_structure()
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "coordinates"
            with patch.object(go.Figure, "show", autospec=True):
                with patch.object(Path, "write_text") as write_text:
                    data.plot2D()
                    write_text.assert_not_called()
                data.plot2D(savename=destination)
            html = destination.with_suffix(".html").read_text(encoding="utf-8")
            self.assertEqual(html.count('class="plotly-graph-div"'), 4)
            self.assertIn("Watson phosphate", html)
            self.assertIn("Crick phosphate", html)
        for kwargs in ({"RotDeg": 2}, {"LineWidth": 0}, {"savename": "coordinates.pdf"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                data.plot2D(**kwargs)


if __name__ == "__main__":
    unittest.main()

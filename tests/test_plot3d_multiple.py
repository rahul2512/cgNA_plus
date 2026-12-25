import unittest
from unittest.mock import patch

import numpy as np
import plotly.graph_objects as go

from cgNA_plus.modules.cgDNAUtils import _plot3D_multiple


class Plot3DMultipleTests(unittest.TestCase):
    def test_only_first_structure_has_legend_and_full_opacity(self):
        shapes = [np.zeros(30), np.zeros(30), np.zeros(30)]
        with patch.object(go.Figure, "show", autospec=True) as show:
            _plot3D_multiple("AT", shapes)

        traces = show.call_args.args[0].data
        self.assertEqual(len(traces), 6)
        self.assertTrue(all(trace.showlegend and trace.opacity == 0.8 for trace in traces[:2]))
        self.assertTrue(all(not trace.showlegend and trace.opacity == 0.1 for trace in traces[2:]))

    def test_first_structure_preserves_custom_opacity(self):
        shapes = [np.zeros(30), np.zeros(30)]
        with patch.object(go.Figure, "show", autospec=True) as show:
            _plot3D_multiple("AT", shapes, opacity=0.6)

        traces = show.call_args.args[0].data
        self.assertTrue(all(trace.opacity == 0.6 for trace in traces[:2]))
        self.assertTrue(all(trace.opacity == 0.1 for trace in traces[2:]))


if __name__ == "__main__":
    unittest.main()

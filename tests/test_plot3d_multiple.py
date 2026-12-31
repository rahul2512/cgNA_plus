import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from cgNA_plus.classes.cgDNAclass import cgDNA
from cgNA_plus.modules.cgDNAUtils import _plot3D_multiple


class Plot3DTrajTests(unittest.TestCase):
    def test_selects_custom_snapshots_or_default_samples(self):
        samples = pd.DataFrame([[3, 5], [4, 6]])
        custom = pd.DataFrame([[7], [8]])
        instance = SimpleNamespace(seq="AT", ground_state=[1, 2], mc_samples=samples)

        for snapshots, expected in (
            (custom, [[1, 7], [2, 8]]),
            (pd.DataFrame(index=[0, 1]), [[1], [2]]),
            (None, [[1, 3, 5], [2, 4, 6]]),
        ):
            with self.subTest(snapshots=snapshots), patch(
                "cgNA_plus.classes.cgDNAclass.tools._plot3D_multiple"
            ) as plot:
                cgDNA.plot3D_traj(instance, custom_snapshots=snapshots)
                pd.testing.assert_frame_equal(
                    plot.call_args.args[1], pd.DataFrame(expected)
                )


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

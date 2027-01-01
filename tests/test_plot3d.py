import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from cgNA_plus.classes.cgDNAclass import cgDNA
from cgNA_plus.modules import cgDNAUtils


class Plot3DTests(unittest.TestCase):
    def test_plots_both_phosphate_strands_and_preserves_base_meshes(self):
        seq = "ATCG"
        w = np.linspace(-0.2, 0.3, 24 * len(seq) - 18)
        _, _, _, _, _, _, Rpw, rpw, Rpc, rpc = cgDNAUtils.frames(w)
        expected = np.array(
            [rpw[i] for i in range(1, len(seq))]
            + [rpc[i] for i in range(len(seq) - 1)]
        )
        rotations = [Rpw[i] for i in range(1, len(seq))] + [
            Rpc[i] for i in range(len(seq) - 1)
        ]

        with patch.object(go.Figure, "show", autospec=True) as show:
            cgDNAUtils._plot3D(seq, w, opacity=0.5, show_background=False)

        fig = show.call_args.args[0]
        phosphates = [trace for trace in fig.data if trace.name == "Phosphate"]
        self.assertEqual(len(phosphates), 1)
        trace = phosphates[0]
        vertices = np.column_stack((trace.x, trace.y, trace.z)).reshape(-1, 4, 3)
        np.testing.assert_allclose(vertices.mean(axis=1), expected, atol=1e-14)
        local_vertices = np.array([
            [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1],
        ]) * (1.5 / np.sqrt(3))
        for tetrahedron, center, rotation in zip(vertices, expected, rotations):
            np.testing.assert_allclose(tetrahedron, local_vertices @ rotation.T + center)
        faces = np.column_stack((trace.i, trace.j, trace.k)).reshape(-1, 4, 3)
        for i, tetrahedron_faces in enumerate(faces):
            self.assertEqual(
                {tuple(sorted(face - 4 * i)) for face in tetrahedron_faces},
                {(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)},
            )
        self.assertEqual(trace.color, "#5f5174")
        self.assertEqual(trace.opacity, 0.5)
        self.assertEqual(len(trace.text), 8 * (len(seq) - 1))
        self.assertTrue(trace.text[0].startswith("Watson strand"))
        self.assertTrue(trace.text[-1].startswith("Crick strand"))
        self.assertEqual(
            {trace.name for trace in fig.data if trace.type == "mesh3d" and trace.name != "Phosphate"},
            set(seq),
        )
        self.assertFalse(fig.layout.scene.xaxis.visible)
        self.assertEqual(fig.layout.legend.title.text, "Component")

    def test_saved_html_includes_phosphates(self):
        seq = "ATCG"
        w = np.zeros(24 * len(seq) - 18)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "structure.html"
            with patch.object(go.Figure, "show", autospec=True):
                cgDNAUtils._plot3D(seq, w, savename=path)
            self.assertIn("Phosphate", path.read_text(encoding="utf-8"))

    def test_trajectory_phosphates_match_single_structures_and_opacity(self):
        seq = "ATCG"
        w = np.linspace(-0.2, 0.3, 24 * len(seq) - 18)
        snapshots = [w, w * 2]
        with patch.object(go.Figure, "show", autospec=True) as show:
            cgDNAUtils._plot3D_multiple(seq, pd.DataFrame(snapshots).T, opacity=0.7, opacity2=0.2)
            trajectory = show.call_args.args[0]
            for snapshot in snapshots:
                cgDNAUtils._plot3D(seq, snapshot)
            singles = [call.args[0] for call in show.call_args_list[1:]]

        phosphates = [trace for trace in trajectory.data if trace.name == "Phosphate"]
        self.assertEqual(len(phosphates), len(snapshots))
        self.assertEqual([trace.opacity for trace in phosphates], [0.7, 0.2])
        self.assertEqual([trace.showlegend for trace in phosphates], [True, False])
        self.assertEqual({trace.legendgroup for trace in phosphates}, {"phosphate"})
        for trace, single in zip(phosphates, singles):
            expected = next(item for item in single.data if item.name == "Phosphate")
            for coordinate in ("x", "y", "z", "i", "j", "k"):
                np.testing.assert_allclose(getattr(trace, coordinate), getattr(expected, coordinate))
            self.assertEqual(trace.color, expected.color)
            self.assertEqual(trace.text, expected.text)
        self.assertEqual(trajectory.layout.legend.title.text, "Component")

    def test_phosphates_can_be_hidden_in_both_plots(self):
        seq = "ATCG"
        w = np.zeros(24 * len(seq) - 18)
        with patch.object(go.Figure, "show", autospec=True) as show:
            cgDNAUtils._plot3D(seq, w, show_phosphate=False)
            cgDNAUtils._plot3D_multiple(seq, pd.DataFrame({0: w, 1: w}), show_phosphate=False)
        for call in show.call_args_list:
            fig = call.args[0]
            self.assertTrue(fig.data)
            self.assertNotIn("Phosphate", [trace.name for trace in fig.data])

    def test_public_plot_methods_forward_phosphate_option(self):
        data = cgDNA.__new__(cgDNA)
        data.seq = "ATCG"
        data.ground_state = np.zeros(24 * len(data.seq) - 18)
        data.mc_samples = pd.DataFrame({0: data.ground_state})
        with patch.object(cgDNAUtils, "_plot3D") as single, \
             patch.object(cgDNAUtils, "_plot3D_multiple") as multiple:
            data.plot3D(show_phosphate=False)
            data.plot3D_traj(show_phosphate=False)
        self.assertFalse(single.call_args.kwargs["show_phosphate"])
        self.assertFalse(multiple.call_args.kwargs["show_phosphate"])


if __name__ == "__main__":
    unittest.main()

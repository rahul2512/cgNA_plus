import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import plotly.graph_objects as go

from cgNA_plus.classes.cgDNAclass import cgDNA
from cgNA_plus.classes.dsDNAclass import dsDNA


class Plot3DTests(unittest.TestCase):
    def make_structure(self):
        dna = dsDNA()
        dna.ConstructFromShape(np.zeros(54), "ATC")
        for i in range(dna.nbp):
            dna.rw[i] = np.array([100.0 + 10 * i, -50.0, -30.0])
            dna.rc[i] = np.array([100.0 + 10 * i, -50.0, -30.0])
        return dna

    def test_grouped_meshes_preserve_geometry_and_hover_labels(self):
        dna = self.make_structure()
        crick, _, watson, _ = dna.getRigidBodies()
        with patch.object(go.Figure, "show", autospec=True) as show:
            self.assertIsNone(dna.plot3D())
            show.assert_called_once()
            fig = show.call_args.args[0]
        traces = {trace.name: trace for trace in fig.data}

        self.assertEqual(set(traces), {"A", "T", "C", "G"})
        self.assertEqual(len(fig.data), 4)
        self.assertEqual(traces["A"].color, "red")
        self.assertEqual(traces["T"].color, "blue")
        self.assertEqual(traces["C"].color, "yellow")
        self.assertEqual(traces["G"].color, "green")
        trace = traces["A"]
        np.testing.assert_allclose(
            np.column_stack((trace.x, trace.y, trace.z)),
            np.concatenate((watson[0], crick[1])),
        )
        self.assertEqual(len(trace.i), 24)
        self.assertEqual(max(max(trace.i), max(trace.j), max(trace.k)), 15)
        self.assertIn("Watson strand<br>Base A<br>Base pair 1", trace.text)
        self.assertIn("Crick strand<br>Base A<br>Base pair 2", trace.text)
        np.testing.assert_allclose(
            np.column_stack((traces["G"].x, traces["G"].y, traces["G"].z)),
            crick[2],
        )
        self.assertEqual(fig.layout.scene.aspectmode, "data")
        self.assertIsNone(fig.layout.scene.xaxis.range)
        self.assertIsNone(fig.layout.scene.yaxis.range)
        self.assertIsNone(fig.layout.scene.zaxis.range)
        self.assertEqual(fig.layout.legend.title.text, "Base")

    def test_display_does_not_write_a_file(self):
        dna = self.make_structure()
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            try:
                os.chdir(directory)
                with patch.object(go.Figure, "show", autospec=True) as show:
                    self.assertIsNone(dna.plot3D())
                    show.assert_called_once()
                self.assertEqual(os.listdir(directory), [])
            finally:
                os.chdir(previous)

    def test_empty_structure_raises(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            dsDNA().plot3D()

    def test_optional_html_save(self):
        dna = self.make_structure()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "structure"
            with patch.object(go.Figure, "show", autospec=True) as show:
                self.assertIsNone(dna.plot3D(savename=path))
                show.assert_called_once()
            html = path.with_suffix(".html").read_text(encoding="utf-8")
            self.assertIn('class="plotly-graph-div"', html)
            self.assertIn("Watson strand", html)
            with self.assertRaisesRegex(ValueError, "html"):
                dna.plot3D(savename=path.with_suffix(".pdf"))

    def test_cgdna_wrapper_constructs_frames_and_displays(self):
        data = cgDNA.__new__(cgDNA)
        data.Struct3D = dsDNA()
        with patch.object(data, "frames", side_effect=lambda: data.Struct3D.ConstructFromShape(
            np.zeros(30), "AT"
        )) as frames, patch.object(go.Figure, "show", autospec=True) as show:
            self.assertIsNone(data.plot3D())
            self.assertIsNone(data.plot3D())
            frames.assert_called_once_with()
            self.assertEqual(show.call_count, 2)

    def test_cgdna_wrapper_passes_save_path(self):
        data = cgDNA.__new__(cgDNA)
        data.Struct3D = self.make_structure()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wrapper.html"
            with patch.object(go.Figure, "show", autospec=True):
                self.assertIsNone(data.plot3D(savename=path))
            self.assertIn('class="plotly-graph-div"', path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

"""Focused regression test for fig2_equal_dimensions.png rendering.

Captures the figure produced by generate_rebuttal_figures
.plot_equal_dims_comparison (savefig redirected to a temp dir) and checks it
against the lead-frozen expected curves/refs in
reviewer_ablation_results/comment_1_2/audit/fig2_curves_before_na.json.
Rendering-only test: no re-analysis or model fitting.
"""

import importlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
FROZEN_PATH = (
    BASE_DIR
    / "reviewer_ablation_results"
    / "comment_1_2"
    / "audit"
    / "fig2_curves_before_na.json"
)

import generate_rebuttal_figures as g

FROZEN = json.loads(FROZEN_PATH.read_text())
ABL = pd.read_csv(g.RESULTS_DIR / "dimensionality_ablation.csv")

NEUTRAL_NOTE = (
    "Metrics vary with PCA dimensionality. Numeric reference lines are shown "
    "only for measured individual metrics.\n"
    "The vertical dotted line marks the reported PCA = 8 configuration."
)

# Panel order in the 3x2 grid, with the expected curve source.
PANEL_COLS = [
    ("Composite", FROZEN["composite"]),
    ("Mean_Eta2", FROZEN["columns"]["Mean_Eta2"]),
    ("Silhouette_Cosine", FROZEN["columns"]["Silhouette_Cosine"]),
    ("Calinski_Harabasz", FROZEN["columns"]["Calinski_Harabasz"]),
    ("Davies_Bouldin", FROZEN["columns"]["Davies_Bouldin"]),
    ("ARI_vs_Numeric", FROZEN["columns"]["ARI_vs_Numeric"]),
]
PANEL_REFS = {
    "Composite": None,
    "Mean_Eta2": FROZEN["display_numeric_refs"]["Mean_Eta2"],
    "Silhouette_Cosine": FROZEN["display_numeric_refs"]["Silhouette_Cosine"],
    "Calinski_Harabasz": FROZEN["display_numeric_refs"]["Calinski_Harabasz"],
    "Davies_Bouldin": FROZEN["display_numeric_refs"]["Davies_Bouldin"],
    "ARI_vs_Numeric": None,
}

DIMS = FROZEN["columns"]["PCA_dims"]
PCA8_X = DIMS.index(8)


def render_and_capture():
    """Render fig2 into a temp dir and return the captured Figure."""
    captured = {}
    real_subplots = g.plt.subplots

    def spy(*args, **kwargs):
        fig, axes = real_subplots(*args, **kwargs)
        captured["fig"] = fig
        return fig, axes

    with tempfile.TemporaryDirectory() as tmp:
        with mock.patch.object(g, "FIGS_DIR", Path(tmp)), mock.patch.object(
            g.plt, "subplots", side_effect=spy
        ):
            g.plot_equal_dims_comparison({"ablation": ABL})
        assert (Path(tmp) / "fig2_equal_dimensions.png").exists()
    return captured["fig"]


class TestFig2Rendering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fig = render_and_capture()
        cls.axes = cls.fig.axes

    def test_six_axes(self):
        self.assertEqual(len(self.axes), 6)

    def test_curve_values_match_frozen(self):
        for ax, (col, expected) in zip(self.axes, PANEL_COLS):
            curve = next(
                ln for ln in ax.get_lines()
                if ln.get_label() == "Strategy C + MiniLM"
            )
            np.testing.assert_allclose(
                curve.get_ydata(), np.asarray(expected, float),
                rtol=1e-9, atol=1e-12, err_msg=col,
            )
            np.testing.assert_array_equal(
                curve.get_xdata(), np.arange(len(DIMS))
            )

    def test_numeric_refs_only_on_measured_panels(self):
        for ax, (col, _) in zip(self.axes, PANEL_COLS):
            hlines = [
                ln for ln in ax.get_lines()
                if ln.get_label().startswith("Numeric")
            ]
            expected_ref = PANEL_REFS[col]
            if expected_ref is None:
                self.assertEqual(
                    hlines, [], f"{col} must not have a numeric reference"
                )
                legend_labels = [
                    t.get_text() for t in ax.get_legend().get_texts()
                ]
                self.assertEqual(legend_labels, ["Strategy C + MiniLM"])
            else:
                self.assertEqual(len(hlines), 1, col)
                self.assertAlmostEqual(
                    hlines[0].get_ydata()[0], expected_ref, places=9
                )

    def test_frozen_baseline_ref_values(self):
        self.assertEqual(PANEL_REFS["Silhouette_Cosine"], 0.1312)
        self.assertEqual(PANEL_REFS["Calinski_Harabasz"], 144.7685)
        self.assertEqual(PANEL_REFS["Davies_Bouldin"], 1.5169)
        self.assertEqual(PANEL_REFS["Mean_Eta2"], 0.3964)

    def test_pca8_dotted_line_all_panels(self):
        for ax in self.axes:
            vlines = [
                ln for ln in ax.get_lines()
                if ln.get_linestyle() == ":" or ln.get_linestyle() == "dotted"
            ]
            self.assertEqual(len(vlines), 1)
            self.assertEqual(vlines[0].get_xdata()[0], PCA8_X)

    def test_eta_panel_title(self):
        self.assertEqual(
            self.axes[1].get_title(), "Mean Domain η² (higher is better)"
        )

    def test_composite_frozen_landmarks(self):
        comp = FROZEN["composite"]
        self.assertAlmostEqual(comp[DIMS.index(8)], 0.931001050471817)
        self.assertAlmostEqual(comp[DIMS.index(6)], 0.9360860887360759)

    def test_neutral_note_no_dominance_text(self):
        texts = [t.get_text() for t in self.fig.texts]
        self.assertIn(NEUTRAL_NOTE, texts)
        joined = " ".join(texts)
        for obsolete in ("dominates", "SEMANTIC ENCODING", "not dimensionality"):
            self.assertNotIn(obsolete, joined)


if __name__ == "__main__":
    unittest.main()

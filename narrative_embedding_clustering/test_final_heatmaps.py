"""Focused tests for the two final-result heatmap renderers.

Covers: input non-mutation, numeric-baseline N/A handling (ARI and
Composite), the display-only legacy Euclidean baseline silhouette, the
renamed Mean Domain eta column, unchanged narrative scores, and warning-free
rendering to a temporary file.
"""

import importlib.util
import tempfile
import unittest
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
FINAL_DIR = PROJECT_ROOT / "final result"
INPUT_FILE = FINAL_DIR / "final_model_comparison.csv"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RAW_MOD = load_module(
    "plot_final_table_heatmap", FINAL_DIR / "plot_final_table_heatmap.py"
)
DECISION_MOD = load_module(
    "plot_model_comparison_heatmap", FINAL_DIR / "plot_model_comparison_heatmap.py"
)

# Code-template rows exactly as stored in final_model_comparison.csv
# (paper Strategy A/B/C = code Template C/B/A respectively).
NARRATIVE_ROWS = [
    ("Template A", "MiniLM", 0.4880, 282.2785, 1.0770, 0.1766, 0.4830),
    ("Template A", "MPNet", 0.4426, 353.7482, 1.3698, 0.1906, 0.4364),
    ("Template B", "MiniLM", 0.3787, 214.5022, 1.1898, 0.1836, 0.4864),
    ("Template B", "MPNet", 0.4614, 182.9747, 1.0376, 0.1428, 0.5104),
    ("Template C", "MiniLM", 0.0689, 43.2834, 1.8497, 0.0627, 0.1276),
    ("Template C", "MPNet", 0.0898, 42.1718, 2.0080, 0.0325, 0.0545),
]


def load_input():
    return pd.read_csv(INPUT_FILE)


class TestInputNonMutation(unittest.TestCase):
    def test_raw_prepare_does_not_mutate_input(self):
        df = load_input()
        snapshot = df.copy(deep=True)
        RAW_MOD.prepare_heatmap_data(df)
        pd.testing.assert_frame_equal(df, snapshot)

    def test_decision_compute_does_not_mutate_input(self):
        df = load_input()
        snapshot = df.copy(deep=True)
        DECISION_MOD.compute_decision_scores(df)
        pd.testing.assert_frame_equal(df, snapshot)


class TestRawHeatmapData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.annot, cls.color = RAW_MOD.prepare_heatmap_data(load_input())

    def test_baseline_ari_is_missing_and_annotated_na(self):
        baseline_idx = self.annot.index.str.contains("Numeric Baseline")
        self.assertEqual(baseline_idx.sum(), 1)
        self.assertTrue(
            pd.isna(self.annot.loc[baseline_idx, "ARI (vs Numeric)\nScore ↑"].iloc[0])
        )
        self.assertTrue(
            pd.isna(self.color.loc[baseline_idx, "ARI (vs Numeric)\nScore ↑"].iloc[0])
        )

    def test_baseline_silhouette_display_is_legacy_euclidean(self):
        baseline_idx = self.annot.index.str.contains("Numeric Baseline")
        self.assertAlmostEqual(
            self.annot.loc[baseline_idx, "Silhouette\nScore ↑"].iloc[0], 0.1312
        )

    def test_baseline_other_metrics_preserved(self):
        baseline_idx = self.annot.index.str.contains("Numeric Baseline")
        self.assertAlmostEqual(
            self.annot.loc[baseline_idx, "Calinski-Harabasz\nScore ↑"].iloc[0],
            144.7685,
        )
        self.assertAlmostEqual(
            self.annot.loc[baseline_idx, "Davies-Bouldin\nScore ↓"].iloc[0],
            1.5169,
        )
        self.assertAlmostEqual(
            self.annot.loc[baseline_idx, "Mean Domain $\\eta^2$\nScore ↑"].iloc[0],
            0.3963536151906891,
        )

    def test_all_six_narrative_raw_scores_unchanged(self):
        label_map = {
            "Template A": "Strategy C",
            "Template B": "Strategy B",
            "Template C": "Strategy A",
        }
        for template, model, sil, ch, db, ari, eta in NARRATIVE_ROWS:
            label = label_map[template] + " + " + model
            rows = [i for i in self.annot.index if i.startswith(label)]
            self.assertEqual(len(rows), 1, label)
            row = self.annot.loc[rows[0]]
            self.assertAlmostEqual(row["Silhouette\nScore ↑"], sil, places=4)
            self.assertAlmostEqual(row["Calinski-Harabasz\nScore ↑"], ch, places=4)
            self.assertAlmostEqual(row["Davies-Bouldin\nScore ↓"], db, places=4)
            self.assertAlmostEqual(row["ARI (vs Numeric)\nScore ↑"], ari, places=4)
            self.assertAlmostEqual(
                row["Mean Domain $\\eta^2$\nScore ↑"], eta, places=4
            )

    def test_eta_column_renamed(self):
        self.assertIn("Mean Domain $\\eta^2$\nScore ↑", self.annot.columns)


class TestStaleBaselineAriRegression(unittest.TestCase):
    """A stale baseline ARI (1.0 or a narrative value like 0.1836) must not
    reintroduce a comparative ARI/composite for the numeric baseline."""

    def _with_baseline_ari(self, value):
        df = load_input()
        mask = df["Template"].astype(str).str.contains("Numeric", na=False)
        df.loc[mask, "ARI (vs Numeric)"] = value
        return df

    def test_stale_ari_ignored_raw(self):
        for stale in (1.0, 0.1836):
            df = self._with_baseline_ari(stale)
            snapshot = df.copy(deep=True)
            annot, color = RAW_MOD.prepare_heatmap_data(df)
            pd.testing.assert_frame_equal(df, snapshot)
            baseline = annot.index.str.contains("Numeric Baseline")
            self.assertTrue(
                pd.isna(annot.loc[baseline, "ARI (vs Numeric)\nScore ↑"].iloc[0]),
                f"stale ARI {stale} leaked into raw annotations",
            )
            self.assertTrue(
                pd.isna(color.loc[baseline, "ARI (vs Numeric)\nScore ↑"].iloc[0]),
                f"stale ARI {stale} leaked into raw colors",
            )

    def test_stale_ari_ignored_decision(self):
        for stale in (1.0, 0.1836):
            df = self._with_baseline_ari(stale)
            snapshot = df.copy(deep=True)
            _, plot_data = DECISION_MOD.compute_decision_scores(df)
            pd.testing.assert_frame_equal(df, snapshot)
            row = plot_data.loc[
                plot_data.index.str.contains("Numeric Baseline")
            ].iloc[0]
            self.assertTrue(
                pd.isna(row["ARI (vs Numeric)\nScore ↑"]),
                f"stale ARI {stale} leaked into decision ARI",
            )
            self.assertTrue(
                pd.isna(row["Composite ↑"]),
                f"stale ARI {stale} leaked into decision Composite",
            )


class TestDecisionScores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df_norm, cls.plot = DECISION_MOD.compute_decision_scores(load_input())

    def test_baseline_ari_and_composite_na(self):
        row = self.plot.loc[self.plot.index.str.contains("Numeric Baseline")].iloc[0]
        self.assertTrue(pd.isna(row["ARI (vs Numeric)\nScore ↑"]))
        self.assertTrue(pd.isna(row["Composite ↑"]))

    def test_baseline_internal_and_eta_unchanged(self):
        row = self.plot.loc[self.plot.index.str.contains("Numeric Baseline")].iloc[0]
        self.assertAlmostEqual(row["Internal\nScore ↑"], 0.4140, places=4)
        self.assertAlmostEqual(
            row["Mean Domain $\\eta^2$\nScore ↑"], 0.7766, places=4
        )

    def test_narrative_scores_match_independent_normalization(self):
        stats = pd.DataFrame(
            NARRATIVE_ROWS,
            columns=["Template", "Model", "sil", "ch", "db", "ari", "eta"],
        )
        sil_min, sil_max = stats["sil"].min(), stats["sil"].max()
        ch_max, db_min = stats["ch"].max(), stats["db"].min()
        ari_max, eta_max = stats["ari"].max(), stats["eta"].max()
        label_map = {
            "Template A": "Strategy C",
            "Template B": "Strategy B",
            "Template C": "Strategy A",
        }
        for _, r in stats.iterrows():
            label = label_map[r["Template"]] + " + " + r["Model"]
            rows = [i for i in self.plot.index if i.startswith(label)]
            self.assertEqual(len(rows), 1, label)
            got = self.plot.loc[rows[0]]
            sil_n = np.clip((r["sil"] - sil_min) / (sil_max - sil_min), 0, 1)
            internal = (sil_n + r["ch"] / ch_max + db_min / r["db"]) / 3
            ari_n = r["ari"] / ari_max
            eta_n = r["eta"] / eta_max
            composite = (internal + ari_n + eta_n) / 3
            self.assertAlmostEqual(got["Internal\nScore ↑"], internal, places=6)
            self.assertAlmostEqual(
                got["ARI (vs Numeric)\nScore ↑"], ari_n, places=6
            )
            self.assertAlmostEqual(
                got["Mean Domain $\\eta^2$\nScore ↑"], eta_n, places=6
            )
            self.assertAlmostEqual(got["Composite ↑"], composite, places=6)

    def test_strategy_c_minilm_composite_value(self):
        row = self.plot.loc[
            self.plot.index.str.contains(r"Strategy C \+ MiniLM")
        ].iloc[0]
        self.assertAlmostEqual(row["Composite ↑"], 0.9311, places=4)


class TestRenderingWarnings(unittest.TestCase):
    def test_raw_render_without_warnings(self):
        annot, color = RAW_MOD.prepare_heatmap_data(load_input())
        with tempfile.TemporaryDirectory() as tmp:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                RAW_MOD.render_heatmap(annot, color, Path(tmp) / "raw.png")
            self.assertTrue((Path(tmp) / "raw.png").exists())
            self.assertEqual(
                [str(w.message) for w in caught], [],
                "unexpected warnings during raw render",
            )

    def test_decision_render_without_warnings(self):
        _, plot_data = DECISION_MOD.compute_decision_scores(load_input())
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                DECISION_MOD.render_heatmap(
                    plot_data,
                    output_paths=[tmp / "decision.png"],
                    scores_paths=[tmp / "scores.csv"],
                )
            self.assertTrue((tmp / "decision.png").exists())
            exported = pd.read_csv(tmp / "scores.csv", index_col=0)
            self.assertTrue(
                exported.loc[
                    exported.index.str.contains("Numeric Baseline"), "Composite ↑"
                ].isna().all()
            )
            self.assertEqual(
                [str(w.message) for w in caught], [],
                "unexpected warnings during decision render",
            )


if __name__ == "__main__":
    unittest.main()

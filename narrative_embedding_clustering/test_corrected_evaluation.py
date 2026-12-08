"""Focused software tests for the corrected fold-local evaluation plumbing.

Unit/fixture checks only: the sole model fit is a tiny synthetic GMM unit
fixture (20x3, n_init=1) for the parameter-count formula; no research
evaluation reruns and no research-metric recomputation. Fixture tables use
fixed literal values, not scored data.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import corrected_evaluation
import plot_corrected_evaluation as plots
import reviewer_ablation
from revision_checks import FEATURE_PATH, FEATURES, SUBJECTS, load_module, read_csv

BUILDER = load_module("fold_local_narrative_builder", HERE / "01_build_narratives.py")
OUTPUTS = HERE / "outputs"
MINILM = "all_MiniLM_L6_v2"

NARRATIVE_FILES = {
    "A": OUTPUTS / "template_A" / MINILM / "narratives.csv",
    "B": OUTPUTS / "template_B" / MINILM / "narratives_B.csv",
    "C": OUTPUTS / "template_C" / MINILM / "narratives_C.csv",
}


def features_df():
    df = read_csv(FEATURE_PATH)[["IDCode"] + FEATURES]
    return df.sort_values("IDCode").reset_index(drop=True)


class TestNarrativePreservation(unittest.TestCase):
    """A: saved MiniLM texts preserved; training-reference invariance."""

    @classmethod
    def setUpClass(cls):
        cls.df = features_df()

    def test_saved_texts_templates_abc(self):
        self.assertEqual(len(self.df), 537)
        for template, path in NARRATIVE_FILES.items():
            saved = pd.read_csv(path, dtype={"IDCode": str})
            built = BUILDER.build_narratives(self.df, template=template)
            merged = saved.merge(built, on="IDCode", suffixes=("_saved", "_built"))
            self.assertEqual(len(merged), 537, template)
            self.assertTrue(
                merged.narrative_text_saved.eq(merged.narrative_text_built).all(),
                f"template {template}: saved narrative text differs",
            )

    def test_reference_invariance(self):
        df = self.df
        train, test = df.iloc[:100].copy(), df.iloc[100:110].copy()
        base = BUILDER.build_narratives(test, reference_df=train, template="A")

        extreme = test.copy()
        for col in FEATURES:
            extreme[col] = -1e6
        appended = BUILDER.build_narratives(
            pd.concat([test, extreme], ignore_index=True),
            reference_df=train, template="A")
        self.assertTrue(
            (base.narrative_text.to_numpy()
             == appended.narrative_text.iloc[:10].to_numpy()).all(),
            "appended holdout rows changed earlier test texts")

        perturbed = test.copy()
        perturbed.loc[perturbed.index[1:], FEATURES[0]] = 999.0
        again = BUILDER.build_narratives(perturbed, reference_df=train, template="A")
        self.assertEqual(base.narrative_text.iloc[0], again.narrative_text.iloc[0],
                         "changing another holdout's values changed the first row's text")

        injected_train = train.assign(**{s: 50.0 for s in SUBJECTS}, gmm_aicc_best_label=0)
        injected_test = test.assign(**{s: 99.0 for s in SUBJECTS},
                                    narrative_gmm_aicc_best_label=1)
        injected = BUILDER.build_narratives(
            injected_test, reference_df=injected_train, template="A")
        self.assertTrue(
            (base.narrative_text.to_numpy() == injected.narrative_text.to_numpy()).all(),
            "injected target/label columns changed narrative text")


class TestInformationMatchedPayload(unittest.TestCase):
    """B: identical numeric payloads across sentence/token/phrase templates."""

    @classmethod
    def setUpClass(cls):
        cls.df = features_df()
        cls.train = cls.df.iloc[:100]

    def test_identical_numeric_payloads(self):
        test = self.df.iloc[100:]
        texts = {
            t: BUILDER.build_narratives(test, reference_df=self.train, template=t)
            for t in ("A", "CONTROLLED_TOKENS", "CONTROLLED_PHRASE")
        }
        for row in range(len(test)):
            payload = [corrected_evaluation.numeric_payload(texts[t].narrative_text.iloc[row])
                       for t in ("A", "CONTROLLED_TOKENS", "CONTROLLED_PHRASE")]
            self.assertEqual(payload[0], payload[1], f"row {row}: tokens differ")
            self.assertEqual(payload[0], payload[2], f"row {row}: phrases differ")
            self.assertEqual(len(payload[0]), 8, f"row {row}: expected 8 numeric fields")


class TestGmmParameterCount(unittest.TestCase):
    """C: AICc parameter counts match fitted sklearn GMMs (unit test only)."""

    def test_counts(self):
        expected = {"full": 19, "diag": 13, "tied": 13, "spherical": 9}
        for cov, count in expected.items():
            self.assertEqual(corrected_evaluation.gmm_parameter_count(2, 3, cov), count)
        rng = np.random.RandomState(0)
        sample = rng.normal(size=(20, 3))
        for cov in expected:
            gm = GaussianMixture(n_components=2, covariance_type=cov,
                                 random_state=0, n_init=1).fit(sample)
            self.assertEqual(gm._n_parameters(),
                             corrected_evaluation.gmm_parameter_count(2, 3, cov))


SUBJECT_ROWS = SUBJECTS
CONDITIONS = plots.CONDITIONS


def fixture_dir(root, status="complete", signature="sig-fixture"):
    """Build a fake frozen corrected_evaluation output with fixed literals."""
    out = Path(root)
    out.mkdir(parents=True, exist_ok=True)
    rng_rows = []
    r2 = {"Narrative_Clusters": 0.40, "Numeric_Clusters": -0.05,
          "Raw_Features": 0.50, "Nar_Clusters+Raw": 0.55,
          "Num_Clusters+Raw": 0.52, "Matched_Tokens": 0.20,
          "Matched_Phrases": -0.05}
    for s_i, subj in enumerate(SUBJECT_ROWS):
        for cond in CONDITIONS:
            rng_rows.append({"Subject": subj, "Condition": cond, "N": 537,
                             "R2": r2[cond] - 0.01 * s_i, "MAE": 5.0})
    pd.DataFrame(rng_rows).to_csv(out / "predictive_validity_cv.csv", index=False)

    fold_rows = [{"Fold": f, "Subject": s, "Condition": c, "R2": 0.1 * f,
                  "N_test": 107, "N_train": 430, "MAE": 5.0}
                 for f in range(1, 6) for s in SUBJECT_ROWS for c in CONDITIONS]
    pd.DataFrame(fold_rows).to_csv(out / "predictive_folds.csv", index=False)

    diff_rows = [{"Comparison": comp, "Subject": "Macro_mean",
                  "Fold": f, "Left_R2": 0.4, "Right_R2": 0.3,
                  "Delta_R2": 0.05 + 0.01 * f}
                 for comp in ["Narrative_vs_Numeric"] + plots.SECONDARY_COMPARISONS
                 for f in range(1, 6)]
    pd.DataFrame(diff_rows).to_csv(out / "paired_fold_differences.csv", index=False)

    stat_rows = []
    for comp in ["Narrative_vs_Numeric"] + plots.SECONDARY_COMPARISONS:
        stat_rows.append({
            "Comparison": comp, "Subject": "Macro_mean",
            "mean_delta_r2": 0.07, "corrected_ci95_low": 0.01,
            "corrected_ci95_high": 0.13, "corrected_t_p_two_sided": 0.04,
            "wilcoxon_exact_two_sided_p": 0.0625,
        })
    pd.DataFrame(stat_rows).to_csv(out / "paired_statistics.csv", index=False)

    geo_rows = []
    for f in range(1, 6):
        for view in plots.GEOMETRY_VIEWS:
            for c_i, cond in enumerate(plots.GEOMETRY_PARTITIONS):
                val = np.nan if (f == 3 and cond == "Numeric_Clusters") else 0.1 * c_i
                geo_rows.append({"Fold": f, "View": view, "Condition": cond,
                                 "Metric": "Euclidean silhouette",
                                 "Silhouette": val, "N_test": 107, "K_test": 4})
    pd.DataFrame(geo_rows).to_csv(out / "shared_geometry.csv", index=False)

    k_fixture = {"Numeric_Clusters": [5, 4, 4, 4, 4],
                 "Narrative_Clusters": [10, 10, 10, 10, 10],
                 "Matched_Tokens": [6, 5, 5, 5, 7],
                 "Matched_Phrases": [6, 10, 10, 10, 6]}
    n_test_by_fold = {1: 108, 2: 108, 3: 107, 4: 107, 5: 107}
    sel_rows = [{"Fold": f, "Condition": cond, "K": k_fixture[cond][f - 1],
                 "Covariance": "tied", "N_train": 537 - n_test_by_fold[f],
                 "N_test": n_test_by_fold[f]}
                for f in range(1, 6) for cond in plots.GEOMETRY_PARTITIONS]
    pd.DataFrame(sel_rows).to_csv(out / "fold_model_selection.csv", index=False)

    summary = {
        "status": status, "signature": signature, "n_students": 537,
        # Mean of the five subject rows r2[c] - .01 * s_i for s_i in 0..4.
        "pooled_oof_macro_r2": {c: r2[c] - 0.02 for c in CONDITIONS},
    }
    (out / "evaluation_summary.json").write_text(json.dumps(summary))
    (out / "run_signature.json").write_text(json.dumps({"signature": signature}))
    return out


class TestPlottingFixtures(unittest.TestCase):
    """D: frozen-fixture validation and rendering, temp directories only."""

    def _render(self, tmp, mutate=None):
        results = fixture_dir(Path(tmp) / "results")
        mutate and mutate(results)
        figs = Path(tmp) / "figs"
        figs.mkdir()
        return results, figs

    def test_rejects_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            results, figs = self._render(tmp, mutate=lambda d: (d / "evaluation_summary.json").write_text(
                json.dumps({"status": "running", "signature": "sig-fixture",
                            "pooled_oof_macro_r2": {}})))
            with self.assertRaises((RuntimeError, ValueError)):
                plots.render_all(results, figs)

    def test_rejects_signature_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            results, figs = self._render(tmp, mutate=lambda d: (d / "run_signature.json").write_text(
                json.dumps({"signature": "different"})))
            with self.assertRaises((RuntimeError, ValueError)):
                plots.render_all(results, figs)

    def test_rejects_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            results, figs = self._render(tmp, mutate=lambda d: (d / "shared_geometry.csv").unlink())
            with self.assertRaises((RuntimeError, ValueError)):
                plots.render_all(results, figs)

    def test_rejects_duplicate_and_missing_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            def dup(d):
                cv = pd.read_csv(d / "predictive_validity_cv.csv")
                pd.concat([cv, cv.iloc[:1]]).to_csv(d / "predictive_validity_cv.csv", index=False)
            results, figs = self._render(tmp, mutate=dup)
            with self.assertRaises((RuntimeError, ValueError)):
                plots.render_all(results, figs)
        with tempfile.TemporaryDirectory() as tmp:
            def miss(d):
                cv = pd.read_csv(d / "predictive_validity_cv.csv")
                cv = cv[~((cv.Subject == "S6") & (cv.Condition == "Raw_Features"))]
                cv.to_csv(d / "predictive_validity_cv.csv", index=False)
            results, figs = self._render(tmp, mutate=miss)
            with self.assertRaises((RuntimeError, ValueError)):
                plots.render_all(results, figs)

    def test_rejects_unexpected_condition(self):
        with tempfile.TemporaryDirectory() as tmp:
            def bad(d):
                cv = pd.read_csv(d / "predictive_validity_cv.csv")
                cv.loc[cv.Condition == "Raw_Features", "Condition"] = "Unknown_Cond"
                cv.to_csv(d / "predictive_validity_cv.csv", index=False)
            results, figs = self._render(tmp, mutate=bad)
            with self.assertRaises((RuntimeError, ValueError)):
                plots.render_all(results, figs)

    def test_rejects_macro_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            def bad(d):
                s = json.loads((d / "evaluation_summary.json").read_text())
                s["pooled_oof_macro_r2"]["Narrative_Clusters"] += 0.01
                (d / "evaluation_summary.json").write_text(json.dumps(s))
            results, figs = self._render(tmp, mutate=bad)
            with self.assertRaises((RuntimeError, ValueError)):
                plots.render_all(results, figs)

    def test_rejects_missing_fold(self):
        with tempfile.TemporaryDirectory() as tmp:
            def bad(d):
                folds = pd.read_csv(d / "predictive_folds.csv")
                folds = folds[~((folds.Fold == 3) & (folds.Subject == "S1")
                                & (folds.Condition == "Raw_Features"))]
                folds.to_csv(d / "predictive_folds.csv", index=False)
            results, figs = self._render(tmp, mutate=bad)
            with self.assertRaises((RuntimeError, ValueError)):
                plots.render_all(results, figs)

    def test_rejects_missing_geometry_fold(self):
        with tempfile.TemporaryDirectory() as tmp:
            def bad(d):
                geo = pd.read_csv(d / "shared_geometry.csv")
                geo = geo[~((geo.Fold == 2)
                            & (geo.View == plots.GEOMETRY_VIEWS[0])
                            & (geo.Condition == plots.GEOMETRY_PARTITIONS[0]))]
                geo.to_csv(d / "shared_geometry.csv", index=False)
            results, figs = self._render(tmp, mutate=bad)
            with self.assertRaises((RuntimeError, ValueError)):
                plots.render_all(results, figs)

    def test_rejects_missing_selection_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            def bad(d):
                sel = pd.read_csv(d / "fold_model_selection.csv")
                sel = sel[~((sel.Fold == 2)
                            & (sel.Condition == "Matched_Tokens"))]
                sel.to_csv(d / "fold_model_selection.csv", index=False)
            results, figs = self._render(tmp, mutate=bad)
            with self.assertRaises((RuntimeError, ValueError)):
                plots.render_all(results, figs)

    def test_rejects_duplicate_selection_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            def bad(d):
                sel = pd.read_csv(d / "fold_model_selection.csv")
                pd.concat([sel, sel.iloc[:1]]).to_csv(
                    d / "fold_model_selection.csv", index=False)
            results, figs = self._render(tmp, mutate=bad)
            with self.assertRaises((RuntimeError, ValueError)):
                plots.render_all(results, figs)

    def test_rejects_noninteger_selection_k(self):
        with tempfile.TemporaryDirectory() as tmp:
            def bad(d):
                sel = pd.read_csv(d / "fold_model_selection.csv")
                sel["K"] = sel["K"].astype(float)
                sel.loc[0, "K"] = 4.5
                sel.to_csv(d / "fold_model_selection.csv", index=False)
            results, figs = self._render(tmp, mutate=bad)
            with self.assertRaises((RuntimeError, ValueError)):
                plots.render_all(results, figs)

    def test_rejects_inconsistent_fold_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            def bad(d):
                sel = pd.read_csv(d / "fold_model_selection.csv")
                sel.loc[(sel.Fold == 1)
                        & (sel.Condition == "Matched_Tokens"), "N_test"] = 50
                sel.to_csv(d / "fold_model_selection.csv", index=False)
            results, figs = self._render(tmp, mutate=bad)
            with self.assertRaises((RuntimeError, ValueError)):
                plots.render_all(results, figs)

    def test_default_figures_dir_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = fixture_dir(Path(tmp) / "results")
            paths = plots.render_all(results)
            self.assertTrue((results / "figures").is_dir())
            self.assertEqual(len(paths), 12)
            for path in paths:
                self.assertTrue(path.is_file())
                self.assertIn(results / "figures", path.parents)

    def test_render_all_assets_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            results, figs = self._render(tmp)
            kept = []
            real_save = plots._save

            def keep(fig, figures_dir, stem):
                kept.append((stem, fig))
                return real_save(fig, figures_dir, stem)

            with mock.patch.object(plots, "_save", keep):
                paths = plots.render_all(results, figs)

            stems = {"fig10_predictive_validity", "fig12_information_matched_ablation",
                     "fig13_shared_geometry", "fig14_paired_differences"}
            self.assertEqual({k for k, _ in kept}, stems)
            self.assertEqual(len(paths), 12)
            for stem in stems:
                for ext in ("png", "pdf", "svg"):
                    self.assertTrue((figs / f"{stem}.{ext}").is_file(), f"{stem}.{ext}")

            fig10 = dict(kept)["fig10_predictive_validity"]
            self.assertLess(fig10.axes[0].get_ylim()[0], -0.05,
                            "negative R2 clipped in fig10 left panel")
            self.assertLess(fig10.axes[1].get_xlim()[0], -0.05,
                            "negative R2 clipped in fig10 right panel")
            texts = set()
            for _, fig in kept:
                for ax in fig.axes:
                    texts.update(t.get_text() for t in ax.texts)
                    texts.update(t.get_text() for t in ax.get_xticklabels())
                    texts.update(t.get_text() for t in ax.get_yticklabels())
                self.assertIsNotNone(fig._suptitle)
                self.assertIn("Five-Fold Cross-Validation:",
                              fig._suptitle.get_text())
                self.assertNotIn("\n", fig._suptitle.get_text())
                texts.add(fig._suptitle.get_text())
            self.assertIn("S4", texts)
            self.assertIn("S5", texts)
            self.assertNotIn("S6", texts)
            self.assertEqual(
                {t.get_text() for t in fig10.axes[0].get_xticklabels()},
                {"S1", "S2", "S3", "S4", "S5"})
            self.assertFalse(any("External Predictive Validity" in t for t in texts))


class TestFoldSelectionLabels(unittest.TestCase):
    """E: provenance label helpers on literal synthetic selection frames."""

    @staticmethod
    def _selection():
        k = {"Numeric_Clusters": [5, 4, 4, 4, 4],
             "Narrative_Clusters": [10, 10, 10, 10, 10],
             "Matched_Tokens": [6, 5, 5, 5, 7],
             "Matched_Phrases": [6, 10, 10, 10, 6]}
        return pd.DataFrame(
            [{"Fold": f, "Condition": c, "K": k[c][f - 1],
              "Covariance": "tied", "N_train": 430, "N_test": 107}
             for f in range(1, 6) for c in plots.GEOMETRY_PARTITIONS])

    def test_k_label_single_and_range(self):
        data = {"selection": self._selection()}
        self.assertEqual(plots._k_label(data, "Narrative_Clusters"), "K=10")
        self.assertEqual(plots._k_label(data, "Numeric_Clusters"), "K=4-5")
        self.assertEqual(plots._k_label(data, "Matched_Tokens"), "K=5-7")
        self.assertEqual(plots._k_label(data, "Matched_Phrases"), "K=6-10")

    def test_k_label_maps_combination_branches(self):
        data = {"selection": self._selection()}
        self.assertEqual(plots._k_label(data, "Nar_Clusters+Raw"), "K=10")
        self.assertEqual(plots._k_label(data, "Num_Clusters+Raw"), "K=4-5")
        self.assertEqual(plots._k_label(data, "Raw_Features"), "")

    def test_display_labels_cover_all_conditions(self):
        data = {"selection": self._selection()}
        labels = plots._display_labels(data)
        self.assertEqual(set(labels), set(plots.CONDITIONS))
        for cond in plots.CONDITIONS:
            self.assertIsInstance(labels[cond], str)
            self.assertTrue(labels[cond])
            self.assertNotIn("K=", labels[cond])
        self.assertIn("clusters only", labels["Narrative_Clusters"])
        self.assertIn("clusters only", labels["Numeric_Clusters"])
        self.assertIn("+ raw numeric features", labels["Nar_Clusters+Raw"])
        self.assertIn("+ raw numeric features", labels["Num_Clusters+Raw"])
        self.assertIn("features only", labels["Raw_Features"])


class TestAblationIntegration(unittest.TestCase):
    def test_wrapper_delegates(self):
        with mock.patch("corrected_evaluation.run_evaluation",
                        return_value="sentinel") as m:
            self.assertEqual(reviewer_ablation.run_predictive_validity(), "sentinel")
            m.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()

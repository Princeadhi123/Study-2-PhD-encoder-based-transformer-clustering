"""Render the corrected fold-local evaluation's frozen outputs only.

Reads the immutable CSV/JSON artifacts under
reviewer_ablation_results/corrected_evaluation/ and produces figures.
No model fitting, no re-derived statistics, no fallbacks or hardcoded
metric values: every plotted number comes from the frozen files, and the
renderer refuses incomplete, mismatched or duplicated data.
"""

import argparse
import json
import shutil
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "reviewer_ablation_results/corrected_evaluation"
PUBLISH_DIR = HERE / "reviewer_ablation_results" / "figures"
DEFAULT_FIGURES_DIR = RESULTS_DIR / "figures"
LEGACY_ARCHIVE = PUBLISH_DIR / "fig10_predictive_validity_legacy_K4.png"

SUBJECTS = ["S1", "S2", "S3", "S5", "S6"]
# Display domains sequentially; preserve source column identifiers.
SUBJECT_DISPLAY_LABELS = {"S1": "S1", "S2": "S2", "S3": "S3",
                          "S5": "S4", "S6": "S5"}
CONDITIONS = [
    "Narrative_Clusters", "Numeric_Clusters", "Raw_Features",
    "Nar_Clusters+Raw", "Num_Clusters+Raw", "Matched_Tokens", "Matched_Phrases",
]
CORE_CONDITIONS = [
    "Raw_Features", "Nar_Clusters+Raw", "Num_Clusters+Raw",
    "Numeric_Clusters", "Narrative_Clusters",
]
GEOMETRY_PARTITIONS = [
    "Numeric_Clusters", "Matched_Tokens", "Matched_Phrases", "Narrative_Clusters",
]
GEOMETRY_VIEWS = ["Numeric_standardized", "Sentence_PCA8"]
SECONDARY_COMPARISONS = [
    "Sentence_vs_Matched_Phrases", "Matched_Phrases_vs_Tokens",
    "Narrative_plus_Raw_vs_Raw", "Numeric_plus_Raw_vs_Raw",
]
COMPARISON_LABELS = {
    "Narrative_vs_Numeric": "Narrative vs Numeric",
    "Sentence_vs_Matched_Phrases": "Sentence vs Matched phrases",
    "Matched_Phrases_vs_Tokens": "Matched categorical phrases\n"
                                 "vs. matched numeric-value text",
    "Narrative_plus_Raw_vs_Raw": "Strategy C clusters + raw numeric features\n"
                                 "vs raw numeric features",
    "Numeric_plus_Raw_vs_Raw": "Numeric clusters + raw numeric features\n"
                               "vs raw numeric features",
}

# Established palette: blue narrative, grey numeric, green raw.
C_NARRATIVE = "#2196F3"
C_NUMERIC = "#9E9E9E"
C_RAW = "#4CAF50"
C_NAR_RAW = "#1565C0"
C_NUM_RAW = "#616161"
# Distinct teal/gold for the information-matched controls.
C_TOKENS = "#00897B"
C_PHRASES = "#F9A825"
CONDITION_COLORS = {
    "Narrative_Clusters": C_NARRATIVE,
    "Numeric_Clusters": C_NUMERIC,
    "Raw_Features": C_RAW,
    "Nar_Clusters+Raw": C_NAR_RAW,
    "Num_Clusters+Raw": C_NUM_RAW,
    "Matched_Tokens": C_TOKENS,
    "Matched_Phrases": C_PHRASES,
}
DISPLAY_LABELS = {
    "Narrative_Clusters": "Strategy C + MiniLM\nclusters only",
    "Numeric_Clusters": "Numeric baseline\nclusters only",
    "Raw_Features": "Raw numeric\nfeatures only",
    "Nar_Clusters+Raw": "Strategy C + MiniLM clusters\n+ raw numeric features",
    "Num_Clusters+Raw": "Numeric baseline clusters\n+ raw numeric features",
    "Matched_Tokens": "Matched numeric-value text\nclusters only",
    "Matched_Phrases": "Matched categorical phrases\nclusters only",
}

REQUIRED_FILES = [
    "predictive_validity_cv.csv", "predictive_folds.csv",
    "paired_fold_differences.csv", "paired_statistics.csv",
    "shared_geometry.csv", "fold_model_selection.csv",
    "evaluation_summary.json",
    "run_signature.json",
]

SCOPE_NOTE = ("Preprocessing and clustering are learned separately in each "
              "training fold; the resulting models assign held-out students.")


def _require(condition, message):
    if not condition:
        raise RuntimeError(f"plot_corrected_evaluation: {message}")


def _read_table(path, required_columns):
    _require(path.is_file(), f"missing frozen file {path.name}")
    frame = pd.read_csv(path)
    _require(set(required_columns) <= set(frame.columns),
             f"{path.name} missing columns {sorted(set(required_columns) - set(frame.columns))}")
    return frame


def load_frozen_results(results_dir):
    """Load and validate the frozen evaluation artifacts; refuse on any mismatch."""
    results_dir = Path(results_dir)
    for name in REQUIRED_FILES:
        _require((results_dir / name).is_file(), f"missing frozen file {name}")

    summary = json.loads((results_dir / "evaluation_summary.json").read_text())
    signature = json.loads((results_dir / "run_signature.json").read_text())
    _require(summary.get("status") == "complete",
             f"evaluation not complete (status={summary.get('status')!r})")
    _require(signature.get("signature") == summary.get("signature"),
             "run_signature.json does not match evaluation_summary.json")
    macro = summary.get("pooled_oof_macro_r2") or {}
    _require(set(CONDITIONS) <= set(macro),
             "pooled_oof_macro_r2 missing conditions")
    _require(all(np.isfinite(macro[c]) for c in CONDITIONS),
             "nonfinite pooled_oof_macro_r2 value")

    scores = _read_table(results_dir / "predictive_validity_cv.csv",
                         ["Subject", "Condition", "R2", "MAE", "N"])
    _require(set(scores.Subject) == set(SUBJECTS),
             "predictive_validity_cv.csv subject set is not exactly "
             + ",".join(SUBJECTS))
    _require(set(scores.Condition) == set(CONDITIONS),
             "predictive_validity_cv.csv condition set is not the declared set")
    _require(not scores.duplicated(["Subject", "Condition"]).any(),
             "duplicate Subject/Condition score in predictive_validity_cv.csv")
    _require(len(scores) == len(SUBJECTS) * len(CONDITIONS),
             "predictive_validity_cv.csv does not have exactly "
             f"{len(SUBJECTS) * len(CONDITIONS)} scores")
    pivot = scores.pivot(index="Subject", columns="Condition", values="R2")
    pivot = pivot.reindex(index=SUBJECTS, columns=CONDITIONS)
    _require(pivot.notna().all().all(),
             "missing Subject/Condition score combination in predictive_validity_cv.csv")
    _require(np.isfinite(pivot.to_numpy(float)).all(),
             "nonfinite R2 in predictive_validity_cv.csv")
    try:
        np.testing.assert_allclose(
            pivot.mean(axis=0).reindex(CONDITIONS).to_numpy(float),
            np.array([macro[c] for c in CONDITIONS], dtype=float),
            rtol=1e-12, atol=1e-12)
    except AssertionError:
        raise RuntimeError("plot_corrected_evaluation: subject-mean R2 does not "
                           "reproduce summary pooled_oof_macro_r2")

    folds = _read_table(results_dir / "predictive_folds.csv",
                        ["Fold", "Subject", "Condition", "R2"])
    _require(not folds.duplicated(["Subject", "Condition", "Fold"]).any(),
             "duplicate Subject/Condition/Fold row in predictive_folds.csv")
    fold_counts = folds.groupby(["Subject", "Condition"]).Fold.nunique()
    for (subject, condition), count in fold_counts.items():
        _require(count == 5 and set(folds.loc[
            folds.Subject.eq(subject) & folds.Condition.eq(condition), "Fold"])
            == {1, 2, 3, 4, 5},
            f"predictive_folds.csv {subject}/{condition} does not cover folds 1-5")
    _require(set(fold_counts.index) == {
        (s, c) for s in SUBJECTS for c in CONDITIONS},
        "predictive_folds.csv does not cover every Subject/Condition")
    _require(np.isfinite(folds.R2.to_numpy(float)).all(),
             "nonfinite R2 in predictive_folds.csv")

    all_comparisons = ["Narrative_vs_Numeric"] + SECONDARY_COMPARISONS
    differences = _read_table(results_dir / "paired_fold_differences.csv",
                              ["Comparison", "Subject", "Fold", "Delta_R2"])
    _require(not differences.duplicated(["Comparison", "Subject", "Fold"]).any(),
             "duplicate Comparison/Subject/Fold row in paired_fold_differences.csv")
    for comp in all_comparisons:
        subset = differences.loc[differences.Comparison.eq(comp)
                                 & differences.Subject.eq("Macro_mean")]
        _require(set(subset.Fold) == {1, 2, 3, 4, 5} and len(subset) == 5,
                 f"paired_fold_differences.csv {comp}/Macro_mean lacks folds 1-5")
        _require(np.isfinite(subset.Delta_R2.to_numpy(float)).all(),
                 f"nonfinite delta in {comp}/Macro_mean")

    paired = _read_table(results_dir / "paired_statistics.csv",
                         ["Comparison", "Subject", "mean_delta_r2",
                          "corrected_ci95_low", "corrected_ci95_high",
                          "corrected_t_p_two_sided", "wilcoxon_exact_two_sided_p"])
    for comp in all_comparisons:
        rows = paired.loc[paired.Comparison.eq(comp)
                          & paired.Subject.eq("Macro_mean")]
        _require(len(rows) == 1, f"paired_statistics.csv {comp}/Macro_mean row count != 1")
        row = rows.iloc[0]
        cols = ["mean_delta_r2", "corrected_ci95_low", "corrected_ci95_high",
                "corrected_t_p_two_sided", "wilcoxon_exact_two_sided_p"]
        _require(np.isfinite(row[cols].to_numpy(float)).all(),
                 f"nonfinite paired statistics for {comp}")
        _require(row["corrected_ci95_low"] <= row["mean_delta_r2"]
                 <= row["corrected_ci95_high"],
                 f"paired_statistics.csv {comp} CI does not bracket the mean")
        for pcol in ("corrected_t_p_two_sided", "wilcoxon_exact_two_sided_p"):
            _require(0.0 <= row[pcol] <= 1.0, f"{comp} {pcol} outside [0,1]")

    geometry = _read_table(results_dir / "shared_geometry.csv",
                           ["Fold", "View", "Condition", "Metric", "Silhouette",
                            "N_test", "K_test"])
    _require(set(geometry.View) == set(GEOMETRY_VIEWS),
             "shared_geometry.csv view set is not the declared set")
    _require(set(geometry.Condition) == set(GEOMETRY_PARTITIONS),
             "shared_geometry.csv condition set is not the declared set")
    for view in GEOMETRY_VIEWS:
        for cond in GEOMETRY_PARTITIONS:
            subset = geometry.loc[geometry.View.eq(view)
                                  & geometry.Condition.eq(cond)]
            _require(len(subset) == 5 and set(subset.Fold) == {1, 2, 3, 4, 5},
                     f"shared_geometry.csv {view}/{cond} lacks folds 1-5")
    finite = np.isfinite(geometry.Silhouette.to_numpy(float)) | geometry.Silhouette.isna()
    _require(finite.all(), "infinite silhouette in shared_geometry.csv")
    defined = geometry.Silhouette.dropna().to_numpy(float)
    _require(((defined >= -1.0) & (defined <= 1.0)).all(),
             "silhouette outside [-1,1] in shared_geometry.csv")

    _require("n_students" in summary,
             "evaluation_summary.json lacks n_students")
    n_students = int(summary["n_students"])
    selection = _read_table(results_dir / "fold_model_selection.csv",
                            ["Fold", "Condition", "K", "Covariance",
                             "N_train", "N_test"])
    _require(not selection.duplicated(["Fold", "Condition"]).any(),
             "duplicate Fold/Condition row in fold_model_selection.csv")
    _require(set(selection.Fold) == {1, 2, 3, 4, 5},
             "fold_model_selection.csv fold set is not exactly 1-5")
    _require(set(selection.Condition) == set(GEOMETRY_PARTITIONS),
             "fold_model_selection.csv condition set is not the declared set")
    _require(len(selection) == 5 * len(GEOMETRY_PARTITIONS),
             "fold_model_selection.csv does not have exactly one row per "
             "fold/condition pair")
    kvals = selection.K.to_numpy(float)
    _require(np.isfinite(kvals).all() and (kvals == np.floor(kvals)).all()
             and (kvals >= 2).all(),
             "fold_model_selection.csv K is not a finite integer >= 2")
    _require(set(selection.Covariance)
             <= {"full", "diag", "tied", "spherical"},
             "fold_model_selection.csv has an unknown covariance type")
    n_train = selection.N_train.to_numpy(float)
    n_test = selection.N_test.to_numpy(float)
    _require(np.isfinite(n_train).all() and np.isfinite(n_test).all()
             and (n_train == np.floor(n_train)).all()
             and (n_test == np.floor(n_test)).all()
             and (n_train > 0).all() and (n_test > 0).all(),
             "fold_model_selection.csv train/test sizes are not positive integers")
    for fold in range(1, 6):
        subset = selection.loc[selection.Fold.eq(fold)]
        _require(subset.N_train.nunique() == 1 and subset.N_test.nunique() == 1,
                 f"fold_model_selection.csv fold {fold} train/test sizes differ "
                 "across branches")
        _require(int(subset.N_train.iloc[0]) + int(subset.N_test.iloc[0])
                 == n_students,
                 f"fold_model_selection.csv fold {fold} train+test != n_students")
    _require(int(selection.groupby("Fold").N_test.first().sum()) == n_students,
             "fold_model_selection.csv test sizes do not sum to n_students")

    return {
        "scores": scores, "pivot": pivot, "folds": folds,
        "differences": differences, "paired": paired, "geometry": geometry,
        "selection": selection, "summary": summary,
    }


def _k_label(data, condition):
    branch = {'Nar_Clusters+Raw': 'Narrative_Clusters',
              'Num_Clusters+Raw': 'Numeric_Clusters'}.get(condition, condition)
    if branch == 'Raw_Features':
        return ''
    values = data['selection'].loc[data['selection'].Condition.eq(branch), 'K'].astype(int)
    lo, hi = int(values.min()), int(values.max())
    return f'K={lo}' if lo == hi else f'K={lo}-{hi}'


def _display_labels(data):
    return dict(DISPLAY_LABELS)


def _save(fig, figures_dir, stem):
    figures_dir = Path(figures_dir)
    _require(figures_dir.is_dir(), f"figures directory does not exist: {figures_dir}")
    paths = []
    for suffix in (".png", ".pdf", ".svg"):
        out = figures_dir / f"{stem}{suffix}"
        fig.savefig(out, dpi=300 if suffix == ".png" else None,
                    bbox_inches="tight", pad_inches=0.15)
        paths.append(out)
    plt.close(fig)
    return paths


def _macro_lookup(data, condition, subject):
    row = data["paired"].loc[
        data["paired"].Comparison.eq(condition) & data["paired"].Subject.eq(subject)]
    _require(len(row) == 1, f"expected one paired_statistics row for {condition}/{subject}")
    return row.iloc[0]


def _finish(fig, figures_dir, stem, footer):
    wrapped = "\n".join(textwrap.wrap(footer, width=120)) if "\n" not in footer else footer
    fig_h_pt = fig.get_size_inches()[1] * 72.0
    footer_pt = (wrapped.count("\n") + 1) * 9.5   # ~1.35x fontsize-7 line height
    scope_pt = 14.0                               # fontsize 7.5 + band padding
    fig.text(0.5, 0.008, wrapped, ha="center", va="bottom", fontsize=7,
             style="italic", color="#555555")
    scope_y = 0.008 + footer_pt / fig_h_pt + 0.004
    fig.text(0.5, scope_y, SCOPE_NOTE, ha="center", va="bottom", fontsize=7.5,
             style="italic", color="#333333",
             bbox=dict(facecolor="#F4F4F4", edgecolor="#CCCCCC",
                       boxstyle="round,pad=0.35"))
    fig.tight_layout(rect=(0, scope_y + scope_pt / fig_h_pt + 0.008, 1, 0.99),
                     pad=0.8, w_pad=1.5)
    return _save(fig, figures_dir, stem)


def _subject_bars(ax, pivot, conditions, colors, labels=None):
    labels = DISPLAY_LABELS if labels is None else labels
    x = np.arange(len(pivot.index))
    width = 0.8 / len(conditions)
    for i, (cond, color) in enumerate(zip(conditions, colors)):
        vals = pivot[cond].to_numpy(float)
        offset = x + (i - (len(conditions) - 1) / 2) * width
        bars = ax.bar(offset, vals, width,
                      label=labels[cond].replace("\n", " "),
                      color=color, alpha=0.85, edgecolor="white")
        for bar, v in zip(bars, vals):
            above = v >= 0
            ax.text(bar.get_x() + bar.get_width() / 2,
                    v + (0.004 if above else -0.004),
                    f"{v:.2f}", ha="center",
                    va="bottom" if above else "top", fontsize=6)
    ax.margins(y=0.12)
    ax.set_xticks(x)
    ax.set_xticklabels([SUBJECT_DISPLAY_LABELS[s] for s in pivot.index])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Assessment domain")
    ax.set_ylabel("Pooled out-of-fold R²")
    ax.grid(axis="y", alpha=0.3)
    return ax


def _macro_bars(ax, conditions, values, labels=None):
    """Horizontal pooled-macro bars with headroom and collision-free labels."""
    labels = DISPLAY_LABELS if labels is None else labels
    colors = [CONDITION_COLORS[c] for c in conditions]
    bars = ax.barh(range(len(conditions)), values, color=colors,
                   alpha=0.85, edgecolor="white")
    span = max(values) - min(values) if values else 1.0
    pad = 0.02 * span + 0.005
    for bar, v in zip(bars, values):
        if v >= 0:
            ax.text(v + pad, bar.get_y() + bar.get_height() / 2,
                    f"{v:.3f}", va="center", ha="left", fontsize=9)
        else:
            # Keep negative labels inside the axes, just left of the zero line.
            ax.text(-pad, bar.get_y() + bar.get_height() / 2,
                    f"{v:.3f}", va="center", ha="right", fontsize=9)
    ax.margins(x=0.18)
    ax.set_yticks(range(len(conditions)))
    ax.set_yticklabels([labels[c] for c in conditions], fontsize=9)
    ax.tick_params(axis="y", pad=6)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Pooled out-of-fold R² (mean across domains)")
    ax.set_title("Mean Out-of-Fold R² Across Domains", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    return ax


def _resolve_figures_dir(results_dir, figures_dir):
    out = Path(figures_dir) if figures_dir else Path(results_dir) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    return out


def plot_predictive_validity(data=None, results_dir=RESULTS_DIR, figures_dir=None):
    """Figure 10: pooled OOF predictive validity (data arg ignored; frozen files only)."""
    data = load_frozen_results(results_dir) if data is None else data
    figures_dir = _resolve_figures_dir(results_dir, figures_dir)
    labels = _display_labels(data)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    ax = axes[0]
    left_conds = ["Narrative_Clusters", "Numeric_Clusters", "Raw_Features"]
    _subject_bars(ax, data["pivot"], left_conds,
                  [CONDITION_COLORS[c] for c in left_conds], labels=labels)
    ax.set_title("Pooled Out-of-Fold R² by Domain", fontweight="bold")
    ax.legend(loc="best", fontsize=8)

    ax = axes[1]
    macro = data["summary"]["pooled_oof_macro_r2"]
    vals = [macro[c] for c in CORE_CONDITIONS]
    _require(all(np.isfinite(vals)), "nonfinite pooled macro R2")
    _macro_bars(ax, CORE_CONDITIONS, vals, labels=labels)

    fig.suptitle("Five-Fold Cross-Validation: Same-Assessment Score Prediction",
                 fontsize=12, fontweight="bold", y=0.99)
    return _finish(fig, figures_dir, "fig10_predictive_validity",
                   "Five common student folds; predictions use cluster "
                   "indicators, eight numeric features, or both. Scaling, "
                   "category references, PCA and GMM selection use training "
                   "students only. Targets reuse assessment responses; not "
                   "independent external validation.")


def plot_information_matched(data=None, results_dir=RESULTS_DIR, figures_dir=None):
    """Figure 12: information-matched token/phrase controls vs full sentences."""
    data = load_frozen_results(results_dir) if data is None else data
    figures_dir = _resolve_figures_dir(results_dir, figures_dir)
    labels = _display_labels(data)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    ax = axes[0]
    left_conds = ["Matched_Tokens", "Matched_Phrases", "Narrative_Clusters"]
    _subject_bars(ax, data["pivot"], left_conds,
                  [CONDITION_COLORS[c] for c in left_conds], labels=labels)
    ax.set_title("Pooled Out-of-Fold R² by Domain", fontweight="bold")
    ax.legend(loc="best", fontsize=8)

    ax = axes[1]
    right_conds = ["Matched_Tokens", "Matched_Phrases",
                   "Narrative_Clusters", "Numeric_Clusters"]
    macro = data["summary"]["pooled_oof_macro_r2"]
    vals = [macro[c] for c in right_conds]
    _require(all(np.isfinite(vals)), "nonfinite pooled macro R2")
    _macro_bars(ax, right_conds, vals, labels=labels)

    fig.suptitle("Five-Fold Cross-Validation: Information-Matched Text Comparison",
                 fontsize=12, fontweight="bold", y=0.99)
    return _finish(fig, figures_dir, "fig12_information_matched_ablation",
                   "Fixed MiniLM encoder; eight numeric fields, displayed "
                   "values, precision and order matched across text conditions. "
                   "Phrases and sentences share categories; wording, length, "
                   "tokenization and selected clustering models still differ. "
                   "Not a syntax-only test. Numeric baseline is a reference, "
                   "not a text condition.")


def plot_shared_geometry(data=None, results_dir=RESULTS_DIR, figures_dir=None):
    """Figure 13: per-fold Euclidean silhouette of held-out partitions in both shared views."""
    data = load_frozen_results(results_dir) if data is None else data
    figures_dir = _resolve_figures_dir(results_dir, figures_dir)
    geometry_labels = {
        "Numeric_Clusters": "Numeric baseline\nclusters",
        "Matched_Tokens": "Matched numeric-value\ntext clusters",
        "Matched_Phrases": "Matched categorical\nphrase clusters",
        "Narrative_Clusters": "Strategy C + MiniLM\nclusters",
    }
    geo = data["geometry"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)

    for ax, view in zip(axes, GEOMETRY_VIEWS):
        subset = geo.loc[geo.View.eq(view)]
        missing = 0
        for i, cond in enumerate(GEOMETRY_PARTITIONS):
            rows = subset.loc[subset.Condition.eq(cond)].sort_values("Fold")
            _require(not rows.duplicated("Fold").any(),
                     f"duplicate geometry fold for {view}/{cond}")
            vals = rows["Silhouette"].to_numpy(float)
            jitter = (rows["Fold"].to_numpy(float) - rows["Fold"].mean()) * 0.12
            defined = np.isfinite(vals)
            missing += int((~defined).sum())
            ax.scatter(i + jitter[defined], vals[defined],
                       color=CONDITION_COLORS[cond], alpha=0.85,
                       edgecolor="white", zorder=3, s=45)
            for fold, v in zip(rows["Fold"][~defined], vals[~defined]):
                ax.annotate(f"fold {int(fold)}: undefined", (i, 0),
                            textcoords="offset points", xytext=(0, 6 + 10 * i),
                            fontsize=6, rotation=90, color="#B71C1C",
                            ha="center")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(range(len(GEOMETRY_PARTITIONS)))
        ax.set_xticklabels([geometry_labels[c] for c in GEOMETRY_PARTITIONS],
                         fontsize=8)
        view_title = ("Shared numeric (standardized feature) space"
                      if view == "Numeric_standardized"
                      else "Shared sentence-PCA (8-D) space")
        ax.set_title(f"Euclidean silhouette — {view_title}", fontweight="bold", fontsize=10)
        ax.set_ylabel("Silhouette (held-out assignments)") if ax is axes[0] else None
        ax.grid(axis="y", alpha=0.3)
        if missing:
            ax.text(0.01, 0.02, "Red notes: silhouette undefined "
                    "(single test cluster or all-identical labels)",
                    transform=ax.transAxes, fontsize=7, color="#B71C1C")

    fig.suptitle("Five-Fold Cross-Validation: Shared-Space Cluster Separation",
                 fontsize=12, fontweight="bold", y=0.99)
    return _finish(fig, figures_dir, "fig13_shared_geometry",
                   "Each dot is one held-out fold (five per method); the same "
                   "assignments are evaluated in both spaces. Higher silhouette "
                   "means greater separation in the named view, not universal "
                   "superiority or a cross-space improvement ratio.")


def plot_paired_differences(data=None, results_dir=RESULTS_DIR, figures_dir=None):
    """Figure 14: paired fold R2 differences with saved corrected-t inference."""
    data = load_frozen_results(results_dir) if data is None else data
    figures_dir = _resolve_figures_dir(results_dir, figures_dir)
    diffs = data["differences"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

    ax = axes[0]
    primary = diffs.loc[diffs.Comparison.eq("Narrative_vs_Numeric")
                        & diffs.Subject.eq("Macro_mean")].sort_values("Fold")
    _require(len(primary) >= 2, "missing Macro_mean Narrative_vs_Numeric fold deltas")
    deltas = primary["Delta_R2"].to_numpy(float)
    _require(np.isfinite(deltas).all(), "nonfinite fold deltas")
    stats_row = _macro_lookup(data, "Narrative_vs_Numeric", "Macro_mean")
    mean_v = float(stats_row["mean_delta_r2"])
    lo, hi = float(stats_row["corrected_ci95_low"]), float(stats_row["corrected_ci95_high"])
    _require(np.isfinite([mean_v, lo, hi]).all(), "nonfinite primary inference")
    jitter = (primary["Fold"].to_numpy(float) - primary["Fold"].mean()) * 0.08
    ax.scatter(jitter, deltas, color=C_NARRATIVE, alpha=0.85, edgecolor="white",
               zorder=3, s=50, label="Fold Δ R² (macro mean)")
    ax.errorbar([0.55], [mean_v], yerr=[[mean_v - lo], [hi - mean_v]],
                fmt="D", color="black", capsize=5, markersize=6,
                label="Mean Δ ± approx. corrected 95% CI")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlim(-1.0, 1.0)
    ax.set_xticks([])
    ax.set_ylabel("Paired fold difference in R² (Strategy C - numeric)")
    ax.set_title("Strategy C + MiniLM clusters vs numeric clusters",
                 fontweight="bold", fontsize=10)
    ax.text(0.5, -0.14,
            f"corrected t p = {float(stats_row['corrected_t_p_two_sided']):.4f}; "
            f"exact signed-rank p = {float(stats_row['wilcoxon_exact_two_sided_p']):.4f}",
            transform=ax.transAxes, fontsize=8, ha="center",
            bbox=dict(facecolor="white", edgecolor="#BBBBBB", boxstyle="round,pad=0.3"))
    ax.legend(loc="upper left", fontsize=7)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    means, lows, highs, labels = [], [], [], []
    for comp in SECONDARY_COMPARISONS:
        row = _macro_lookup(data, comp, "Macro_mean")
        means.append(float(row["mean_delta_r2"]))
        lows.append(float(row["corrected_ci95_low"]))
        highs.append(float(row["corrected_ci95_high"]))
        labels.append(COMPARISON_LABELS[comp])
    _require(np.isfinite(means + lows + highs).all(), "nonfinite secondary inference")
    y = np.arange(len(labels))
    ax.errorbar(means, y,
                xerr=[np.array(means) - np.array(lows), np.array(highs) - np.array(means)],
                fmt="o", color=C_NUMERIC, ecolor=C_NUMERIC, capsize=4, markersize=7)
    for m, yi in zip(means, y):
        label = f"{m:.3f}" if abs(m) >= 0.01 else f"{m:.4f}"
        ax.text(m, yi + 0.18, label, ha="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Mean paired Δ R² ± approx. corrected 95% CI "
                  "(mean across domains)")
    ax.set_title("Secondary paired comparisons", fontweight="bold", fontsize=10)
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle("Five-Fold Cross-Validation: Paired Prediction Differences",
                 fontsize=12, fontweight="bold", y=0.99)
    return _finish(fig, figures_dir, "fig14_paired_differences",
                   "Approximate corrected 95% intervals; five folds with "
                   "overlapping training sets; secondary comparisons "
                   "exploratory and unadjusted. Exact two-sided signed-rank "
                   "minimum p=0.0625 with five nonzero pairs. Paired fold "
                   "differences are not subtraction of pooled R2 bars. Each "
                   "comparison aggregates five paired folds.")


def _publish_figures(paths):
    """Copy PNGs into the established figures dir; archive old fig10 once."""
    _require(PUBLISH_DIR.is_dir(), f"publish directory missing: {PUBLISH_DIR}")
    target10 = PUBLISH_DIR / "fig10_predictive_validity.png"
    if target10.exists() and not LEGACY_ARCHIVE.exists():
        shutil.copy2(target10, LEGACY_ARCHIVE)
    for path in paths:
        if path.suffix == ".png":
            shutil.copy2(path, PUBLISH_DIR / path.name)


def render_all(results_dir=RESULTS_DIR, figures_dir=None):
    """Render all four corrected figures from frozen outputs."""
    results_dir = Path(results_dir)
    data = load_frozen_results(results_dir)
    figures_dir = _resolve_figures_dir(results_dir, figures_dir)
    paths = []
    for stem_plot in (plot_predictive_validity, plot_information_matched,
                      plot_shared_geometry, plot_paired_differences):
        paths.extend(stem_plot(data=data, figures_dir=figures_dir))
    if results_dir == RESULTS_DIR:
        _publish_figures(paths)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR,
                        help="Frozen corrected_evaluation output directory.")
    parser.add_argument("--figures-dir", type=Path, default=None,
                        help="Figure destination (default: <results-dir>/figures).")
    args = parser.parse_args()
    figures_dir = args.figures_dir or Path(args.results_dir) / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    for path in render_all(args.results_dir, figures_dir):
        print(f"  {path.name}")


if __name__ == "__main__":
    main()

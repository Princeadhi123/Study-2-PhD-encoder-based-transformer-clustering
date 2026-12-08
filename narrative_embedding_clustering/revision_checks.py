"""Reproducible major-revision evidence; no claim of independent validation.

Run with Python 3.10+ from any directory. Existing artifacts are never overwritten.
CV holds out outcomes for RF fitting, conditional on full-cohort cluster labels.
It does NOT evaluate an inductive, fold-fitted clustering/narrative pipeline.
"""

import argparse
import ast
import hashlib
import importlib.util
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_OUTPUT = HERE / "reviewer_ablation_results" / "revision_checks"
FEATURES = [
    "n_items", "accuracy", "avg_rt", "var_rt", "rt_cv",
    "longest_correct_streak", "longest_incorrect_streak", "consecutive_correct_rate",
]
SUBJECTS = ["S1", "S2", "S3", "S5", "S6"]
THETA = ["T10_theta_TOTAL"] + [f"T10_theta_{s}" for s in SUBJECTS]
STRATEGIES = {"A": "C", "B": "B", "C": "A"}  # paper -> code
# Empirically recovered item sums, then verified exactly against all 541 records.
# This is a reconstruction check, not a substitute for an assessment codebook.
SUBJECT_ITEMS = {
    "S1": list(range(1, 11)) + [36, 37, 50, 51, 52, 53, 57],
    "S2": list(range(1, 17)) + list(range(28, 36)) + list(range(38, 45)) + [54, 55, 56],
    "S3": [25, 26, 27, 48, 49],
    "S5": [17, 18, 19, 20, 21, 45, 46, 47],
    "S6": [22, 23, 24, 50, 51, 52, 53],
}
FEATURE_PATH = ROOT / "diagnostics/cluster input features/derived_features.csv"
MARKS_PATH = ROOT / "diagnostics/cluster input features/marks_with_clusters.csv"
RAW_PATH = ROOT / "data/DigiArvi_25_itemwise.csv"
WORKBOOK_PATH = ROOT / "data/EQTd_DAi_25_cleaned 3_1 for Prince.xlsx"
NUMERIC_PATH = ROOT / "diagnostics/student cluster labels/student_clusters.csv"
NARRATIVE_DIR = HERE / "outputs/template_A/all_MiniLM_L6_v2"
NARRATIVE_PATH = NARRATIVE_DIR / "narrative_clusters.csv"
HISTORICAL_PATH = HERE / "reviewer_ablation_results/predictive_validity_cv.csv"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def unique_ids(frame, name):
    require("IDCode" in frame, f"{name}: missing IDCode")
    require(frame.IDCode.notna().all() and frame.IDCode.is_unique,
            f"{name}: missing or duplicate IDs")
    return frame


def read_csv(path):
    return unique_ids(pd.read_csv(path, dtype={"IDCode": str}), path.name)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def narratives(builder, features, template):
    original = builder.NARRATIVE_TEMPLATE_VERSION
    try:
        builder.NARRATIVE_TEMPLATE_VERSION = template
        return builder.build_narratives(features)
    finally:
        builder.NARRATIVE_TEMPLATE_VERSION = original


def run_audit(output):
    """Check column exclusion AND look for shared measurement provenance."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    numeric = load_module("numeric_pipeline_audit", ROOT / "cluster_knowledge_trajectories.py")
    builder = load_module("narrative_builder_audit", HERE / "01_build_narratives.py")
    features = read_csv(FEATURE_PATH)
    marks = read_csv(MARKS_PATH)
    workbook = unique_ids(pd.read_excel(WORKBOOK_PATH, dtype={"IDCode": str}), "workbook")
    raw = pd.read_csv(RAW_PATH, dtype={"IDCode": str})

    # Verify the allowlist actually present in the baseline's main function.
    tree = ast.parse((ROOT / "cluster_knowledge_trajectories.py").read_text(encoding="utf-8"))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    lists = [
        ast.literal_eval(n.value) for n in ast.walk(main)
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.List)
        and any(isinstance(t, ast.Name) and t.id == "feature_cols" for t in n.targets)
    ]
    require(lists == [FEATURES], "Numeric main feature allowlist changed; review the audit.")
    require(features.columns.tolist() == ["IDCode"] + FEATURES, "Unexpected feature schema")
    require(np.isfinite(features[FEATURES].to_numpy()).all(), "Nonfinite input features")
    forbidden = set(SUBJECTS + THETA + ["IRT_theta", "TOTAL"])
    require(not forbidden.intersection(FEATURES), "Target column in feature allowlist")

    recomputed = numeric.compute_student_features(raw).set_index("IDCode")
    observed = features.set_index("IDCode")
    require(set(observed.index).issubset(recomputed.index), "Feature IDs absent from raw data")
    np.testing.assert_allclose(
        observed[FEATURES], recomputed.loc[observed.index, FEATURES], rtol=1e-10, atol=1e-10
    )
    # Adversarial column injection: target changes cannot change the selected X.
    injected = features.copy()
    for i, col in enumerate(sorted(forbidden)):
        injected[col] = np.arange(len(features), dtype=float) * (i + 1) + 1e6
    clean_x, _ = numeric.scale_features(features, FEATURES)
    poisoned_x, _ = numeric.scale_features(injected, FEATURES)
    np.testing.assert_array_equal(clean_x, poisoned_x)
    raw_injected = raw.assign(IRT_theta=1e9, **{s: -1e9 for s in SUBJECTS})
    pd.testing.assert_frame_equal(
        numeric.compute_student_features(raw),
        numeric.compute_student_features(raw_injected),
    )
    artifact_checks = []
    for paper, template in STRATEGIES.items():
        clean_text = narratives(builder, features, template)
        pd.testing.assert_frame_equal(clean_text, narratives(builder, injected, template))
        suffix = "" if template == "A" else f"_{template}"
        saved_path = HERE / f"outputs/template_{template}/all_MiniLM_L6_v2/narratives{suffix}.csv"
        saved = read_csv(saved_path).set_index("IDCode").sort_index()
        generated = clean_text.set_index("IDCode").sort_index()
        require(set(saved.index) == set(generated.index), "Saved narrative cohort differs")
        matches = saved.narrative_text.eq(generated.narrative_text)
        artifact_checks.append({
            "paper_strategy": paper, "code_template": template,
            "matched_texts": int(matches.sum()), "total": len(matches),
        })

    # Input isolation is distinct from independent measurement.
    item_wide = raw.pivot(index="IDCode", columns="item", values="response")
    wb = workbook.set_index("IDCode")
    require(set(item_wide.index) == set(wb.index), "Raw/workbook cohort mismatch")
    item_equal = np.isclose(
        item_wide.to_numpy(), wb.loc[item_wide.index, item_wide.columns].to_numpy(),
        rtol=0, atol=0, equal_nan=False,
    )
    total_equal = np.isclose(
        item_wide.sum(axis=1), wb.loc[item_wide.index, "TOTAL"], rtol=0, atol=0
    )
    reconstruction = []
    for subject, items in SUBJECT_ITEMS.items():
        cols = [f"x{i}" for i in items]
        reconstructed = item_wide[cols].sum(axis=1)
        target = wb.loc[item_wide.index, subject]
        error = np.abs(reconstructed.to_numpy() - target.to_numpy())
        reconstruction.append({
            "subject": subject, "items": ",".join(cols),
            "n": len(target), "exact_matches": int((error == 0).sum()),
            "max_absolute_error": float(error.max()),
        })
    pd.DataFrame(reconstruction).to_csv(output / "subject_item_reconstruction.csv", index=False)
    joined_marks = marks.set_index("IDCode")
    np.testing.assert_allclose(
        joined_marks[SUBJECTS], wb.loc[joined_marks.index, SUBJECTS], rtol=0, atol=0
    )
    merged = features.merge(workbook[["IDCode"] + SUBJECTS + THETA], on="IDCode",
                            validate="one_to_one")
    corr = merged[FEATURES + SUBJECTS + THETA].corr(method="pearson")
    corr.loc[FEATURES, SUBJECTS + THETA].to_csv(output / "feature_target_correlations.csv")
    report = {
        "n_feature_students": len(features),
        "n_workbook_students": len(workbook),
        "raw_students_excluded_from_features": len(set(item_wide.index) - set(observed.index)),
        "numeric_feature_allowlist": FEATURES,
        "direct_target_columns_selected": 0,
        "feature_reconstruction": "passed",
        "target_column_injection_invariance": "passed: raw derivation, scaling, all narratives",
        "saved_narrative_matches": artifact_checks,
        "item_response_matches": int(item_equal.sum()),
        "item_response_comparisons": int(item_equal.size),
        "response_sum_equals_workbook_TOTAL": int(total_equal.sum()),
        "subject_scores_exactly_reconstructed": all(r["max_absolute_error"] == 0 for r in reconstruction),
        "theta_provenance": "unverified: IRT fitting code and calibration source are absent",
        "independence_conclusion": (
            "Direct target columns are excluded, but subject scores are sums of the same "
            "responses used for accuracy/streak features. They are not independent external outcomes."
        ),
        "scope": (
            "Checks current source and local artifacts, not historical execution. "
            "Numeric GMM uses scaled features; its PCA is for analysis/plots. Narrative PCA/GMM "
            "reads saved embeddings. Text equality does not authenticate embedding/model provenance. "
            "Cohort-fitted thresholds, PCA, and cluster labels are not fold-local."
        ),
        "correlation_note": "Associations are descriptive, not leakage tests; constant features have undefined correlations.",
    }
    write_json(output / "leakage_audit.json", report)
    return report


def paired_statistics(differences, test_train_ratio, margin=None):
    """Exploratory paired fold inference; positive differences favor narrative.

    Corrected SE = sqrt((1/k + mean(n_test/n_train)) * sample_variance).
    This Nadeau-Bengio-style correction is approximate for a single k-fold run.
    Neither it nor the ordinary paired test removes full-cohort preprocessing.
    """
    d = np.asarray(differences, dtype=float)
    require(d.ndim == 1 and len(d) >= 2 and np.isfinite(d).all(), "Invalid paired differences")
    require(test_train_ratio > 0, "Invalid train/test ratio")
    require(margin is None or (np.isfinite(margin) and margin > 0), "Margin must be positive")
    n = len(d)
    mean = float(d.mean())
    variance = float(d.var(ddof=1))
    se = np.sqrt(variance / n)
    corrected_se = np.sqrt((1 / n + test_train_ratio) * variance)

    def p_value(location, scale, alternative="two-sided"):
        if scale == 0:
            if alternative == "greater":
                return 0.0 if location > 0 else 1.0
            return 1.0 if location == 0 else 0.0
        t = location / scale
        return float(stats.t.sf(t, n - 1) if alternative == "greater"
                     else 2 * stats.t.sf(abs(t), n - 1))

    q95 = float(stats.t.ppf(.975, n - 1))
    q90 = float(stats.t.ppf(.95, n - 1))
    # Exact two-sided sign-randomization distribution of Wilcoxon signed ranks.
    # Enumerating signs also handles tied absolute differences; zeros are removed.
    nonzero = d[d != 0]
    if len(nonzero):
        ranks = stats.rankdata(np.abs(nonzero))
        observed = abs(float(np.dot(np.sign(nonzero), ranks)))
        masks = np.arange(2 ** len(nonzero))[:, None]
        signs = 2 * ((masks >> np.arange(len(nonzero))) & 1) - 1
        signed_sums = np.abs(signs @ ranks)
        wilcoxon_p = float(np.mean(signed_sums >= observed - 1e-12))
    else:
        wilcoxon_p = 1.0
    result = {
        "n_pairs": n, "mean_delta_r2": mean, "sample_sd": float(np.sqrt(variance)),
        "paired_t_p_two_sided": p_value(mean, se),
        "paired_t_ci95_low": mean - q95 * se, "paired_t_ci95_high": mean + q95 * se,
        "wilcoxon_exact_two_sided_p": wilcoxon_p,
        "test_train_ratio": float(test_train_ratio),
        "corrected_se": float(corrected_se),
        "corrected_t_p_two_sided": p_value(mean, corrected_se),
        "corrected_ci95_low": mean - q95 * corrected_se,
        "corrected_ci95_high": mean + q95 * corrected_se,
        "corrected_one_sided95_lower": mean - q90 * corrected_se,
        "corrected_ci90_low": mean - q90 * corrected_se,
        "corrected_ci90_high": mean + q90 * corrected_se,
    }
    if margin is not None:
        lower_p = p_value(mean + margin, corrected_se, "greater")
        upper_p = p_value(margin - mean, corrected_se, "greater")
        result.update({
            "exploratory_margin_r2": margin,
            "noninferiority_p": lower_p, "tost_p": max(lower_p, upper_p),
            "noninferiority_at_005": lower_p < .05,
            "equivalence_at_005": max(lower_p, upper_p) < .05,
        })
    return result


def run_predictive_checks(output=DEFAULT_OUTPUT, margin=None, margin_rationale=None):
    """Save paired folds/OOF predictions without overwriting historical results."""
    require(margin is None or bool(margin_rationale and margin_rationale.strip()),
            "A substantive margin rationale is required; do not choose a margin to obtain significance.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    features, marks = read_csv(FEATURE_PATH), read_csv(MARKS_PATH)
    numeric, narrative = read_csv(NUMERIC_PATH), read_csv(NARRATIVE_PATH)
    cohort = set(features.IDCode)
    for name, frame in [("marks", marks), ("numeric", numeric), ("narrative", narrative)]:
        require(set(frame.IDCode) == cohort, f"{name}: cohort mismatch; no silent inner-join attrition")
    merged = features[["IDCode"] + FEATURES].merge(
        marks[["IDCode"] + SUBJECTS], on="IDCode", validate="one_to_one"
    ).merge(numeric[["IDCode", "gmm_aicc_best_label"]], on="IDCode", validate="one_to_one").merge(
        narrative[["IDCode", "narrative_gmm_aicc_best_label"]], on="IDCode", validate="one_to_one"
    )
    require(merged[["gmm_aicc_best_label", "narrative_gmm_aicc_best_label"]].notna().all().all(),
            "Missing cluster labels")
    require((merged[["gmm_aicc_best_label", "narrative_gmm_aicc_best_label"]] >= 0).all().all(),
            "Invalid cluster labels")
    # Common complete-case cohort and common folds preserve pairing across subjects.
    complete = np.isfinite(merged[FEATURES + SUBJECTS].to_numpy(float)).all(axis=1)
    excluded = int((~complete).sum())
    merged = merged.loc[complete].sort_values("IDCode").reset_index(drop=True)
    require(len(merged) >= 50, "Too few complete cases for this five-fold protocol")
    nar = pd.get_dummies(merged.narrative_gmm_aicc_best_label).to_numpy(float)
    num = pd.get_dummies(merged.gmm_aicc_best_label).to_numpy(float)
    raw = merged[FEATURES].to_numpy(float)
    conditions = {
        "Narrative_Clusters": nar, "Numeric_Clusters": num, "Raw_Features": raw,
        "Nar_Clusters+Raw": np.column_stack([nar, raw]),
        "Num_Clusters+Raw": np.column_stack([num, raw]),
    }
    splits = list(KFold(n_splits=5, shuffle=True, random_state=42).split(merged))
    coverage = np.zeros(len(merged), dtype=int)
    fold_assignment = np.zeros(len(merged), dtype=int)
    for fold, (train, test) in enumerate(splits, 1):
        require(not np.intersect1d(train, test).size, "Fold overlap")
        coverage[test] += 1
        fold_assignment[test] = fold
    require(np.all(coverage == 1), "Each student must have exactly one OOF prediction")
    ratios = [len(test) / len(train) for train, test in splits]
    fold_rows, oof_rows, pooled_rows = [], [], []
    for subject in SUBJECTS:
        y = merged[subject].to_numpy(float)
        for condition, X in conditions.items():
            predictions = np.full(len(y), np.nan)
            for fold, (train, test) in enumerate(splits, 1):
                require(np.var(y[test]) > 0, f"{subject} fold {fold}: undefined R2")
                rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
                rf.fit(X[train], y[train])
                predictions[test] = rf.predict(X[test])
                fold_rows.append({
                    "Subject": subject, "Condition": condition, "Fold": fold,
                    "N_train": len(train), "N_test": len(test),
                    "R2": r2_score(y[test], predictions[test]),
                    "MAE": mean_absolute_error(y[test], predictions[test]),
                })
            require(np.isfinite(predictions).all(), "Missing/nonfinite OOF prediction")
            pooled_rows.append({
                "Subject": subject, "Condition": condition,
                "R2": r2_score(y, predictions), "MAE": mean_absolute_error(y, predictions),
                "Pearson_r": float(stats.pearsonr(y, predictions).statistic),
            })
            # IDs are deliberately omitted; Row is the stable sorted-cohort position.
            for i in range(len(y)):
                oof_rows.append({
                    "Row": i + 1, "Fold": int(fold_assignment[i]), "Subject": subject,
                    "Condition": condition, "Observed": y[i], "Predicted": predictions[i],
                    "Absolute_error": abs(y[i] - predictions[i]),
                })
        print(f"Completed paired prediction: {subject}", flush=True)
    folds, pooled = pd.DataFrame(fold_rows), pd.DataFrame(pooled_rows)
    folds.to_csv(output / "predictive_folds.csv", index=False)
    pd.DataFrame(oof_rows).to_csv(output / "predictive_oof.csv", index=False)
    pooled.to_csv(output / "predictive_validity_cv.csv", index=False)
    pair_rows, delta_rows = [], []
    macro = folds.groupby(["Fold", "Condition"], sort=True).R2.mean().unstack("Condition")
    for subject in ["Macro_mean"] + SUBJECTS:
        paired = macro if subject == "Macro_mean" else folds.loc[
            folds.Subject.eq(subject)
        ].pivot(index="Fold", columns="Condition", values="R2")
        d = paired.Narrative_Clusters - paired.Numeric_Clusters
        result = paired_statistics(d.to_numpy(), float(np.mean(ratios)), margin)
        pair_rows.append({"Subject": subject, **result})
        for fold in paired.index:
            delta_rows.append({
                "Subject": subject, "Fold": int(fold),
                "Narrative_R2": paired.loc[fold, "Narrative_Clusters"],
                "Numeric_R2": paired.loc[fold, "Numeric_Clusters"],
                "Delta_R2": d.loc[fold],
            })
    paired_results = pd.DataFrame(pair_rows)
    paired_results.to_csv(output / "paired_statistics.csv", index=False)
    pd.DataFrame(delta_rows).to_csv(output / "paired_fold_differences.csv", index=False)
    summary = {
        "n_students": len(merged), "excluded_incomplete": excluded,
        "subjects": SUBJECTS, "seed": 42, "folds": 5,
        "protocol": "Sorted-ID common KFold; RF(100 trees, seed=42); fixed full-cohort cluster labels",
        "pooled_oof_macro_r2": pooled.groupby("Condition").R2.mean().to_dict(),
        "mean_fold_macro_r2": macro.mean().to_dict(),
        "primary_comparison": pair_rows[0],
        "margin_rationale": margin_rationale if margin is not None else None,
        "noninferiority_status": "not tested: no justified margin supplied" if margin is None else "exploratory post-review test",
        "limitations": [
            "Full-cohort clusters/thresholds/PCA predate these folds: conditional, transductive analysis.",
            "Targets use the same item responses as input features: not independent academic outcomes.",
            "Five fold scores have overlapping training sets. Ordinary t/Wilcoxon are exploratory.",
            "Corrected t inference is approximate with only five folds; no confirmatory guarantee.",
            "Subject-specific tests are exploratory and unadjusted; do not count subjects as independent replicates.",
            "Model/template selection used this cohort; selection uncertainty is not included.",
            "Pooled OOF R2 averaged over subjects differs from mean within-fold R2.",
            "New common KFold splits differ from the historical StratifiedKFold implementation.",
            "Failure to reject a difference does not establish equivalence or non-inferiority.",
        ],
    }
    if HISTORICAL_PATH.exists():
        historical = pd.read_csv(HISTORICAL_PATH)
        summary["historical_macro_r2"] = historical.groupby("Condition").R2.mean().to_dict()
        summary["historical_subject_labels"] = sorted(historical.Subject.unique().tolist())
        summary["historical_note"] = (
            "Aggregate-only legacy file; fold predictions were not saved. No historical p-value "
            "can be recovered from means. Subject labels differ; no automatic remapping."
        )
    write_json(output / "predictive_summary.json", summary)
    return pooled


def extract_examples(output):
    """Exact saved strings, with current-source matching checked separately."""
    features = read_csv(FEATURE_PATH).sort_values(["accuracy", "IDCode"]).reset_index(drop=True)
    examples = []
    # Deterministic accuracy quantiles, not psychological/ability labels.
    positions = [int(np.floor(q * (len(features) - 1))) for q in [.9, .5, .1]]
    texts = {}
    for paper, template in STRATEGIES.items():
        suffix = "" if template == "A" else f"_{template}"
        path = HERE / f"outputs/template_{template}/all_MiniLM_L6_v2/narratives{suffix}.csv"
        texts[paper] = read_csv(path).set_index("IDCode").narrative_text
    lines = [
        "# Exact saved narrative examples",
        "",
        "Paper Strategy A = code Template C (numeric tokens); B = B (categorical phrases); "
        "C = A (full sentences). These mappings preserve the paper terminology.",
        "",
        "Selected nearest observed ranks to the 90th, 50th and 10th accuracy percentiles. "
        "Example IDs are local aliases, not student IDs. These are observed task-accuracy "
        "descriptions, not psychological profiles. Text is copied verbatim from saved MiniLM inputs.",
        "",
        "| Example | Observed accuracy | Strategy A | Strategy B | Strategy C |",
        "| --- | ---: | --- | --- | --- |",
    ]
    for alias, pos in zip(["Higher accuracy", "Middle accuracy", "Lower accuracy"], positions):
        row = features.iloc[pos]
        record = {"Example": alias, "accuracy": float(row.accuracy)}
        for strategy in STRATEGIES:
            record[f"Strategy_{strategy}"] = str(texts[strategy].loc[row.IDCode])
        examples.append(record)
        cells = [alias, f"{row.accuracy:.4f}"] + [record[f"Strategy_{s}"] for s in STRATEGIES]
        lines.append("| " + " | ".join(c.replace("|", "\\|").replace("\n", "<br>") for c in cells) + " |")
    lines += [
        "",
        "## What the existing comparison controls",
        "",
        "| Property | Strategy A / Template C | Strategy B / Template B | Strategy C / Template A |",
        "| --- | --- | --- | --- |",
        "| Numeric feature count | 8 | 6 | 8 |",
        "| Item count and RT coefficient of variation | Present | Absent | Present |",
        "| Qualitative categories | Absent | Present | Present |",
        "| Numeric precision | Four decimals for continuous values | Two decimals / percentage | Two decimals / percentage |",
        "| Form | Variable-value tokens | Phrases | Sentences |",
        "",
        "This is a comparison of representation strategies, not an isolated syntax experiment. "
        "A valid follow-up should use identical fields, values, precision, category vocabulary, "
        "and field order in the phrase and sentence conditions, with thresholds fitted only on "
        "training students for an inductive evaluation. Adding categories is a separate factor. "
        "These examples do not measure the performance of that proposed follow-up.",
    ]
    pd.DataFrame(examples).to_csv(output / "narrative_examples.csv", index=False)
    (output / "narrative_examples.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def replay_legacy_protocol(output):
    """Replay the old split semantics with current artifacts, without renaming subjects.

    Legacy cross_val_predict passed groups=y_binned, but StratifiedKFold ignores
    groups and stratifies on y itself. Subjects here have integer-valued scores.
    Preserve the old narrative-left merge order; do not sort IDs in this replay.
    """
    marks, features, narrative = read_csv(MARKS_PATH), read_csv(FEATURE_PATH), read_csv(NARRATIVE_PATH)
    merged = narrative[["IDCode", "narrative_gmm_aicc_best_label"]].merge(
        marks[["IDCode", "gmm_aicc_best_label"] + SUBJECTS], on="IDCode", validate="one_to_one"
    ).merge(features, on="IDCode", validate="one_to_one")
    require(len(merged) == len(features), "Legacy replay cohort mismatch")
    conditions = {
        "Narrative_Clusters": pd.get_dummies(merged.narrative_gmm_aicc_best_label).to_numpy(),
        "Numeric_Clusters": pd.get_dummies(merged.gmm_aicc_best_label).to_numpy(),
    }
    rows = []
    for subject in SUBJECTS:
        y = merged[subject].to_numpy(float)
        valid = np.isfinite(y)
        y = y[valid]
        require(np.all(y == np.floor(y)), "Legacy stratification requires discrete targets")
        for condition, values in conditions.items():
            X = values[valid]
            predictions = np.full(len(y), np.nan)
            splits = StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y)
            for train, test in splits:
                model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
                model.fit(X[train], y[train])
                predictions[test] = model.predict(X[test])
            rows.append({
                "Subject": subject, "Condition": condition,
                "R2": r2_score(y, predictions), "MAE": mean_absolute_error(y, predictions),
            })
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "legacy_protocol_current_artifacts.csv", index=False)
    old = pd.read_csv(HISTORICAL_PATH)
    write_json(output / "legacy_replay_summary.json", {
        "current_artifact_macro_r2": frame.groupby("Condition").R2.mean().to_dict(),
        "historical_macro_r2": old.loc[old.Condition.isin(conditions)].groupby("Condition").R2.mean().to_dict(),
        "scope": (
            "Same split/model semantics and merge order as legacy code, using current artifacts. "
            "No subject relabeling. Differences can reflect artifact or software-version changes; "
            "historical inputs/OOF predictions were not versioned in the saved summary."
        ),
    })


def write_manifest(output):
    paths = [
        Path(__file__), ROOT / "cluster_knowledge_trajectories.py",
        HERE / "01_build_narratives.py", HERE / "02_compute_embeddings.py",
        HERE / "03_cluster_embeddings.py", HERE / "reviewer_ablation.py",
        FEATURE_PATH, MARKS_PATH, RAW_PATH, WORKBOOK_PATH, NUMERIC_PATH,
        NARRATIVE_PATH, NARRATIVE_DIR / "embeddings.npy",
    ]
    for template in STRATEGIES.values():
        suffix = "" if template == "A" else f"_{template}"
        paths.append(HERE / f"outputs/template_{template}/all_MiniLM_L6_v2/narratives{suffix}.csv")
    if HISTORICAL_PATH.exists():
        paths.append(HISTORICAL_PATH)
    write_json(output / "manifest.json", {
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        "sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--section", choices=["all", "audit", "predictive", "examples", "legacy"], default="all")
    parser.add_argument("--ni-margin", type=float, help="Exploratory absolute R2 margin; no default")
    parser.add_argument("--margin-rationale", help="Educational justification, not chosen to obtain significance")
    args = parser.parse_args()
    if args.ni_margin is not None and (
        not np.isfinite(args.ni_margin) or args.ni_margin <= 0 or not args.margin_rationale
    ):
        parser.error("--ni-margin requires a positive finite value and --margin-rationale")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.section in ("all", "audit"):
        report = run_audit(args.output_dir)
        print(report["independence_conclusion"], flush=True)
    if args.section in ("all", "examples"):
        extract_examples(args.output_dir)
    if args.section in ("all", "predictive"):
        run_predictive_checks(args.output_dir, args.ni_margin, args.margin_rationale)
    if args.section in ("all", "legacy"):
        replay_legacy_protocol(args.output_dir)
    write_manifest(args.output_dir)
    print(f"Saved revision evidence to {args.output_dir}")


if __name__ == "__main__":
    main()

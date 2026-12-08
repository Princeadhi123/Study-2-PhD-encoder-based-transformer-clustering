"""Fold-local, same-assessment prediction and information-matched text controls.

All data-dependent preprocessing and GMM selection use training students only.
The pretrained encoder is loaded from an explicit local directory, offline.
Existing full-cohort label files are not inputs to the primary evaluation.
"""

import argparse
import hashlib
import json
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from revision_checks import (
    FEATURES, FEATURE_PATH, HERE, MARKS_PATH, ROOT, SUBJECTS, WORKBOOK_PATH,
    load_module, paired_statistics, read_csv, require, run_audit, write_json,
)

OUTPUT = HERE / "reviewer_ablation_results/corrected_evaluation"
MODEL_PATH = (
    Path.home() / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2"
    / "snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
)
SEED = 42
N_SPLITS = 5
N_INIT = 20
BRANCHES = {
    "Narrative_Clusters": "A",
    "Matched_Tokens": "CONTROLLED_TOKENS",
    "Matched_Phrases": "CONTROLLED_PHRASE",
}
CONDITIONS = [
    "Narrative_Clusters", "Numeric_Clusters", "Raw_Features",
    "Nar_Clusters+Raw", "Num_Clusters+Raw", "Matched_Tokens", "Matched_Phrases",
]
COMPARISONS = [
    ("Narrative_vs_Numeric", "Narrative_Clusters", "Numeric_Clusters"),
    ("Sentence_vs_Matched_Phrases", "Narrative_Clusters", "Matched_Phrases"),
    ("Matched_Phrases_vs_Tokens", "Matched_Phrases", "Matched_Tokens"),
    ("Narrative_plus_Raw_vs_Raw", "Nar_Clusters+Raw", "Raw_Features"),
    ("Numeric_plus_Raw_vs_Raw", "Num_Clusters+Raw", "Raw_Features"),
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gmm_parameter_count(k, d, covariance):
    covariance_params = {
        "full": k * d * (d + 1) // 2, "diag": k * d,
        "tied": d * (d + 1) // 2, "spherical": k,
    }[covariance]
    return (k - 1) + k * d + covariance_params


def select_gmm(train):
    """AICc-only selection, identical grid/settings for every representation."""
    n, d = train.shape
    best, best_info, rows = None, None, []
    for k in range(2, 11):
        for covariance in ("full", "diag", "tied", "spherical"):
            p = gmm_parameter_count(k, d, covariance)
            row = {"K": k, "Covariance": covariance, "Parameters": p}
            if n <= p + 1:
                rows.append({**row, "Status": "invalid_AICc_sample_size"})
                continue
            gm = GaussianMixture(
                n_components=k, covariance_type=covariance,
                random_state=SEED, n_init=N_INIT, max_iter=100, reg_covar=1e-6,
            )
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    gm.fit(train)
                require(gm._n_parameters() == p, "GMM parameter formula mismatch")
                if not gm.converged_:
                    rows.append({**row, "Status": "not_converged"})
                    continue
                aic = float(gm.aic(train))
                aicc = aic + 2 * p * (p + 1) / (n - p - 1)
                require(np.isfinite(aicc), "Nonfinite GMM AICc")
                fitted = {
                    **row, "AIC": aic, "AICc": aicc, "Status": "ok",
                    "Warnings": [str(w.message) for w in caught],
                }
                rows.append(fitted)
                if best_info is None or aicc < best_info["AICc"]:
                    best, best_info = gm, fitted
            except (ValueError, np.linalg.LinAlgError) as exc:
                rows.append({**row, "Status": "fit_error", "Error": str(exc)})
    require(best is not None, "No converged finite-AICc GMM candidate")
    return best, best_info, rows


def numeric_payload(text):
    return re.findall(r"\d+(?:\.\d+)?", text)


def load_encoder(path):
    require(path.is_dir(), f"Local encoder snapshot not found: {path}; no downloads are attempted.")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_TF"] = "0"
    from sentence_transformers import SentenceTransformer
    import torch

    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    return SentenceTransformer(str(path), device="cpu", local_files_only=True)


def encode(encoder, texts):
    lengths = [len(ids) for ids in encoder.tokenizer(
        texts, truncation=False, padding=False, add_special_tokens=True
    )["input_ids"]]
    require(max(lengths) <= encoder.max_seq_length,
            "A narrative exceeds the encoder token limit; stop rather than silently truncate fields.")
    values = encoder.encode(
        texts, batch_size=32, show_progress_bar=False,
        convert_to_numpy=True, normalize_embeddings=False,
    )
    require(np.isfinite(values).all(), "Nonfinite embeddings")
    return values, max(lengths)


def signature(model_path):
    import scipy
    import sklearn
    import sentence_transformers
    import torch
    import transformers

    inputs = [
        Path(__file__), HERE / "01_build_narratives.py", HERE / "revision_checks.py",
        FEATURE_PATH, MARKS_PATH, WORKBOOK_PATH,
    ]
    model_files = sorted(
        p for p in model_path.rglob("*")
        if p.is_file() and p.suffix in {".json", ".txt", ".safetensors", ".bin"}
    )
    require(bool(model_files), "Empty local model snapshot")
    spec = {
        "seed": SEED, "splits": N_SPLITS, "gmm_n_init": N_INIT,
        "gmm_k": list(range(2, 11)), "covariances": ["full", "diag", "tied", "spherical"],
        "pca_components": 8, "rf_n_estimators": 100, "features": FEATURES,
        "subjects": SUBJECTS, "branches": BRANCHES,
        "input_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in inputs},
        "model_sha256": {str(p.relative_to(model_path)): sha256(p) for p in model_files},
        "software": {
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "sentence_transformers": sentence_transformers.__version__,
            "torch": torch.__version__, "transformers": transformers.__version__,
        },
    }
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    return digest, spec


def fold_design(features, train_idx, test_idx, builder, encoder):
    """No targets/old labels are accepted by this function."""
    train = features.iloc[train_idx][["IDCode"] + FEATURES].copy()
    test = features.iloc[test_idx][["IDCode"] + FEATURES].copy()
    scaler = StandardScaler().fit(train[FEATURES])
    numeric_train, numeric_test = scaler.transform(train[FEATURES]), scaler.transform(test[FEATURES])
    gm, info, grid = select_gmm(numeric_train)
    fitted = {"Numeric_Clusters": gm}
    train_labels = {"Numeric_Clusters": gm.predict(numeric_train)}
    test_labels = {"Numeric_Clusters": gm.predict(numeric_test)}
    metadata = {"Numeric_Clusters": {**info, "Grid": grid}}
    projections = {}
    text_records = []
    payloads = {}
    for branch, template in BRANCHES.items():
        training_text = builder.build_narratives(train, reference_df=train, template=template)
        testing_text = builder.build_narratives(test, reference_df=train, template=template)
        tr_text = training_text.narrative_text.tolist()
        te_text = testing_text.narrative_text.tolist()
        payloads[branch] = [numeric_payload(s) for s in tr_text + te_text]
        tr_emb, tr_max = encode(encoder, tr_text)
        te_emb, te_max = encode(encoder, te_text)
        pca = PCA(n_components=8, svd_solver="full", random_state=SEED).fit(tr_emb)
        tr_pca, te_pca = pca.transform(tr_emb), pca.transform(te_emb)
        gm, info, grid = select_gmm(tr_pca)
        fitted[branch] = gm
        train_labels[branch], test_labels[branch] = gm.predict(tr_pca), gm.predict(te_pca)
        projections[branch] = (tr_pca, te_pca)
        metadata[branch] = {
            **info, "Grid": grid, "Max_train_tokens": tr_max, "Max_test_tokens": te_max,
            "PCA_train_explained_variance": float(pca.explained_variance_ratio_.sum()),
            "Train_text_sha256": hashlib.sha256("\n".join(tr_text).encode()).hexdigest(),
            "Test_text_sha256": hashlib.sha256("\n".join(te_text).encode()).hexdigest(),
        }
        text_records.append({"Condition": branch, "Text": te_text[0]})
    require(payloads["Narrative_Clusters"] == payloads["Matched_Phrases"] == payloads["Matched_Tokens"],
            "Information-matched controls differ in numeric content/precision/order")
    design = {}
    for branch in train_labels:
        categories = np.arange(fitted[branch].n_components)
        tr_onehot = (train_labels[branch][:, None] == categories).astype(float)
        te_onehot = (test_labels[branch][:, None] == categories).astype(float)
        design[branch] = (tr_onehot, te_onehot)
    design["Raw_Features"] = (numeric_train, numeric_test)
    for name, branch in [("Nar_Clusters+Raw", "Narrative_Clusters"), ("Num_Clusters+Raw", "Numeric_Clusters")]:
        tr, te = design[branch]
        design[name] = (np.column_stack([tr, numeric_train]), np.column_stack([te, numeric_test]))
    # Evaluate every partition in BOTH shared views, never a cross-space ratio.
    geometry = []
    for view, matrix in {
        "Numeric_standardized": numeric_test,
        "Sentence_PCA8": projections["Narrative_Clusters"][1],
    }.items():
        for branch, labels in test_labels.items():
            k = len(np.unique(labels))
            value = float(silhouette_score(matrix, labels, metric="euclidean")) if 1 < k < len(labels) else None
            geometry.append({
                "View": view, "Condition": branch, "Metric": "Euclidean silhouette",
                "Silhouette": value, "N_test": len(test_idx), "K_test": k,
            })
    # Save fitted preprocessing parameters sufficient to inspect train-only fitting.
    reference = train[FEATURES].median().to_dict()
    thresholds = {
        c: list(builder._compute_thresholds(train[c]))
        for c in ["avg_rt", "var_rt", "longest_correct_streak",
                  "longest_incorrect_streak", "consecutive_correct_rate"]
    }
    metadata["preprocessing"] = {
        "Training_medians": reference, "Training_quantiles": thresholds,
        "Accuracy_absolute_cutoffs": [.60, .85],
        "Scaler_mean": scaler.mean_.tolist(), "Scaler_scale": scaler.scale_.tolist(),
        "Constant_training_features": [FEATURES[i] for i, v in enumerate(scaler.var_) if v == 0],
    }
    return design, metadata, geometry, text_records


def summarize_predictions(output, prediction_rows, geometry_rows, selection_rows, spec, digest, margin, rationale):
    predictions = pd.DataFrame(prediction_rows)
    require(not predictions.duplicated(["Row", "Subject", "Condition"]).any(), "Duplicate OOF prediction")
    require(predictions.groupby("Row").Fold.nunique().eq(1).all(), "Unpaired fold assignment")
    require(predictions.groupby(["Row", "Subject"]).Observed.nunique().eq(1).all(), "Outcome mismatch")
    expected = predictions.Row.nunique() * len(SUBJECTS) * len(CONDITIONS)
    require(len(predictions) == expected, "Incomplete condition/subject OOF coverage")
    rows, fold_rows = [], []
    for (subject, condition), group in predictions.groupby(["Subject", "Condition"]):
        rows.append({
            "Subject": subject, "Condition": condition, "N": len(group),
            "R2": r2_score(group.Observed, group.Predicted),
            "MAE": mean_absolute_error(group.Observed, group.Predicted),
        })
        for fold, subset in group.groupby("Fold"):
            require(subset.Observed.var() > 0, "Undefined within-fold R2")
            fold_rows.append({
                "Subject": subject, "Condition": condition, "Fold": int(fold),
                "N_test": len(subset), "N_train": len(group) - len(subset),
                "R2": r2_score(subset.Observed, subset.Predicted),
                "MAE": mean_absolute_error(subset.Observed, subset.Predicted),
            })
    scores, folds = pd.DataFrame(rows), pd.DataFrame(fold_rows)
    macro = folds.groupby(["Fold", "Condition"]).R2.mean().unstack("Condition")
    differences, inference = [], []
    for comparison, left, right in COMPARISONS:
        for subject in ["Macro_mean"] + SUBJECTS:
            values = macro if subject == "Macro_mean" else folds.loc[folds.Subject.eq(subject)].pivot(
                index="Fold", columns="Condition", values="R2"
            )
            deltas = values[left] - values[right]
            ratio = float((folds.N_test / folds.N_train).mean())
            inference.append({
                "Comparison": comparison, "Subject": subject,
                "Left": left, "Right": right,
                **paired_statistics(deltas.to_numpy(), ratio, margin if comparison == "Narrative_vs_Numeric" else None),
            })
            for fold, delta in deltas.items():
                differences.append({
                    "Comparison": comparison, "Subject": subject, "Fold": int(fold),
                    "Left_R2": float(values.loc[fold, left]), "Right_R2": float(values.loc[fold, right]),
                    "Delta_R2": float(delta),
                })
    predictions.to_csv(output / "predictive_oof.csv", index=False)
    scores.to_csv(output / "predictive_validity_cv.csv", index=False)
    folds.to_csv(output / "predictive_folds.csv", index=False)
    pd.DataFrame(differences).to_csv(output / "paired_fold_differences.csv", index=False)
    pd.DataFrame(inference).to_csv(output / "paired_statistics.csv", index=False)
    pd.DataFrame(geometry_rows).to_csv(output / "shared_geometry.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(output / "fold_model_selection.csv", index=False)
    summary = {
        "status": "complete", "signature": digest,
        "n_students": predictions.Row.nunique(), "subjects": SUBJECTS,
        "protocol": (
            "Common shuffled five-fold KFold, seed 42. Training-only narrative thresholds, "
            "StandardScaler, PCA8(full SVD), GMM AICc grid K2-10/all four covariance types/"
            "20 initializations; training-only RF100, seed42. Fixed offline pretrained MiniLM. "
            "Test clusters assigned with training GMM.predict; no cached cohort cluster labels."
        ),
        "validation_scope": "Held-out-student prediction of same-assessment subject scores; not independent external outcomes.",
        "pooled_oof_macro_r2": scores.groupby("Condition").R2.mean().to_dict(),
        "mean_fold_macro_r2": macro.mean().to_dict(),
        "primary_comparison": inference[0],
        "ablation_comparisons": [r for r in inference if r["Subject"] == "Macro_mean"][1:3],
        "noninferiority": (
            {"margin_r2": margin, "rationale": rationale, "status": "exploratory post-review"}
            if margin is not None else {"status": "not tested; no justified margin specified"}
        ),
        "interpretation_limits": [
            "Same responses underlie engineered inputs and subject-score targets.",
            "Only five folds; ordinary paired tests assume more independence than overlapping training sets provide.",
            "Corrected t-test intervals/p-values are approximate; signed-rank sign enumeration is exploratory.",
            "Exact two-sided signed-rank p-values with five nonzero pairs cannot be below 0.0625.",
            "Subject-specific and secondary-comparison tests are exploratory, unadjusted for multiplicity.",
            "Model family/template choice followed earlier cohort exploration; this is not a new independent replication.",
            "The information-matched controls preserve numbers, precision, order and category meanings, "
            "but phrase-to-sentence wording also changes grammatical/function words, length and tokenization. "
            "Do not claim an isolated causal effect of syntax.",
            "Shared-space geometry is descriptive and is reported in both numeric and sentence-PCA views, without cross-space ratios.",
            "Pooled OOF R2 averaged over subjects differs from the average of within-fold R2.",
            "No teacher/student intervention or psychological construct validity was tested.",
        ],
        "legacy_reconciliation": {
            "archived_commit": "d6b2d86",
            "archived_numeric_k": 4,
            "archived_numeric_macro_r2_reproduced": 0.4700942959838016,
            "current_full_cohort_numeric_k": 5,
            "current_fixed_label_legacy_protocol_macro_r2": 0.3903151687300032,
            "conclusion": "Historical figure used stale four-cluster labels cached in marks_with_clusters.csv; not the later five-cluster baseline.",
        },
    }
    # NumPy counts must become plain ints for strict JSON serialization.
    summary["n_students"] = int(summary["n_students"])
    write_json(output / "manifest.json", spec)
    write_json(output / "evaluation_summary.json", summary)
    return scores


def run_evaluation(output=OUTPUT, model_path=MODEL_PATH, margin=None, margin_rationale=None):
    require(margin is None or (np.isfinite(margin) and margin > 0 and bool(
        margin_rationale and margin_rationale.strip()
    )), "Non-inferiority requires a positive finite margin and substantive rationale.")
    output, model_path = Path(output), Path(model_path)
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = output / "folds"
    checkpoints.mkdir(exist_ok=True)
    require(model_path.is_dir(), f"Missing local model: {model_path}; network is not used.")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_TF"] = "0"
    digest, spec = signature(model_path)
    run_path = output / "run_signature.json"
    if run_path.exists():
        require(json.loads(run_path.read_text())["signature"] == digest,
                "Inputs/config/software changed. Use a new --output-dir to preserve the previous run.")
    else:
        write_json(run_path, {"signature": digest})
    features = read_csv(FEATURE_PATH)[["IDCode"] + FEATURES].sort_values("IDCode").reset_index(drop=True)
    require(np.isfinite(features[FEATURES].to_numpy(float)).all(), "Nonfinite feature values")
    workbook = pd.read_excel(WORKBOOK_PATH, dtype={"IDCode": str})
    require(workbook.IDCode.is_unique and workbook.IDCode.notna().all(), "Invalid workbook IDs")
    cohort = features.merge(workbook[["IDCode"] + SUBJECTS], on="IDCode", validate="one_to_one", how="left")
    require(len(cohort) == len(features) and np.isfinite(cohort[SUBJECTS].to_numpy(float)).all(),
            "Missing subject outcome; no silent cohort attrition")
    # Catch and restore the legacy numeric module's global warning filter.
    audit_path = output / "audit"
    if not (audit_path / "leakage_audit.json").exists():
        with warnings.catch_warnings():
            run_audit(audit_path)
    builder = load_module("fold_local_narrative_builder", HERE / "01_build_narratives.py")
    splits = list(KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(features))
    covered = np.zeros(len(features), dtype=int)
    encoder = None
    prediction_rows, geometry_rows, selection_rows = [], [], []
    for fold, (train, test) in enumerate(splits, 1):
        require(not np.intersect1d(train, test).size, "Fold overlap")
        covered[test] += 1
        marker = checkpoints / f"fold_{fold}_complete.json"
        if marker.exists():
            saved = json.loads(marker.read_text())
            require(saved["signature"] == digest and saved["test_rows"] == test.tolist(),
                    "Checkpoint provenance mismatch")
            print(f"Reusing frozen fold {fold}", flush=True)
        else:
            if encoder is None:
                encoder = load_encoder(model_path)
            print(f"Fitting fold {fold}/{N_SPLITS}: train={len(train)}, test={len(test)}", flush=True)
            with threadpool_limits(limits=1):
                designs, metadata, geometry, examples = fold_design(features, train, test, builder, encoder)
                fold_predictions = []
                for subject in SUBJECTS:
                    y_train = cohort.iloc[train][subject].to_numpy(float)
                    y_test = cohort.iloc[test][subject].to_numpy(float)
                    for condition in CONDITIONS:
                        tr, te = designs[condition]
                        regressor = RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=1)
                        regressor.fit(tr, y_train)
                        pred = regressor.predict(te)
                        for row, actual, estimate in zip(test, y_test, pred):
                            fold_predictions.append({
                                "Row": int(row + 1), "Fold": fold, "Subject": subject,
                                "Condition": condition, "Observed": float(actual), "Predicted": float(estimate),
                                "Absolute_error": float(abs(actual - estimate)),
                            })
            saved = {
                "signature": digest, "fold": fold, "train_rows": train.tolist(), "test_rows": test.tolist(),
                "metadata": metadata, "geometry": geometry, "examples": examples,
                "predictions": fold_predictions,
            }
            # This final marker is also the complete immutable fold checkpoint.
            write_json(marker, saved)
            print(f"Saved fold {fold}: " + ", ".join(
                f"{b} K={metadata[b]['K']}" for b in ["Numeric_Clusters"] + list(BRANCHES)
            ), flush=True)
        prediction_rows.extend(saved["predictions"])
        geometry_rows.extend({"Fold": fold, **r} for r in saved["geometry"])
        for branch in ["Numeric_Clusters"] + list(BRANCHES):
            chosen = saved["metadata"][branch]
            selection_rows.append({
                "Fold": fold, "Condition": branch, "K": chosen["K"],
                "Covariance": chosen["Covariance"], "AICc": chosen["AICc"],
                "N_train": len(train), "N_test": len(test),
            })
    require(np.all(covered == 1), "OOF coverage failure")
    scores = summarize_predictions(
        output, prediction_rows, geometry_rows, selection_rows, spec, digest, margin, margin_rationale
    )
    print(scores.groupby("Condition").R2.mean().to_string(), flush=True)
    print(f"Completed fold-local evaluation: {output}", flush=True)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--ni-margin", type=float)
    parser.add_argument("--margin-rationale")
    args = parser.parse_args()
    run_evaluation(args.output_dir, args.model_path, args.ni_margin, args.margin_rationale)


if __name__ == "__main__":
    main()

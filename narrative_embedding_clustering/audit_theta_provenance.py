"""Capture aggregate theta evidence without fitting or reverse-engineering IRT.

This audit checks the supplied workbook, not the original calibration method.
Outputs contain score-level mappings and cluster aggregates, not student IDs.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKBOOK = ROOT / "data/EQTd_DAi_25_cleaned 3_1 for Prince.xlsx"
RESULTS = HERE / "reviewer_ablation_results"
OUTPUT = RESULTS / "comment_1_2/audit"
EXPECTED_WORKBOOK_SHA256 = (
    "320346190cbab0fba1ff98f7cb848faaac04bc60a7fcef74df04f47573be325c"
)
ITEMS = {
    "TOTAL": list(range(1, 58)),
    "S1": list(range(1, 11)) + [36, 37, 50, 51, 52, 53, 57],
    "S2": list(range(1, 17)) + list(range(28, 36))
    + list(range(38, 45)) + [54, 55, 56],
    "S3": [25, 26, 27, 48, 49],
    "S5": [17, 18, 19, 20, 21, 45, 46, 47],
    "S6": [22, 23, 24, 50, 51, 52, 53],
}
EXPECTED_LEVELS = {"TOTAL": 48, "S1": 16, "S2": 32, "S3": 6, "S5": 9, "S6": 8}
DISPLAY = {
    "T10_theta_S1": "S1", "T10_theta_S2": "S2", "T10_theta_S3": "S3",
    "T10_theta_S5": "S4", "T10_theta_S6": "S5",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    digest = hashlib.sha256(WORKBOOK.read_bytes()).hexdigest()
    require(digest == EXPECTED_WORKBOOK_SHA256,
            "Workbook changed; review the new source before updating this audit.")
    frame = pd.read_excel(WORKBOOK, sheet_name=0)
    require(len(frame) == 541 and frame["IDCode"].is_unique,
            "Unexpected source cohort or duplicate IDs.")
    responses = frame[[f"x{i}" for i in range(1, 58)]]
    require(responses.isin([0, 1]).all().all(), "Nonbinary/missing item responses.")
    workbook = load_workbook(WORKBOOK, data_only=False)
    sheet = workbook.worksheets[0]
    headers = {cell.value: cell.column for cell in sheet[1]}
    codebook = workbook["Sheet1"]
    codebook_labels = {
        row[0].value: row[4].value for row in codebook.iter_rows(min_row=2)
        if row[0].value is not None
    }
    checks, lookups = [], []
    for score, item_numbers in ITEMS.items():
        theta = f"T10_theta_{score}"
        item_sum = frame[[f"x{i}" for i in item_numbers]].sum(axis=1)
        require(item_sum.eq(frame[score]).all(), f"Item-sum mismatch: {score}")
        require(np.isfinite(frame[theta].to_numpy(dtype=float)).all(),
                f"Missing/nonfinite theta: {theta}")
        levels = frame[[score, theta]].drop_duplicates().sort_values(score)
        require(levels[score].is_unique and levels[theta].is_unique,
                f"Mapping is not one-to-one: {theta}")
        require(len(levels) == EXPECTED_LEVELS[score],
                f"Unexpected score-level count: {theta}")
        require(levels[theta].diff().dropna().gt(0).all(),
                f"Mapping is not strictly increasing: {theta}")
        predicted = frame[score].map(levels.set_index(score)[theta])
        require(predicted.eq(frame[theta]).all(), f"Lookup mismatch: {theta}")
        formula_count = sum(
            sheet.cell(row, headers[theta]).data_type == "f"
            for row in range(2, len(frame) + 2)
        )
        require(formula_count == 0, f"Theta now contains formulas: {theta}")
        checks.append({
            "raw_score": score, "theta": theta, "n": len(frame),
            "item_sum_exact_matches": int(item_sum.eq(frame[score]).sum()),
            "raw_score_levels": len(levels), "theta_levels": len(levels),
            "theta_lookup_exact_matches": int(predicted.eq(frame[theta]).sum()),
            "strictly_increasing": True, "theta_formula_cells": formula_count,
            "raw_score_codebook_label": codebook_labels[score],
            "theta_codebook_label": codebook_labels[theta],
        })
        counts = frame[score].value_counts()
        for raw, ability in levels.itertuples(index=False, name=None):
            lookups.append({
                "raw_score_variable": score, "theta_variable": theta,
                "raw_score": int(raw), "theta": float(ability),
                "n_students": int(counts.loc[raw]),
            })

    labels_path = HERE / "outputs/template_A/all_MiniLM_L6_v2/narrative_clusters.csv"
    labels = pd.read_csv(labels_path)
    require(labels["IDCode"].is_unique, "Duplicate narrative IDs.")
    theta_cols = [f"T10_theta_{score}" for score in ITEMS]
    matched = labels[["IDCode", "narrative_best_label"]].merge(
        frame[["IDCode"] + theta_cols], on="IDCode", validate="one_to_one")
    require(len(matched) == 537, "Unexpected matched cluster cohort.")
    means = matched.groupby("narrative_best_label")[theta_cols].mean().round(3)
    means["n"] = matched.groupby("narrative_best_label").size()
    archived_path = RESULTS / "external_validity_theta_cluster_means.csv"
    archived = pd.read_csv(archived_path).set_index("narrative_best_label")
    archived_columns = {
        "T10_theta_S5": "T10_theta_S4",
        "T10_theta_S6": "T10_theta_S5",
    }
    displayed = means.rename(columns=archived_columns)
    require(displayed.index.equals(archived.index), "Archived cluster IDs differ.")
    require(displayed.columns.equals(archived.columns), "Archived schema differs.")
    require(displayed.eq(archived).all().all(), "Archived cluster means differ.")

    summary = {
        "workbook_sha256": digest,
        "scope": "Observed workbook mappings; no IRT calibration or model fitting.",
        "source_n": len(frame), "cluster_n": len(matched),
        "checks": checks,
        "line_chart_display_to_source": {v: k for k, v in DISPLAY.items()},
        "archived_means_exact_at_three_decimals": True,
        "input_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (WORKBOOK, labels_path, archived_path)
        },
        "interpretation": {
            "established": "Theta is one-to-one and increasing in each corresponding "
            "raw score in these 541 records, including differing response patterns.",
            "not_established": "Original estimator, calibration sample, item parameters, "
            "meaning of T10, scale transform, or treatment of extreme scores.",
            "caution": "Observed score-level mappings do not identify the original "
            "scoring algorithm or establish a separate measurement source.",
        },
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(lookups).to_csv(OUTPUT / "theta_score_lookup.csv", index=False)
    means.to_csv(OUTPUT / "theta_cluster_means_source_labels.csv")
    (OUTPUT / "theta_provenance.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"Passed: {len(frame)} source students, six exact score-to-theta mappings, "
          f"{len(matched)} matched students, archived cluster means reproduced.")
    print(f"Aggregate evidence written to {OUTPUT}")


if __name__ == "__main__":
    main()

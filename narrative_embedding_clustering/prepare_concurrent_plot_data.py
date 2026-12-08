"""Freeze aggregate plotting inputs; do not fit clusters or infer questionnaire anchors."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = HERE / "reviewer_ablation_results"
OUTPUT = RESULTS / "concurrent_profiles"
WORKBOOK = ROOT / "data/EQTd_DAi_25_cleaned 3_1 for Prince.xlsx"
LABELS = HERE / "outputs/template_A/all_MiniLM_L6_v2/narrative_clusters.csv"
GROUP = "narrative_gmm_aicc_best_label"
DOMAINS = [
    ("S1", "S1", "Thinking skills", list(range(1, 11)) + [36, 37, 50, 51, 52, 53, 57]),
    ("S2", "S2", "Numbers and operations",
     list(range(1, 17)) + list(range(28, 36)) + list(range(38, 45)) + [54, 55, 56]),
    ("S3", "S3", "Algebra", [25, 26, 27, 48, 49]),
    ("S4", "S5", "Geometry and measurement", [17, 18, 19, 20, 21, 45, 46, 47]),
    ("S5", "S6", "Data handling", [22, 23, 24, 50, 51, 52, 53]),
]
QUESTIONS = {
    "self_perception_1": "I like to be in school",
    "self_perception_2": "I like mathematics",
    "self_perception_4": "It is important for me to know mathematics",
    "self_perception_5": "I'm good in reading",
    "self_perception_6": "I'm good in writing",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    require(not OUTPUT.exists(), "Snapshot already exists; do not silently recompute it.")
    frame = pd.read_excel(WORKBOOK, sheet_name=0)
    codebook = pd.read_excel(WORKBOOK, sheet_name="Sheet1", header=None)
    descriptions = dict(zip(codebook.iloc[:, 0], codebook.iloc[:, 4]))
    labels = pd.read_csv(LABELS)
    require(frame.IDCode.is_unique and labels.IDCode.is_unique, "Duplicate student IDs")
    require(len(frame) == 541 and len(labels) == 537, "Unexpected cohort sizes")
    require(labels[GROUP].eq(labels.narrative_best_label).all(),
            "Historical and selected label columns differ")
    require(set(labels[GROUP]) == set(range(8)), "Unexpected cluster IDs")
    responses = frame[[f"x{i}" for i in range(1, 58)]]
    require(responses.isin([0, 1]).all().all(), "Item responses are not complete binary scores")
    require(responses.sum(axis=1).eq(frame.TOTAL).all(), "Total reconstruction failed")
    matched = labels[["IDCode", GROUP]].merge(frame, on="IDCode", validate="one_to_one")
    require(len(matched) == 537, "Unmatched cluster students")
    order = [int(c) for c in matched.groupby(GROUP).TOTAL.mean().sort_values(ascending=False).index]
    sizes = matched.groupby(GROUP).size()
    score_rows, theta_rows, question_rows, distribution_rows = [], [], [], []
    prior = json.loads((RESULTS / "comment_1_2/audit/theta_provenance.json").read_text())
    require(sha256(WORKBOOK) == prior["workbook_sha256"], "Workbook differs from theta audit")
    source_theta = pd.read_csv(
        RESULTS / "comment_1_2/audit/theta_cluster_means_source_labels.csv"
    ).set_index("narrative_best_label")
    for display, source, name, items in DOMAINS:
        require(frame[[f"x{i}" for i in items]].sum(axis=1).eq(frame[source]).all(),
                f"Domain reconstruction failed: {source}")
        maximum = len(items)
        theta = f"T10_theta_{source}"
        require(np.isfinite(matched[[source, theta]].to_numpy()).all(), "Missing score or theta")
        for cluster in order:
            sub = matched.loc[matched[GROUP].eq(cluster)]
            score_rows.append({
                "cluster": cluster, "n": len(sub), "display_domain": display,
                "source_domain": source, "domain_name": name, "max_score": maximum,
                "mean_raw_score": float(sub[source].mean()),
                "mean_percent_correct": float(100 * sub[source].mean() / maximum),
            })
            estimate = float(sub[theta].mean())
            require(abs(estimate - source_theta.loc[cluster, theta]) <= 0.00050001,
                    "IRT mean differs from audited aggregate")
            theta_rows.append({
                "cluster": cluster, "n": len(sub), "display_domain": display,
                "source_column": theta, "mean_supplied_irt": estimate,
            })
    for question, wording in QUESTIONS.items():
        require(wording in str(descriptions[question]), f"Codebook wording changed: {question}")
        require(matched[question].dropna().isin(range(5)).all(), "Unexpected response codes")
        question_rows.append({
            "source_column": question, "question": wording,
            "n_observed": int(matched[question].notna().sum()),
            "n_missing": int(matched[question].isna().sum()),
        })
        for cluster in order:
            values = matched.loc[matched[GROUP].eq(cluster), question]
            for category in ["0", "1", "2", "3", "4", "Missing"]:
                count = int(values.isna().sum() if category == "Missing"
                            else values.eq(int(category)).sum())
                distribution_rows.append({
                    "cluster": cluster, "question": question, "category": category,
                    "count": count, "cluster_n": len(values),
                    "percent_of_cluster": float(100 * count / len(values)),
                    "n_observed": int(values.notna().sum()),
                })
    distributions = pd.DataFrame(distribution_rows)
    grouped = distributions.groupby(["cluster", "question"])
    require(grouped["count"].sum().eq(grouped["cluster_n"].first()).all(),
            "Distribution count denominators differ")
    require(np.allclose(grouped.percent_of_cluster.sum(), 100), "Percentages do not sum to 100")
    membership_rows = []
    for item in range(1, 58):
        memberships = [display for display, _, _, items in DOMAINS if item in items]
        membership_rows.append({"item": f"x{item}", "domains": ",".join(memberships)})
    metadata = {
        "cohort_n": 537,
        "cluster_column": GROUP,
        "cluster_order": order,
        "cluster_order_reason": "Descending observed full-cohort mean TOTAL score",
        "cluster_sizes": {str(c): int(sizes.loc[c]) for c in order},
        "domains": [
            {"display": display, "source": source, "name": name, "max_score": len(items),
             "items": items, "percent_of_57_items": 100 * len(items) / 57}
            for display, source, name, items in DOMAINS
        ],
        "questions": question_rows,
        "categories": ["0", "1", "2", "3", "4", "Missing"],
        "questionnaire_cautions": [
            "The workbook codebook gives item wording but no response anchors.",
            "Code 0 is retained as recorded; it is not assumed to be missing or disagreement.",
            "Blank cells are shown separately as Missing; no imputation.",
            "self_perception_3 (I'm good in mathematics) is codebook-listed but absent from data.",
            "MEAN_PERCPT is omitted: mixed item content and undocumented composite scoring.",
            "Questionnaire administration timing and pipeline-wide exclusion are not established here.",
        ],
        "score_cautions": [
            "Percent correct = 100 * domain score / documented number of binary scored items.",
            "This is not percentage variance explained or IRT converted to a percentage.",
            "Domain memberships overlap and are not a partition of the 57 items.",
            "Percentage correct is not adjusted for differences in domain difficulty.",
            "Supplied IRT scale units/calibration are not established; no cross-domain equating assumed.",
            "These are full-cohort same-assessment descriptions, not cross-validated or external validation.",
        ],
        "source_sha256": {
            str(p.relative_to(ROOT)): sha256(p) for p in (WORKBOOK, LABELS)
        },
        "theta_audit": "reviewer_ablation_results/comment_1_2/audit/theta_provenance.json",
    }
    OUTPUT.mkdir()
    pd.DataFrame(score_rows).to_csv(OUTPUT / "domain_scores.csv", index=False)
    pd.DataFrame(theta_rows).to_csv(OUTPUT / "supplied_irt.csv", index=False)
    distributions.to_csv(OUTPUT / "perception_distributions.csv", index=False)
    pd.DataFrame(membership_rows).to_csv(OUTPUT / "domain_item_membership.csv", index=False)
    (OUTPUT / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "n": len(matched), "order": order,
        "maximum_scores": [len(d[3]) for d in DOMAINS],
        "question_coverage": question_rows,
        "output": str(OUTPUT),
    }, indent=2))


if __name__ == "__main__":
    main()

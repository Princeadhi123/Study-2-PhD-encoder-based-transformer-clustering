# Concurrent profiles - frozen snapshot and figures

This folder holds the frozen snapshot consumed by
`narrative_embedding_clustering/plot_concurrent_profiles.py`. The renderer
reads only these files; it performs no statistics, aggregation, or model
fitting.

## Run

```
C:/Users/pdaadh/AppData/Local/Programs/Python/Python313/python.exe \
    plot_concurrent_profiles.py
```

```
C:/Users/pdaadh/AppData/Local/Programs/Python/Python313/python.exe \
    narrative_embedding_clustering/plot_concurrent_profiles.py --irt-coverage-only
```

From `C:/Users/pdaadh/Desktop/Study-2/`, renders only
`fig12_theta_line_chart_s1_s5.*` (supplied-IRT line chart) to
`reviewer_ablation_results/figures/`.

```
C:/Users/pdaadh/AppData/Local/Programs/Python/Python313/python.exe \
    narrative_embedding_clustering/plot_concurrent_profiles.py --perception-profiles-only
```

From `C:/Users/pdaadh/Desktop/Study-2/`, renders only
`fig13_external_validity_perception.*` (self-perception profile lines) to
`reviewer_ablation_results/figures/`.

From `narrative_embedding_clustering/`. Outputs PNG/PDF/SVG for both figures
to `reviewer_ablation_results/figures/` under the legacy basenames
`fig13_external_validity_perception` and `fig14_external_validity_heatmap`.
Existing outputs are archived with a `_before_redesign_<timestamp>` suffix
before being replaced. The basenames are historical only - neither figure
title nor caption claims external validity.

## Figure captions

**fig13_external_validity_perception - Self-Perception Profiles by
Narrative Cluster.** Mean recorded response to each available
self-perception question, shown as eight cluster-coloured lines across
the five questions. Colours match cluster IDs in the IRT chart; all lines
use response coding from 0 to 4 (0 lowest, 4 highest); the displayed
vertical axis spans 2 to 4 for readability. Means exclude missing
responses question-by-question and retain recorded zeros. These
questions are distinct and are not combined into a single psychological
scale; connecting lines are visual guides, not time trends. Per-cluster
response counts and exact question wordings are in
perception_question_means.csv. The previous dot-panel and distribution
views are archived.

**fig14_external_validity_heatmap - Same-Assessment Profiles: Domain Scores
and Supplied IRT Estimates.** Percent correct = 100 x domain score /
available marks. Source S5 and S6 display as S4 and S5. Some items
contribute to multiple domains; percentages are not adjusted for domain
difficulty. Full-cohort descriptive associations, not independent
validation. IRT values retain their supplied scale; cross-domain equating
is not established.

## Row order

Cluster rows are labelled C0-C7 (no psychological names) and follow
`metadata.json: cluster_order` = [3, 4, 0, 6, 7, 2, 5, 1], the descending
observed full-cohort mean total score. The same order is used in both
figures so rows align across the atlas and the response mosaic.

## Outstanding limitations

- The workbook codebook gives item wording but no verbal response anchors,
  so no verbal anchor labels (e.g. strongly agree) are shown. Scale
  direction is researcher-confirmed: 0 lowest, 4 highest.
- `self_perception_3` (mathematics-ability item) is codebook-listed but
  absent from the data; `MEAN_PERCPT` is omitted as an undocumented
  composite.
- Supplied IRT scale units/calibration are not established; no
  cross-domain equating is assumed.
- Domain memberships overlap and are not a partition of the 57 items.
- Questionnaire administration timing is not established here.

## Clean profile chart presentation

The current IRT and self-perception charts omit in-image methodological
footnotes for readability. IRT values are supplied domain-specific
estimates from the same assessment, not independent external validation;
cross-domain equating is not established. Display S4/S5 map to source
S5/S6. Self-perception means exclude blank cells question-by-question and
retain recorded zeros; 0 is lowest and 4 highest as confirmed by the
researcher. Exact per-cluster response counts are in
perception_question_means.csv. Questions are distinct, and connecting
lines are visual guides, not time trends. Full distributions remain
available in the archived mosaic and frozen counts.

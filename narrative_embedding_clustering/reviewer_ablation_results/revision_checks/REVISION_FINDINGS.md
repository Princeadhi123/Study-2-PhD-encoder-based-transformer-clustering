# Evidence for the major revision

**Archived diagnostic, superseded for the main revised analysis.** Use
`../corrected_evaluation/EVALUATION_REPORT.md` for the fold-local results.
Subsequent git-history replay resolved the numeric mismatch below: the old
0.470094 result used cached K=4 labels and reproduces exactly with archived
inputs; the current full-cohort baseline has K=5. The numerical results in
this older report remain fixed-cluster diagnostics, not the revised primary
evaluation.

Run date: 2 November 2026. These findings refer to the current local artifacts.
The original aggregate results have been preserved. This is an evidence report,
not a statement that the manuscript has already been revised.

## 1. Direct input exclusion passes; independent outcome validation does not

The numeric pipeline selects exactly eight features: item count, accuracy, mean
response time, response-time variance, response-time coefficient of variation,
longest correct streak, longest incorrect streak, and consecutive-correct rate.
No subject-score or theta columns enter that allowlist.

The audit reconstructs the saved features from item responses and checks that
injecting arbitrary target columns changes neither feature derivation, scaled
inputs, nor narratives. All checks passed. All 537 saved texts for each of the
three MiniLM strategies exactly match the current narrative generator.

However, the workbook is not an independent assessment:

- All 30,837 item responses match its `x1`–`x57` responses exactly.
- Summed item responses equal workbook `TOTAL` for all 541 students.
- Each of `S1, S2, S3, S5, S6` can be reconstructed exactly as a specified sum of
  those same responses for all 541 students. The reconstruction error is zero.
- The clustering cohort contains 537 students after the baseline's four exclusions.

`subject_item_reconstruction.csv` records the explicit item mapping and match
counts. The mappings were recovered empirically and verified exactly; confirm
their domain interpretation against the assessment codebook. They demonstrate
shared measurement inputs without relying on correlations.

The IRT estimation/calibration code is not present in the inspected pipeline.
Theta columns are excluded from inputs, but their measurement independence is
unverified. Confirm which responses and calibration sample produced them.

**Defensible interpretation:** these subject-score analyses describe concurrent,
same-assessment associations. They do not validate generalization to independent
academic outcomes. A column-exclusion count of zero must not be reported as
"0.0 data leakage" or statistical independence.

Files: `leakage_audit.json`, `subject_item_reconstruction.csv`,
`feature_target_correlations.csv`. Constant features have undefined correlations;
the correlation table is descriptive and is not a leakage test.

## 2. Historical predictive results need reconciliation

The historical file reports mean subject-wise pooled out-of-fold R²:

| Cluster representation | Historical saved value | Legacy protocol replay with current artifacts |
| --- | ---: | ---: |
| Strategy C + MiniLM | 0.472762553876287 | 0.472762553876287 |
| Numeric clusters | 0.470094295983802 | 0.390315168730003 |

The replay preserves the old merge order, five-fold stratification semantics,
random seed, and random forest settings. The old implementation passed quantile
bins through `groups`; `StratifiedKFold` ignores that parameter and actually
stratifies on the discrete target scores. Some score classes contain fewer than
five observations, producing warnings.

The narrative value reproduces to numerical precision; the numeric value does
not. Therefore changing the new fold protocol is not sufficient to explain the
discrepancy. The numeric labels in the current marks file and current student
cluster file agree exactly. The archived numeric result must be reconciled with
its original input artifacts and software environment before using the old
0.473-versus-0.470 claim. The existing summary does not contain the historical
out-of-fold predictions, so its exact paired p-value cannot be recovered from
those means alone. No subject names have been silently remapped.

Files: `legacy_protocol_current_artifacts.csv`, `legacy_replay_summary.json`.

## 3. New paired five-fold analysis

Protocol: 537 complete cases, sorted by student ID before splitting; common
shuffled five-fold KFold splits, seed 42; random forest with 100 trees, seed 42.
Identical folds are used for all subjects and conditions. Outcomes are excluded
from random-forest training for each held-out fold.

These are predictions **conditional on existing full-cohort clusters**. Narrative
thresholds, PCA and GMM were not refitted inside each fold. Consequently this
analysis is transductive and does not estimate generalization of the complete
pipeline to unseen students. Model/template selection uncertainty is also omitted.

Pooled out-of-fold R², averaged equally over the five source subject columns:

| Representation | Macro R² |
| --- | ---: |
| Narrative clusters | 0.466404558 |
| Numeric clusters | 0.385100649 |
| Eight raw numeric features | 0.568584956 |
| Narrative clusters + raw features | 0.569209147 |
| Numeric clusters + raw features | 0.567853712 |

Thus the cluster-only comparison must not be described as an improvement over
the raw-feature predictor.

For paired inference, first average the five subject R² scores **within each
fold**, then compare narrative versus numeric cluster membership:

| Fold | Narrative macro R² | Numeric macro R² | Difference |
| --- | ---: | ---: | ---: |
| 1 | 0.448548903 | 0.343401143 | 0.105147760 |
| 2 | 0.454139374 | 0.358589441 | 0.095549933 |
| 3 | 0.451737630 | 0.404599100 | 0.047138530 |
| 4 | 0.454841432 | 0.371961009 | 0.082880423 |
| 5 | 0.504083550 | 0.431475873 | 0.072607677 |

The mean paired fold difference is **0.080664864742614**:

- Ordinary paired t-test: two-sided **p = 0.00130100367727025**;
  95% CI **[0.0527977399425468, 0.108531989542681]**.
- Exact two-sided Wilcoxon signed-rank sign enumeration:
  **p = 0.0625**. With only five nonzero pairs, 0.0625 is the smallest attainable
  two-sided exact p-value.
- Approximate corrected t-test: two-sided **p = 0.00585480780359741**;
  95% CI **[0.0388641020096362, 0.122465627475592]**.

The correction uses
`SE = sqrt((1/5 + mean(n_test/n_train)) * sample_variance_of_fold_differences)`
and four degrees of freedom. The mean test/train ratio is 0.250001626280696.
This is a Nadeau–Bengio-style approximate correction for overlapping training
sets, not a guarantee of calibrated inference from a single five-fold run.
Ordinary paired t and signed-rank assumptions do not account for fold dependence.
Subject-specific tests in the CSV are exploratory and unadjusted.

These p-values describe the **new comparison**, not the historical 0.473/0.470
comparison. Differences between exact and parametric tests should be reported,
not resolved by selecting whichever yields the desired conclusion.

No non-inferiority or equivalence claim has been established. No acceptable-loss
margin was supplied. The utility supports an explicitly justified, exploratory
absolute-R² margin; a post-review analysis is not a preregistered equivalence
study. Do not choose a margin after seeing which value passes.

Files: `predictive_folds.csv`, `predictive_oof.csv`,
`predictive_validity_cv.csv`, `paired_fold_differences.csv`,
`paired_statistics.csv`, `predictive_summary.json`.
The individual-level OOF file omits student IDs but should remain local.

## 4. Narrative examples document a confounded comparison

The paper-to-code mapping is preserved:

| Paper strategy | Code template | Form | Numeric features |
| --- | --- | --- | ---: |
| A | C | Variable-value tokens | 8 |
| B | B | Categorical phrases | 6 |
| C | A | Full sentences | 8 |

Strategy B omits item count and response-time coefficient of variation.
Strategy A also uses different continuous-value precision and lacks qualitative
categories. The existing comparison therefore does not isolate sentence syntax.

`narrative_examples.md` and `narrative_examples.csv` contain exact saved strings
for three students selected deterministically near the 90th, 50th and 10th
accuracy percentiles. They use example aliases and observed-accuracy descriptions,
without psychological labels.

For an actual syntax ablation, hold fields, numeric precision, categories and
field order constant between phrase and sentence versions. Test category
addition separately. No embeddings or performance results for such a new
controlled experiment were generated by this extraction utility.

## 5. The "3.7x cohesion" claim also needs correction

The saved comparison table contains silhouette values 0.488 and 0.1312, whose
ratio is approximately 3.72. However, the current implementation computes the
narrative silhouette with **cosine distance on raw embeddings** in
`04_compare_with_gmm_bic.py`, whereas
`final result/build_final_comparison.py::numeric_row` computes the numeric value
with **Euclidean distance on standardized numeric features**, then places it in
a column named `Silhouette (Cosine)`.

This mixes distances and representation spaces. It does not establish "3.7x
better geometric cohesion," nor does it compensate for the outcome-independence
limitations. Report the individual metrics with their spaces/distances and use
a deliberately matched evaluation before making a comparative claim.

## Reproduction and checks

From the repository root:

```text
python narrative_embedding_clustering/revision_checks.py
```

Dependencies are documented in the root README. This run used the installed
Python 3.13.9 interpreter with NumPy 2.2.1, pandas 2.2.3, SciPy 1.15.2,
scikit-learn 1.6.1 and openpyxl 3.1.5. The repository's existing `.venv` does
not contain pandas; use a provisioned interpreter.

The audit assertions passed. Saved OOF predictions were checked for unique
student/subject/condition keys, common fold assignments and outcome consistency.
All saved pooled and fold R² values were independently recomputed from those
predictions and matched. `manifest.json` records local source/input hashes and
software versions; it is not an historical provenance record for pre-existing
embeddings or cluster artifacts.

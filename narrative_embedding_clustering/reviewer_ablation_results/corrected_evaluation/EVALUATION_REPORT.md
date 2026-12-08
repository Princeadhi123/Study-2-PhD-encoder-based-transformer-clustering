# Corrected evaluation: results and interpretation

Completed 2 November 2026. This report supersedes the earlier fixed-cluster
diagnostic in `../revision_checks/REVISION_FINDINGS.md` for the main revised
prediction analysis. No claim is made that the original manuscript has already
been edited.

Run signature:
`fb31fc6ef8f72c862dc58e52912522bfbd9d085a90d228bb580af86ecb7141e9`.
All results below read the completed, frozen CSV/JSON outputs from this run.

## What was fixed

1. **Stale numeric labels.** The old prediction function read labels cached in
   `marks_with_clusters.csv`. At archived commit `d6b2d86`, these had K=4 even
   though the canonical numeric label file already had K=5. Replaying the
   archived inputs reproduces the old numeric mean R^2=0.470094295983802.
   Replaying the same prediction procedure with current K=5 labels gives
   0.390315168730003. This explains the old mismatch; it was not bar arithmetic.
2. **Fold-local fitting.** The revised primary evaluation does not read either
   old numeric or old narrative cluster labels. It refits category references,
   scaling, PCA, GMM selection and outcome prediction within each training fold.
   Held-out students are assigned by the fitted training GMM.
3. **Incorrect stratification.** The old `groups=y_binned` argument did not
   stratify StratifiedKFold on the bins. The revised protocol uses explicit,
   common KFold splits, identical for all subjects and representations.
4. **Controlled representation inputs.** New matched controls retain all eight
   fields, their numeric precision and order. They are not silent replacements
   for the old A/B/C templates.
5. **Misleading evaluation language.** Revised plots say held-out-student,
   same-assessment prediction, not independent external validation.
6. **Mixed silhouette metrics.** The native comparison code now computes actual
   numeric cosine silhouette (0.1697 rounded, rather than the Euclidean 0.1312)
   and names the representation space. The revised geometry figure evaluates
   every partition in both shared views; no cross-space ratio is asserted.
7. **Reproducible plotting.** The default figure entrypoints use completed,
   frozen corrected results. The old Figure 10 is archived, not deleted.

## Protocol

- N=537 students; source outcomes S1, S2, S3, S5 and S6. No revised-run attrition.
- Five shuffled KFold splits, seed 42, shared across all conditions/subjects.
- Features are derived per student. No score/theta columns are passed to the
  fold-design function. The direct-input audit and target-injection checks pass.
- Training-only thresholds/reference values; accuracy cutoffs fixed at
  0.60/0.85, other category cutoffs at training 33rd/67th percentiles.
- Fixed, offline all-MiniLM-L6-v2 snapshot recorded in `manifest.json`.
  No fine-tuning; no silent truncation beyond its 256-token limit.
- Training-only numeric standardization and text PCA8 with full SVD.
- Training AICc selects GMM K=2..10 and full/diag/tied/spherical covariance,
  20 initializations, seed 42. Invalid-AICc/nonconverged fits are not selected.
- Training-only random forest: 100 trees, seed 42. Test targets are used only
  for final held-out scoring.
- Checkpoints retain each fold's row indices, thresholds/scaler parameters,
  selection grids, text hashes, token lengths and individual OOF predictions.

The numeric branch selected K=5 in fold 1 and K=4 in folds 2-5. Full-sentence
embeddings selected K=10/tied covariance in all five folds. Matched tokens
selected K=6,5,5,5,7; matched phrases K=6,10,10,10,6. Thus these are
pipeline-level comparisons under a common selection policy, not fixed-K or
fixed-covariance causal contrasts. Selection at the upper grid boundary
does not establish that ten is the globally optimal number of clusters.

Eight input fields include constant item count. Do not describe them as eight
independently varying dimensions. The original full-cohort eight-cluster
narrative example is a descriptive partition, not a validated stable taxonomy.

## Main predictive results

Each subject's R^2 uses all its pooled out-of-fold predictions. The table averages
those five R^2 values equally; it is not the mean of five within-fold R^2 values.

| Representation | Pooled OOF macro R^2 |
| --- | ---: |
| Full sentences / Strategy C cluster membership | 0.450736950 |
| Numeric cluster membership | 0.338909224 |
| Eight raw numeric features | 0.568351672 |
| Narrative cluster membership + raw features | 0.567962303 |
| Numeric cluster membership + raw features | 0.566283873 |
| Information-matched categorical phrases | 0.403826503 |
| Information-matched numeric tokens | -0.008611548 |

The numeric-token control is **text embedded by MiniLM**, not the raw numeric
predictor. Its negative R^2 must not be described as evidence that the underlying
behavioral variables are uninformative; the raw-feature predictor performs best.

## Paired uncertainty

Subjects are averaged within each fold before comparing representations; the
analysis does not treat 25 subject-fold observations as independent replicates.
Positive differences favor the left-hand representation.

| Comparison | Mean fold R^2 difference | Approx. corrected 95% CI | Corrected t p | Exact signed-rank p |
| --- | ---: | --- | ---: | ---: |
| Narrative clusters - numeric clusters | 0.110370 | [0.012657, 0.208083] | 0.034980 | 0.0625 |
| Sentences - matched categorical phrases | 0.046177 | [-0.044370, 0.136723] | 0.229736 | 0.1250 |
| Matched categorical phrases - matched tokens | 0.414614 | [0.350237, 0.478990] | 0.000057482 | 0.0625 |
| Narrative + raw - raw | -0.000178 | [-0.005543, 0.005187] | 0.931038 | 0.8125 |
| Numeric + raw - raw | -0.002190 | [-0.007989, 0.003609] | 0.353577 | 0.3125 |

For the primary comparison, the ordinary paired t-test gives p=0.009279973 and
95% CI [0.045228, 0.175512]. Its assumptions do not account for overlapping
training sets. The approximate correction uses
`SE=sqrt((1/5+mean(n_test/n_train))*sample_variance(differences))`
with four degrees of freedom. The correction is not guaranteed to calibrate
inference from a single five-fold run. Report both approaches and the exact
signed-rank result, rather than selecting the favorable test.

Five nonzero pairs cannot yield an exact two-sided signed-rank p-value below
0.0625. All secondary comparisons and subject-specific tests are exploratory
and unadjusted for multiplicity. Model-family choice also followed earlier
cohort exploration, so this is not an independent replication.

No equivalence or non-inferiority margin was supplied; neither is established.
The near-zero incremental estimate for narrative+raw is not proof of equivalence.

## Defensible conclusions

- The sentence-based pipeline retains more same-assessment score information
  than this AICc-selected numeric-cluster pipeline in the observed folds.
  It also selects more clusters, so representation and granularity differ jointly.
- Sentences have a higher point estimate than matched phrases, but the corrected
  interval includes zero. There is no clear evidence of a sentence-specific gain.
- Adding categorical descriptors substantially changes this encoder's behavior
  relative to the matched numeric-token text. This is specific to the tested
  templates, encoder and selection procedure.
- Raw features outperform either cluster-only summary; narrative cluster
  membership adds essentially no predictive gain to raw features here.
- The geometry depends on the evaluation space. Numeric clusters look more
  cohesive in the numeric view, while sentence clusters look more cohesive in
  the sentence-PCA view. This does not demonstrate universal geometric superiority.
- Subject outcomes reuse the input assessment responses. They are concurrent
  criteria, not independent external academic outcomes. IRT provenance remains
  unverified, and psychological/intervention validity is not established.

## Figure set

- `figures/fig10_predictive_validity`: main subject-wise/pooled OOF results.
- `figures/fig12_information_matched_ablation`: matched representation controls.
- `figures/fig13_shared_geometry`: all partitions in both shared spaces.
- `figures/fig14_paired_differences`: fold deltas and approximate corrected CIs.

PNG, PDF and SVG copies are available; SVG is editable vector artwork.
The updated PNGs are also published to the established `../figures/` directory.
Only this corrected set is a candidate for the revised claims. Old composite,
ratio and "external validity" figures remain archival/unrevalidated.

## Verification

All 18,795 OOF prediction records were checked for unique keys and correct
source outcomes/fold assignments. All 35 pooled R^2 values and 175 within-fold
R^2 values were independently recomputed from frozen predictions. All 30
paired-inference rows were checked against independent t calculations and
SciPy's exhaustive sign-permutation signed-rank implementation. Training-only
scaler means, category cutoffs, selected minimum AICc and token limits were
checked against each fold checkpoint. All checks passed.

See `MANUSCRIPT_REVISION_NOTES.md` for replacement passages and outstanding
author actions, and `REBUTTAL_DRAFT.md` / `REBUTTAL_DRAFT.tex` for the response.

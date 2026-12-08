# Study 2 – Narrative Embeddings and Student Knowledge Trajectories

This repository centres on a transformer-based sentence-embedding narrative pipeline built on top of a numeric clustering baseline. It uses encoder-only sentence-transformer models (e.g. `all-mpnet-base-v2`, `all-MiniLM-L6-v2`) to embed per-student narratives; these are not full generative Large Language Models (LLMs), but specialised embedding models. It contains code to:

- Derive per-student behavioural features from item-level response data.
- Run multiple clustering algorithms over these features (GMM, KMeans, etc.).
- Build per-student narratives from numeric features (Templates A/B/C) and embed them with encoder-only transformers.
- Cluster narrative embeddings with GMM (using **AICc** for model selection) and compare narrative clusters to numeric GMM clusters.
- Link both numeric and narrative cluster memberships to subject-wise marks and visualise subject profiles by cluster (z-mean heatmaps).

The analysis is therefore organised in two layers:

- **Narrative-embedding pipeline (main)**: `narrative_embedding_clustering/` (scripts `01_build_narratives.py`–`07_plot_metrics.py`).
- **Numeric baseline pipeline**: `cluster_knowledge_trajectories.py` and `subjectwise_by_cluster.py`.

**Data availability:** A fresh clone does not include the student datasets or the generated baseline artifacts. Obtain the data through the study's approved access process and place it in `data/` locally. Do not commit student-level data, including derived features, labels, narratives, embeddings, predictions, or fold checkpoints. The revised aggregate figure inputs are kept separately from those local files.

---

## 1. Repository structure

At the top level of `Study-2` you will typically have:

- **`narrative_embedding_clustering/`**  
  Main subproject. Builds per-student narratives from numeric features, computes transformer embeddings, runs narrative GMM clustering (AICc), compares narrative vs numeric clusters (generating subject-wise heatmaps), and generates cross-template metrics and ANOVA plots.

- **`cluster_knowledge_trajectories.py`**  
  Numeric baseline pipeline. Reads an itemwise CSV, computes per-student features, runs clustering, evaluates models (focusing on **AICc** for GMM), and writes diagnostics + figures that feed into the narrative pipeline.

- **`subjectwise_by_cluster.py`**  
  Post-hoc numeric analysis. Merges student cluster labels with an Excel file of subject-wise marks and produces cluster-by-subject profiles; also feeds marks into Template C narratives and narrative ANOVA.

- **`compare_models_final.py`**  
  Aggregates metrics from various template/model combinations to identify the best overall performing model based on a composite score of internal validity, external agreement (ARI), and predictive power (ANOVA).

- **`data/`**  
  - `DigiArvi_25_itemwise.csv` – default input for `cluster_knowledge_trajectories.py` (item-level responses).  
  - `EQTd_DAi_25_cleaned 3_1 for Prince.xlsx` – default input for `subjectwise_by_cluster.py` (subject marks).

- **`diagnostics/`** *(created by the numeric baseline + subjectwise scripts; reused by the narrative pipeline)*  
  - `cluster input features/` – derived per-student features and merged marks+clusters.  
  - `student cluster labels/` – cluster labels per student for each clustering method.  
  - `model results/` – numeric diagnostics for clustering model sweeps (e.g. silhouette vs K, GMM AICc grid).  
  - `cluster validity/` – internal and external cluster validity metrics.

- **`figures/`** *(created by the numeric baseline + subjectwise scripts; reused by the narrative pipeline)*  
  Subfolders for each algorithm and analysis, for example:  
  - `gmm/AIC/` (containing AICc plots)  
  - `subjectwise by cluster/`

- **`.gitignore`** – Git ignore rules.
- **`README.md`** – this file.

---

## 2. Dependencies

Tested with **Python 3.10+**.

Core Python packages:

- `numpy`
- `pandas`
- `scipy`
- `scikit-learn`
- `matplotlib`
- `seaborn`
- `umap-learn` *(optional, used only if installed for UMAP plots)*
- `openpyxl` *(or another Excel engine; used by `pandas.read_excel`)*
- `sentence-transformers` *(for narrative text embeddings such as all-mpnet-base-v2 and all-MiniLM-L6-v2)*

### 2.1. Install with `pip`

From the `Study-2` directory, create an environment and install dependencies, for example:

```bash
python -m venv .venv
.venv\Scripts\activate  # on Windows

pip install numpy pandas scipy scikit-learn matplotlib seaborn umap-learn openpyxl sentence-transformers
```

---

## 3. Input data formats

### 3.1. Itemwise response file (`DigiArvi_25_itemwise.csv`)

The clustering pipeline expects a **long-format** CSV with at least:

- **`IDCode`** – student identifier.
- **`orig_order`** – original item order *within each student*. Used for streak/consecutive features.
- **`response`** – binary correctness indicator (0/1).
- **`response_time_sec`** – response time in **seconds**.

Optional columns:
- **`sex`** – used for external validity checks.

### 3.2. Subject-wise marks file (`EQTd_DAi_25_cleaned 3_1 for Prince.xlsx`)

`subjectwise_by_cluster.py` expects an Excel file with:
- A student ID column (auto-detected).
- One or more subject columns (e.g. `s1`, `s2`...).
- Optionally a total/overall column.

---

## 4. Running the clustering pipeline

### 4.1. Default run (using local data)

From the `Study-2` directory:

```bash
python cluster_knowledge_trajectories.py
```

It will:
1. Compute per-student features (accuracy, response times, streaks, etc.).
2. Standardise features.
3. Run clustering: KMeans, Agglomerative, Birch, GMM (with **AICc** selection), DBSCAN.
4. Compute internal/external validity metrics.
5. Generate figures (PCA, silhouettes, heatmaps).

### 4.2. Custom input path

```bash
python cluster_knowledge_trajectories.py path\to\your_itemwise.csv
```

---

## 5. Outputs from `cluster_knowledge_trajectories.py`

### 5.1. Derived features and cluster labels

Under `diagnostics/`:
- **`student cluster labels/student_clusters.csv`**:
  - **`gmm_aicc_best_label`** (Corrected AIC, the primary selected model for small samples)
  - `kmeans_label`, etc.

### 5.2. Model sweeps and diagnostics

- **`gmm_bic_aic.csv`**: Contains BIC, AIC, and AICc values for all K and covariance types.

### 5.3. Figures

- **GMM AICc**: The pipeline generates specific plots for the AICc-selected model, including PCA scatter plots.
- **Cluster profiles**: `gmm/AIC/gmm_aic_feature_zmean_by_cluster.png` (representing the AICc model).

---

## 6. Subject-wise analysis by cluster

After running the numeric clustering, link to subject marks:

```bash
python subjectwise_by_cluster.py
```

Outputs in `figures/subjectwise by cluster/`:
- **`subject_zmean_by_cluster.png`**: Heatmap of z-standardised subject scores by cluster (uses **`gmm_aicc_best_label`**).
- **`subject_radar_all_clusters.png`**: Radar plot comparing subject profiles.

---

## 7. Narrative-embedding clustering (`narrative_embedding_clustering/`)

### 7.1. Aim

Use encoder-only transformer models to embed per-student narratives, cluster them with GMM (selecting via **AICc**), and compare these narrative clusters to the numeric GMM baselines and subject marks.

### 7.2. Scripts

- **`01_build_narratives.py`**  
  Builds text narratives (Template A/B/C) from derived features.

- **`02_compute_embeddings.py`**  
  Encodes narratives into dense embeddings.

- **`03_cluster_embeddings.py`**  
  Fits GMMs over a range of K. Computes BIC, AIC, and **AICc**. Selects the best models (focusing on AICc) and saves labels to `narrative_clusters.csv`.

- **`04_compare_with_gmm_bic.py`**  
  The core comparison script (despite the name, it handles AICc comparisons).
  - Merges narrative clusters with numeric clusters (`gmm_aicc_best_label`).
  - Computes ARI (Adjusted Rand Index) between narrative and numeric clusters.
  - **Generates Subject-wise Z-Mean Heatmap**: Automatically produces `subject_zmean_by_narrative_cluster.png`, showing how narrative clusters map to actual subject performance (standardised).
  - Runs ANOVAs and saves effect sizes.

- **`05_visualize_embeddings.py`**  
  Produces PCA plots of the embeddings, coloured by cluster.

- **`06_run_all_models.py`**  
  Batch driver to run the full pipeline (01–05) for all templates (`A`, `B`, `C`) and models (`all-mpnet-base-v2`, `all-MiniLM-L6-v2`).

- **`07_plot_metrics.py`**  
  Aggregates metrics across all runs to visualise performance comparisons (ARI, Silhouette, ANOVA Eta-squared).

### 7.3. Running the narrative pipeline

```bash
cd narrative_embedding_clustering

# Run everything for all templates and models
python 06_run_all_models.py

# Or run step-by-step for a specific configuration
python 01_build_narratives.py
python 02_compute_embeddings.py
python 03_cluster_embeddings.py
python 04_compare_with_gmm_bic.py
python 05_visualize_embeddings.py
```

Outputs location: `narrative_embedding_clustering/outputs/template_<T>/<embedding_id>/`.
- **Figures**: `figures/subject_zmean_by_narrative_cluster.png` (Subject Heatmap), PCA plots.
- **Metrics**: `gmm_vs_narrative_metrics.csv` (contains AICc overlap and ARI).

---

## 8. Final Model Comparison

**`compare_models_final.py`** (in the root) can be run to read all the generated metrics from the narrative outputs and rank the models/templates.

```bash
python compare_models_final.py
```

This helps identify which template and embedding model combination yields the best balance of internal structure, agreement with numeric baselines (AICc), and predictive power for subject grades.

## Major-revision evidence checks

Run `python narrative_embedding_clustering/revision_checks.py` with the dependencies listed above. The script writes separate outputs under `narrative_embedding_clustering/reviewer_ablation_results/revision_checks/` and preserves the historical aggregate files. Use `--section audit`, `--section predictive`, or `--section examples` to run one component. Use `--section legacy` to replay the old split semantics with current artifacts; this diagnoses historical result mismatches without relabeling subjects.

- `leakage_audit.json` checks the eight-feature allowlist, reconstructs features from item responses, and tests target-column injection invariance. `subject_item_reconstruction.csv` checks whether subject outcomes reuse those responses. Direct column exclusion is not proof of independent measurement; correlations are descriptive only.
- `predictive_folds.csv`, `predictive_oof.csv`, and `paired_fold_differences.csv` retain paired five-fold results and errors. `paired_statistics.csv` reports ordinary paired t, exact signed-rank, and approximate corrected t inference. Common shuffled KFold splits differ from the legacy implementation. Predictions are conditional on existing full-cohort clusters; they do not validate an inductive clustering pipeline. OOF rows omit student identifiers but still contain individual-level assessment data and should stay local.
- `narrative_examples.md` contains three exact saved examples and a feature-content comparison. Paper strategies A/B/C map to code templates C/B/A. The current strategies differ in feature coverage, precision, categories, and syntax, so the examples do not prove a syntax-only ablation.
- `predictive_summary.json` records protocol limitations and separates pooled out-of-fold R2 from mean fold R2. `manifest.json` records input/source hashes and software versions.
- `legacy_replay_summary.json` compares the historical aggregate results with that replay; it does not recover missing historical predictions.

No equivalence or non-inferiority margin is assumed. An optional exploratory analysis requires both `--ni-margin VALUE` (an absolute R2 margin) and `--margin-rationale TEXT`. Justify the acceptable loss educationally before interpreting a test; selecting a margin to obtain a favorable result is not valid. Non-significance alone does not demonstrate equivalence. Current source subject labels are preserved; historical labels are not silently remapped.

## Corrected fold-local evaluation (main revised analysis)

The main revised analysis is `narrative_embedding_clustering/corrected_evaluation.py`. It predicts same-assessment subject scores (S1, S2, S3, S5, S6) for held-out students: all narrative thresholds, standardization, PCA (8 components) and GMM AICc selection (K 2-10, all four covariance types, 20 initializations) are fitted within each training fold, and the pretrained MiniLM encoder is loaded from the local HuggingFace snapshot fully offline (`HF_HUB_OFFLINE=1`). Cluster K is chosen per fold and therefore varies across folds.

Run it with the dependencies listed above:

```
python narrative_embedding_clustering/corrected_evaluation.py
```

Options: `--model-path PATH` selects a different local encoder snapshot (no network is ever used); `--output-dir DIR` is required when source/configuration changes, because each run directory is pinned by `run_signature.json` (input/config/software hashes). Completed folds are immutable checkpoints under `<output>/folds/`; rerunning reuses only checkpoints whose signature and test rows match, and aborts on mismatch rather than mixing runs.

`python narrative_embedding_clustering/reviewer_ablation.py` now runs only this corrected evaluation by default; the old descriptive analyses are preserved under `--legacy-descriptive` with a warning that they are archived/unrevalidated and not independent external validation. The earlier `revision_checks.py` paired prediction conditional on existing full-cohort clusters is retained as a diagnostic, not the main revised analysis.

Historical reconciliation: the archived 0.470 numeric-cluster figure used stale K=4 labels cached in `marks_with_clusters.csv`; under the legacy protocol with the current K=5 numeric baseline the value is 0.390315. Old aggregate result files are preserved (not overwritten); see `legacy_reconciliation` in `evaluation_summary.json`.

Render the four corrected figures from the frozen results without fitting anything:

```
python narrative_embedding_clustering/plot_corrected_evaluation.py
python narrative_embedding_clustering/generate_rebuttal_figures.py   # same corrected set by default
```

Both write PNG (300 dpi), PDF and SVG under `reviewer_ablation_results/corrected_evaluation/figures/` and publish PNGs to `reviewer_ablation_results/figures/` (the previous fig10 is archived once as `fig10_predictive_validity_legacy_K4.png`). `plot_corrected_evaluation.py` accepts `--results-dir`/`--figures-dir` for fixture testing, refuses missing/incomplete/mismatched run markers, and does no statistical recomputation. `generate_rebuttal_figures.py --legacy-descriptive` renders the archived descriptive figures with a warning. Subject outcomes reuse the same assessment responses as the features, so results are same-assessment associations, not independent external outcomes; information-matched controls (matched tokens/phrases) hold all eight fields, numeric precision and order constant but still differ in grammatical words, length and tokenization, so no isolated syntax effect is claimed. Nothing here asserts that the manuscript text has already been updated.

Figure asset notice: only the corrected `fig10_predictive_validity`, `fig12_information_matched_ablation`, `fig13_shared_geometry` and `fig14_paired_differences` rendered from the frozen `corrected_evaluation` outputs are revised publication candidates. The earlier `fig1`-`fig9` composites and any cross-space ratio views, the theta/external-validity figures, and the legacy `fig10` (preserved as `fig10_predictive_validity_legacy_K4.png`) are archived descriptive analyses — unrevalidated and not substantiation for the revised claims; the old comparison source has been corrected separately and the archived heatmaps must not be cited as updated evidence.

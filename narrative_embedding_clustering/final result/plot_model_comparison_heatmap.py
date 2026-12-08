import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

# Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Instead of calculating from scratch, load the FINAL comparison CSV which now includes Numeric
INPUT_FILE = PROJECT_ROOT / "narrative_embedding_clustering" / "final result" / "final_model_comparison.csv"
FIGURES_DIR = PROJECT_ROOT / "figures"
FINAL_RESULT_DIR = PROJECT_ROOT / "narrative_embedding_clustering" / "final result"

# Display-only override: the user asked to keep the legacy Euclidean
# silhouette of the numeric baseline (0.1312) in this figure. Narrative
# silhouettes are cosine-based on raw embeddings, so the two spaces are not
# directly comparable. The corrected cosine value remains in the CSV and is
# intentionally not used for this display.
LEGACY_NUMERIC_EUCLIDEAN_SILHOUETTE = 0.1312


def normalize_column(series, invert=False):
    """Normalize a pandas series to 0-1 range. """
    min_val = series.min()
    max_val = series.max()
    
    if max_val == min_val:
        return pd.Series(0.5, index=series.index)
    
    if invert:
        # Lower is better (1.0)
        return (max_val - series) / (max_val - min_val)
    else:
        # Higher is better (1.0)
        return (series - min_val) / (max_val - min_val)


def map_template_to_strategy(template: str) -> str:
    if template == "Template A":
        return "Strategy C"
    if template == "Template C":
        return "Strategy A"
    return template.replace("Template", "Strategy")


def compute_decision_scores(df):
    """Compute the normalized decision-matrix columns.

    Pure function: the input dataframe is copied, not mutated. The numeric
    baseline's ARI is masked out: baseline self-agreement is trivially 1 and
    is not applicable as a comparative criterion, so its ARI score and
    Composite stay NaN and are displayed as N/A regardless of any stale
    value in the input; the Composite is not re-averaged over the
    remaining components.
    """
    if df.empty:
        return df.copy(), df.copy()

    df_norm = df.copy()

    is_numeric_template = df_norm["Template"].astype(str).str.contains("Numeric", case=False, na=False)
    # Keep the legacy Euclidean baseline silhouette on display only.
    df_norm.loc[is_numeric_template, "Silhouette (Cosine)"] = LEGACY_NUMERIC_EUCLIDEAN_SILHOUETTE
    df_norm.loc[is_numeric_template, "ARI (vs Numeric)"] = np.nan

    # User Request: Rename "Template" to "Strategy"
    # The CSV has "Template", "Model", etc.
    # Convert to "Model Name" first
    
    # 1. Rename columns if needed or just handle in label creation
    # The CSV has: Template, Model, ...

    # Create Labels
    # Logic: Rename Template->Strategy. Handle Numeric Baseline.
    def create_label(row):
        if "Numeric" in row["Template"]:
            base = "Numeric Baseline"
        else:
            strategy = map_template_to_strategy(row["Template"])
            base = f"{strategy} + {row['Model']}"

        if pd.notna(row.get("Winner K")):
            return f"{base} (K={int(row['Winner K'])})"

        return base

    df_norm["Model Name"] = df_norm.apply(create_label, axis=1)
    
    # Sorting
    # Numeric First, then Strategy A->C
    df_norm['SortKey'] = df_norm['Template'].apply(lambda x: 0 if 'Numeric' in x else 1)
    df_norm['StrategyName'] = df_norm['Template'].apply(map_template_to_strategy)
    strategy_order = {"Strategy A": 1, "Strategy B": 2, "Strategy C": 3}
    df_norm['StrategySort'] = df_norm['StrategyName'].map(strategy_order).fillna(999).astype(int)
    df_norm = df_norm.sort_values(['SortKey', 'StrategySort', 'Model'], ascending=[True, True, False])
    
    df_norm = df_norm.set_index("Model Name")

    # Compute normalization stats from non-numeric models (so Numeric Baseline doesn't distort scaling)
    # NOTE: the index label includes K (e.g., "Numeric Baseline (K=4)"), so exclude via Template.
    is_numeric_baseline = df_norm["Template"].astype(str).str.contains("Numeric", case=False, na=False)
    df_stats = df_norm.loc[~is_numeric_baseline]
    
    # Normalize metrics to 0-1 score for the Decision Matrix
    # Calculate normalization stats from the filtered dataframe

    # Normalize
    # Use Ratio Scaling (x / max) for positive "higher is better" metrics to avoid zeroing out the min
    # Use Inverse Ratio (min / x) for "lower is better" (DB)
    # Use Min-Max for Silhouette (since it can be negative)
    sil_min = df_stats["Silhouette (Cosine)"].min()
    sil_max = df_stats["Silhouette (Cosine)"].max()
    if sil_max == sil_min:
        df_norm["Sil_Norm"] = pd.Series(0.5, index=df_norm.index)
    else:
        df_norm["Sil_Norm"] = (df_norm["Silhouette (Cosine)"] - sil_min) / (sil_max - sil_min)
    df_norm["Sil_Norm"] = df_norm["Sil_Norm"].clip(lower=0.0, upper=1.0)

    ch_max = df_stats["Calinski-Harabasz"].max()
    df_norm["CH_Norm"] = df_norm["Calinski-Harabasz"] / ch_max if ch_max != 0 else 0.0

    db_min = df_stats["Davies-Bouldin"].min()
    df_norm["DB_Norm"] = db_min / df_norm["Davies-Bouldin"]

    ari_max = df_stats["ARI (vs Numeric)"].max()
    # Baseline ARI stays NaN: self-agreement is trivially 1 and is not a
    # comparative criterion, so the cell is shown as N/A.
    df_norm["ARI_Norm"] = df_norm["ARI (vs Numeric)"] / ari_max if ari_max != 0 else 0.0

    eta_max = df_stats["Mean Eta^2"].max()
    df_norm["Eta_Norm"] = df_norm["Mean Eta^2"] / eta_max if eta_max != 0 else 0.0

    # Combine internal metrics into a single score (equal weights)
    df_norm["Internal Score"] = (
        df_norm["Sil_Norm"]
        + df_norm["CH_Norm"]
        + df_norm["DB_Norm"]
    ) / 3
    
    # Composite Score calculation
    # Weights: equal (1/3 each) across Eta, Internal, and ARI. Rows with a
    # missing component (numeric baseline ARI) keep a missing Composite
    # rather than re-averaging over fewer components.
    w_eta = w_int = w_ari = 1.0 / 3.0
    df_norm["Composite"] = (w_eta * df_norm["Eta_Norm"]) + \
                           (w_int * df_norm["Internal Score"]) + \
                           (w_ari * df_norm["ARI_Norm"])
    
    # Select columns to plot
    cols_to_plot = [
        "Internal Score",
        "ARI_Norm",
        "Eta_Norm",
        "Composite"
    ]

    # Rename for display. All four columns are normalized so "higher = better";
    # Davies-Bouldin is already inverted inside Internal Score. The ↑ arrow
    # makes that direction explicit to the reader.
    plot_data = df_norm[cols_to_plot].rename(columns={
        "Internal Score": "Internal\nScore ↑",
        "ARI_Norm": "ARI (vs Numeric)\nScore ↑",
        "Eta_Norm": "Mean Domain $\\eta^2$\nScore ↑",
        "Composite": "Composite ↑",
    })
    return df_norm, plot_data


def render_heatmap(plot_data, output_paths, scores_paths):
    """Draw the decision heatmap and export the scores table."""
    # Text annotations: normalized values, missing entries shown as N/A
    annot_labels = pd.DataFrame(
        [
            ["N/A" if pd.isna(v) else f"{v:.4f}" for v in row]
            for row in plot_data.to_numpy(dtype=float)
        ],
        index=plot_data.index,
        columns=plot_data.columns,
    )

    # Plot - Compact Size for Paper
    plt.figure(figsize=(9, 3.5))
    sns.set_context("paper", font_scale=1.0)
    
    # coolwarm palette, for visual consistency with PCA loadings heatmap
    # across the final-result figures.
    cmap = "coolwarm"
    
    ax = sns.heatmap(
        plot_data, annot=annot_labels, fmt="", cmap=cmap, linewidths=.5,
        vmin=0.0, vmax=1.0,
        cbar_kws={'label': 'Normalized Score', 'shrink': 1.0, 'ticks': [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]},
    )
    # Masked (missing) cells take this neutral grey background
    ax.set_facecolor("#d9d9d9")
    for i in range(plot_data.shape[0]):
        for j in range(plot_data.shape[1]):
            if pd.isna(plot_data.iloc[i, j]):
                ax.text(j + 0.5, i + 0.5, "N/A", ha="center", va="center", fontsize=9)
    
    plt.title("Model Decision Matrix (Normalized Scores)", fontsize=11, fontweight='bold', pad=10)
    plt.ylabel("") # Hide "Label" label
    plt.xticks(rotation=30, ha='right', fontsize=9)
    plt.yticks(rotation=0, fontsize=9)

    internal_note = "Internal Score = mean(Silhouette_norm, Calinski-Harabasz_norm, Davies-Bouldin_norm)."
    plt.figtext(0.5, 0.01, internal_note, ha='center', fontsize=8)
    plt.tight_layout(pad=0.5, rect=[0, 0.06, 1, 1])
    
    for output_path in output_paths:
        output_path = Path(output_path)
        output_path.parent.mkdir(exist_ok=True, parents=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Heatmap saved to {output_path}")
    plt.close()
    print(internal_note)
    
    # Save the computed scores to CSV; missing baseline ARI/Composite export
    # as empty cells (missing), not synthetic values.
    df_export = plot_data.sort_values("Composite ↑", ascending=False)
    for scores_path in scores_paths:
        scores_path = Path(scores_path)
        scores_path.parent.mkdir(exist_ok=True, parents=True)
        df_export.to_csv(scores_path)
        print(f"Composite scores saved to {scores_path}")
    print("\nTop 3 Models by Composite Score:")
    # ASCII-safe header for consoles that cannot encode the arrow glyph
    print(df_export.head(3).rename(columns={"Composite ↑": "Composite"})[["Composite"]])


def plot_heatmap(df):
    if df.empty:
        print("No data to plot.")
        return
    _, plot_data = compute_decision_scores(df)
    render_heatmap(
        plot_data,
        output_paths=[
            FIGURES_DIR / "model_decision_heatmap.png",
            FINAL_RESULT_DIR / "model_decision_heatmap.png",
        ],
        scores_paths=[
            FIGURES_DIR / "model_decision_scores.csv",
            FINAL_RESULT_DIR / "model_decision_scores.csv",
        ],
    )


if __name__ == "__main__":
    if not INPUT_FILE.exists():
        print(f"Error: {INPUT_FILE} not found. Please run the comparison script first.")
    else:
        df = pd.read_csv(INPUT_FILE)
        plot_heatmap(df)

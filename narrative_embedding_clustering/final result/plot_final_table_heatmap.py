import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

# Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = PROJECT_ROOT / "narrative_embedding_clustering" / "final result" / "final_model_comparison.csv"
OUTPUT_FILE = PROJECT_ROOT / "narrative_embedding_clustering" / "final result" / "final_model_comparison_heatmap.png"

# Display-only override: the user asked to keep the legacy Euclidean
# silhouette of the numeric baseline (0.1312) on this figure. Narrative
# silhouettes are cosine-based on raw embeddings, so the two spaces are not
# directly comparable. The corrected cosine value remains in the CSV and is
# intentionally not used for this display.
LEGACY_NUMERIC_EUCLIDEAN_SILHOUETTE = 0.1312


def normalize_column(series, invert=False):
    """Normalize a pandas series to 0-1 range. 
    If invert is True, lower values get higher scores (closer to 1)."""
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


def prepare_heatmap_data(df):
    """Build the raw-annotation and normalized-color frames for the heatmap.

    Pure function: the input dataframe is copied, not mutated. The numeric
    baseline keeps its legacy Euclidean silhouette on display only. Its ARI
    is masked out: baseline self-agreement is trivially 1 and is not
    applicable as a comparative criterion, so the cell stays missing/N/A
    regardless of any stale value in the input.
    """
    df = df.copy()

    is_numeric_template = df["Template"].astype(str).str.contains("Numeric", case=False, na=False)
    df.loc[is_numeric_template, "Silhouette (Cosine)"] = LEGACY_NUMERIC_EUCLIDEAN_SILHOUETTE
    df.loc[is_numeric_template, "ARI (vs Numeric)"] = np.nan

    # Sort: Numeric first, then by Template A->C
    # We can achieve this by a custom sort key
    df['SortKey'] = df['Template'].apply(lambda x: 0 if 'Numeric' in x else 1)
    df['StrategyName'] = df['Template'].apply(map_template_to_strategy)
    strategy_order = {"Strategy A": 1, "Strategy B": 2, "Strategy C": 3}
    df['StrategySort'] = df['StrategyName'].map(strategy_order).fillna(999).astype(int)
    df = df.sort_values(['SortKey', 'StrategySort', 'Model'], ascending=[True, True, False])

    # Create descriptive index
    # User requested "Numeric Baseline" and putting GMM-AICc in title
    # Also requested renaming "Template" to "Strategy"
    df['Label'] = df.apply(
        lambda row: (
            (map_template_to_strategy(row['Template']) + " + " + row['Model'])
            if 'Numeric' not in row['Template']
            else "Numeric Baseline"
        )
        + (f" (K={int(row['Winner K'])})" if pd.notna(row.get('Winner K')) else ""),
        axis=1
    )
    df = df.set_index('Label')
    
    # Rename columns to match desired output. Arrows make the "better" direction
    # explicit: ↑ = higher is better, ↓ = lower is better. All colours are
    # min-max normalized per column so red always means "best in this column".
    df = df.rename(columns={
        'Silhouette (Cosine)': 'Silhouette\nScore ↑',
        'Calinski-Harabasz': 'Calinski-Harabasz\nScore ↑',
        'Davies-Bouldin': 'Davies-Bouldin\nScore ↓',
        'ARI (vs Numeric)': 'ARI (vs Numeric)\nScore ↑',
        'Mean Eta^2': 'Mean Domain $\\eta^2$\nScore ↑'
    })

    # Select numeric metrics for the heatmap
    metrics = [
        'Silhouette\nScore ↑',
        'Calinski-Harabasz\nScore ↑',
        'Davies-Bouldin\nScore ↓',
        'ARI (vs Numeric)\nScore ↑',
        'Mean Domain $\\eta^2$\nScore ↑'
    ]
    
    # Create annotation dataframe (Raw Values)
    annot_df = df[metrics]
    
    # Create color dataframe (Normalized 0-1)
    color_df = pd.DataFrame(index=annot_df.index, columns=annot_df.columns)
    
    # Apply normalization logic
    # For ARI: normalize relative to best narrative model (exclude Numeric Baseline)
    is_numeric_baseline = df.index.str.contains("Numeric", case=False, na=False)
    df_narrative = df.loc[~is_numeric_baseline]
    
    for col in metrics:
        invert = ('Davies-Bouldin' in col)
        if 'ARI' in col:
            # Relative ARI normalization: exclude Numeric Baseline from stats;
            # the baseline has no ARI and stays missing (shown as N/A).
            ari_max = df_narrative[col].max()
            if ari_max != 0:
                color_df[col] = df[col] / ari_max
            else:
                color_df[col] = 0.0
        else:
            color_df[col] = normalize_column(annot_df[col], invert=invert)

    return annot_df, color_df


def render_heatmap(annot_df, color_df, output_path):
    """Draw the heatmap. Missing cells are shown as grey N/A."""
    # Text annotations: raw values, missing entries shown explicitly as N/A
    annot_labels = pd.DataFrame(
        [
            ["N/A" if pd.isna(v) else f"{v:.4f}" for v in row]
            for row in annot_df.to_numpy(dtype=float)
        ],
        index=annot_df.index,
        columns=annot_df.columns,
    )

    # Plotting - Compact Size for Paper (e.g., 1 column width)
    # 8 inches wide is roughly a full page width, 3.5 inches high is compact
    plt.figure(figsize=(9, 3.5)) 
    sns.set_context("paper", font_scale=1.0) # Use 'paper' context for smaller fonts
    
    # Create heatmap; NaN colour cells are masked and take the grey facecolour
    ax = sns.heatmap(
        data=color_df, 
        annot=annot_labels, 
        fmt="", 
        cmap="coolwarm", 
        linewidths=.5,
        cbar_kws={'label': 'Relative Performance', 'shrink': 1.0}
    )
    ax.set_facecolor("#d9d9d9")

    # Ensure N/A is visibly annotated inside masked cells as well
    for i, row_label in enumerate(color_df.index):
        for j, col_label in enumerate(color_df.columns):
            if pd.isna(color_df.iloc[i, j]):
                ax.text(j + 0.5, i + 0.5, "N/A", ha="center", va="center", fontsize=9)
    
    # Compact Title
    plt.title("Model Comparison (GMM-AICc)", fontsize=11, fontweight='bold', pad=10)
    plt.ylabel("") # Hide "Label" label
    
    # Rotate x-axis labels
    plt.xticks(rotation=30, ha='right', fontsize=9)
    plt.yticks(rotation=0, fontsize=9)

    plt.tight_layout(pad=0.5)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Heatmap saved to {output_path}")


def main():
    if not INPUT_FILE.exists():
        print(f"Error: {INPUT_FILE} not found.")
        return

    df = pd.read_csv(INPUT_FILE)
    annot_df, color_df = prepare_heatmap_data(df)
    render_heatmap(annot_df, color_df, OUTPUT_FILE)


if __name__ == "__main__":
    main()

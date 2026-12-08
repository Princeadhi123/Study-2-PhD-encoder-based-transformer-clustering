"""
Publication-quality concurrent-profile figures from the frozen snapshot.

Reads ONLY reviewer_ablation_results/concurrent_profiles/ (frozen, lead-certified).
Outputs fig13_external_validity_perception.* and fig14_external_validity_heatmap.*
to reviewer_ablation_results/figures/ (legacy basenames preserved).
Existing outputs are archived with a _before_redesign_<timestamp> suffix first.

No statistics, aggregation, or model fitting is performed here; every plotted
number comes verbatim from the frozen snapshot.
"""

import argparse
import json
import shutil
import textwrap
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
DATA = HERE / "reviewer_ablation_results" / "concurrent_profiles"
FIGURES = HERE / "reviewer_ablation_results" / "figures"

INK = "#1E2A3A"
MUTED_INK = "#4A5568"
WARM_BG = "#FCFBF8"
GRID = "#E3E7EC"

TEAL_SEQ = LinearSegmentedColormap.from_list(
    "teal_seq",
    ["#F6FBFB", "#D7EEF0", "#ADDDE2", "#78C6CF", "#3FA3B2", "#17798D", "#0D5D70"],
)

# code 0 (muted gray), 1 (amber), 2 (slate blue), 3 (light teal), 4 (dark teal)
CATEGORY_COLORS = {
    "0": "#98A0A6",
    "1": "#D9A441",
    "2": "#7A89B8",
    "3": "#8CCDD1",
    "4": "#11707E",
}
MISSING_FACE = "#F0EDE6"
MISSING_EDGE = "#BDB7A9"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": WARM_BG,
    "axes.facecolor": WARM_BG,
    "savefig.facecolor": WARM_BG,
    "axes.edgecolor": GRID,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": MUTED_INK,
    "ytick.color": MUTED_INK,
})


def load_snapshot():
    meta = json.loads((DATA / "metadata.json").read_text(encoding="utf-8"))
    order = meta["cluster_order"]
    domains = [d["display"] for d in meta["domains"]]
    scores = pd.read_csv(DATA / "domain_scores.csv")
    irt = pd.read_csv(DATA / "supplied_irt.csv")
    pct = (scores.pivot(index="cluster", columns="display_domain",
                        values="mean_percent_correct")
           .loc[order, domains].to_numpy())
    theta = (irt.pivot(index="cluster", columns="display_domain",
                       values="mean_supplied_irt")
             .loc[order, domains].to_numpy())
    dist = pd.read_csv(DATA / "perception_distributions.csv", dtype={"category": str})
    return {
        "meta": meta, "order": order, "domains": domains,
        "pct": pct, "theta": theta, "dist": dist,
    }


def _row_labels(data):
    sizes = data["meta"]["cluster_sizes"]
    return [f"C{cid}  (n={sizes[str(cid)]})" for cid in data["order"]]


def _cell_text_color(value):
    return "white" if value > 55 else INK


def plot_score_irt_atlas(data):
    """Two-block atlas: domain-score heatmap + supplied-IRT plain table."""
    meta, order, domains = data["meta"], data["order"], data["domains"]
    pct, theta = data["pct"], data["theta"]
    n_rows, n_cols = pct.shape
    labels = _row_labels(data)
    max_marks = [d["max_score"] for d in meta["domains"]]
    names = [d["name"] for d in meta["domains"]]

    fig = plt.figure(figsize=(13.8, 6.5))
    ax_heat = fig.add_axes([0.075, 0.315, 0.385, 0.50])
    ax_table = fig.add_axes([0.555, 0.315, 0.385, 0.50])

    # ---- Block A: percent-correct heatmap ----
    ax_heat.imshow(pct, cmap=TEAL_SEQ, vmin=0, vmax=100, aspect="auto",
                   extent=(-0.5, n_cols - 0.5, n_rows - 0.5, -0.5))
    ax_heat.set_xlim(-0.5, n_cols - 0.5)
    ax_heat.set_ylim(n_rows - 0.5, -0.5)
    ax_heat.set_xticks(np.arange(-0.5, n_cols), minor=True)
    ax_heat.set_yticks(np.arange(-0.5, n_rows), minor=True)
    ax_heat.grid(which="minor", color="white", linewidth=2.0)
    ax_heat.tick_params(which="minor", length=0)
    ax_heat.tick_params(which="major", length=0)
    ax_heat.set_xticks(range(n_cols))
    ax_heat.set_xticklabels(
        [f"{d}\n/{m}" for d, m in zip(domains, max_marks)], fontsize=9.5)
    ax_heat.xaxis.set_ticks_position("top")
    ax_heat.set_yticks(range(n_rows))
    ax_heat.set_yticklabels(labels, fontsize=9.5)
    for s in ax_heat.spines.values():
        s.set_visible(False)
    for i in range(n_rows):
        for j in range(n_cols):
            ax_heat.text(j, i, f"{pct[i, j]:.1f}", ha="center", va="center",
                         fontsize=9, color=_cell_text_color(pct[i, j]))
    ax_heat.set_title("A  Domain scores (% correct)", loc="left",
                      fontsize=11, fontweight="bold", pad=34)
    ax_heat.text(1.0, 1.115, "/N = available marks", transform=ax_heat.transAxes,
                 ha="right", va="bottom", fontsize=8, color=MUTED_INK)

    # ---- Block B: supplied IRT table (no colour encoding) ----
    ax_table.set_xlim(-0.5, n_cols - 0.5)
    ax_table.set_ylim(n_rows - 0.5, -0.5)
    for i in range(n_rows):
        if i % 2 == 0:
            ax_table.add_patch(mpatches.Rectangle(
                (-0.5, i - 0.5), n_cols, 1.0, facecolor="#F3F0E9",
                edgecolor="none", zorder=0))
    for i in range(n_rows):
        for j in range(n_cols):
            ax_table.text(j, i, f"{theta[i, j]:.1f}", ha="center", va="center",
                          fontsize=9.5, color=INK, zorder=1)
    ax_table.set_xticks(range(n_cols))
    ax_table.set_xticklabels(domains, fontsize=9.5)
    ax_table.xaxis.set_ticks_position("top")
    ax_table.tick_params(which="both", length=0)
    ax_table.set_yticks([])
    for s in ax_table.spines.values():
        s.set_visible(False)
    ax_table.set_title("B  Supplied IRT estimates (mean)", loc="left",
                       fontsize=11, fontweight="bold", pad=34)

    # ---- Slim horizontal colour legend under block A ----
    cax = fig.add_axes([0.075, 0.225, 0.385, 0.020])
    grad = np.linspace(0, 100, 256).reshape(1, -1)
    cax.imshow(grad, cmap=TEAL_SEQ, vmin=0, vmax=100, aspect="auto",
               extent=(0, 100, 0, 1))
    cax.set_xlim(0, 100)
    cax.set_yticks([])
    cax.set_xticks([0, 25, 50, 75, 100])
    cax.set_xticklabels(["0", "25", "50", "75", "100%"], fontsize=8)
    cax.tick_params(length=0)
    for s in cax.spines.values():
        s.set_visible(False)
    cax.set_title("Percent correct", fontsize=8, color=MUTED_INK, pad=2)

    # ---- Compact domain-name key ----
    key = "     ".join(f"{d} {n}" for d, n in zip(domains, names))
    fig.text(0.5, 0.155, key, ha="center", va="center",
             fontsize=8.5, color=MUTED_INK)

    fig.suptitle("Same-Assessment Profiles: Domain Scores and Supplied IRT Estimates",
                 fontsize=13, fontweight="bold", y=0.965)
    footer = (
        "Percent correct = 100 x domain score / available marks. "
        "Source S5 and S6 display as S4 and S5.\n"
        "Some items contribute to multiple domains; percentages are not "
        "adjusted for domain difficulty.\n"
        "Full-cohort descriptive associations, not independent validation. "
        "IRT values retain their supplied scale; cross-domain equating is "
        "not established."
    )
    fig.text(0.5, 0.02, footer, ha="center", va="bottom",
             fontsize=8.5, color=MUTED_INK, linespacing=1.5)
    return fig


def _question_matrix(data, q):
    meta = data["meta"]
    dist = data["dist"]
    values = (dist.loc[dist["question"].eq(q["source_column"])]
              .pivot(index="cluster", columns="category",
                     values="percent_of_cluster")
              .loc[data["order"], meta["categories"]]
              .to_numpy())
    if not np.isfinite(values).all():
        raise ValueError("Incomplete frozen perception snapshot")
    return values


def plot_perception_mosaic(data):
    """Five small multiples of 100% stacked response bars per cluster."""
    meta, order = data["meta"], data["order"]
    labels = _row_labels(data)
    n_rows = len(order)
    categories = meta["categories"]
    cohort = meta["cohort_n"]
    y = np.arange(n_rows)

    fig, axes = plt.subplots(1, 5, sharey=True, figsize=(15, 6.5))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.79, bottom=0.25,
                        wspace=0.16)

    for ax, q in zip(axes, meta["questions"]):
        values = _question_matrix(data, q)
        assert np.allclose(values.sum(axis=1), 100.0), \
            f"{q['source_column']}: rows must sum to 100%"
        starts = np.zeros(n_rows)
        for k, cat in enumerate(categories):
            w = values[:, k]
            if cat == "Missing":
                ax.barh(y, w, left=starts, height=0.8, facecolor=MISSING_FACE,
                        edgecolor=MISSING_EDGE, hatch="////", linewidth=0.5)
            else:
                ax.barh(y, w, left=starts, height=0.8,
                        facecolor=CATEGORY_COLORS[cat], edgecolor="white",
                        linewidth=0.6)
            dark = cat in ("2", "4")
            for i in range(n_rows):
                if w[i] >= 15:
                    ax.text(starts[i] + w[i] / 2, i, f"{w[i]:.0f}",
                            ha="center", va="center", fontsize=7.5,
                            color="white" if dark else INK)
            starts = starts + w

        ax.set_xlim(0, 100)
        ax.set_ylim(n_rows - 0.5, -0.5)
        ax.set_xticks([0, 50, 100])
        ax.set_xticklabels(["0", "50", "100%"], fontsize=8)
        ax.tick_params(length=0)
        ax.grid(axis="x", color=GRID, linewidth=0.7, alpha=0.6)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)

        heading = "\n".join(textwrap.wrap(q["question"], width=30))
        ax.set_title(heading, fontsize=9.5, fontweight="bold", pad=26)
        ax.text(0.5, 1.01, f"Observed: {q['n_observed']}/{cohort}",
                transform=ax.transAxes, ha="center", va="bottom",
                fontsize=8, color=MUTED_INK, style="italic")

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9.5)
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)

    handles = [mpatches.Patch(facecolor=CATEGORY_COLORS[c], edgecolor="white",
                              label=f"Code {c}") for c in categories if c != "Missing"]
    handles.append(mpatches.Patch(facecolor=MISSING_FACE, edgecolor=MISSING_EDGE,
                                  hatch="////", label="Missing"))
    fig.legend(handles=handles, loc="lower center", ncol=6,
               bbox_to_anchor=(0.5, 0.105), fontsize=9, frameon=False,
               handlelength=1.6, columnspacing=1.6)

    fig.suptitle("Self-Perception: Response Patterns Across Narrative Clusters",
                 fontsize=13.5, fontweight="bold", y=0.97)
    fig.text(0.5, 0.925,
             "Each bar represents all students in a cluster; "
             "blank responses remain visible. "
             "Segment labels are rounded percentages.",
             ha="center", va="center", fontsize=10.5, color=MUTED_INK)
    footer = (
        "Response anchors are not documented: codes 0-4 are shown as "
        "recorded; Missing denotes blank cells. No imputation.\n"
        "The mathematics-ability item is absent from the data. Mixed "
        "questions are shown separately, not as a single psychological scale.\n"
        "Rows follow observed total-score order, as in the score/IRT atlas. "
        "Same-assessment descriptive comparisons; no causal or diagnostic "
        "interpretation."
    )
    fig.text(0.5, 0.015, footer, ha="center", va="bottom",
             fontsize=8.5, color=MUTED_INK, linespacing=1.5)
    return fig


def _clean_profile_axes(ax, title, ylabel):
    ax.figure.set_facecolor('white')
    ax.set_facecolor('white')
    ax.set_title(title, fontsize=12, fontweight='bold', color='black', pad=10)
    ax.set_ylabel(ylabel, fontsize=10, color='black')
    ax.tick_params(axis='both', labelsize=9, colors='black')
    for spine in ax.spines.values():
        spine.set_color('#777777')
        spine.set_linewidth(.8)
    ax.grid(True, color='#dddddd', linewidth=.8, alpha=.8)
    ax.set_axisbelow(True)
    ax.legend(title='Cluster', loc='lower left', ncol=2, fontsize=8,
              title_fontsize=8, frameon=True, facecolor='white',
              edgecolor='#777777', framealpha=.95, borderpad=.35,
              labelspacing=.2, handlelength=1.7)


def plot_perception_profiles(data):
    meta = data['meta']
    summary = pd.read_csv(DATA / 'perception_question_means.csv')
    questions = [q['source_column'] for q in meta['questions']]
    means = summary.pivot(index='cluster', columns='question',
                          values='mean_recorded_response').loc[list(range(8)), questions]
    if not np.isfinite(means.to_numpy()).all():
        raise ValueError('Incomplete frozen self-perception means')
    fig, ax = plt.subplots(figsize=(9, 4.5), facecolor='white')
    colors = {0: '#e6194b', 1: '#3cb44b', 2: '#4363d8', 3: '#ff9900',
              4: '#9b0dff', 5: '#00c8c8', 6: '#ff69b4', 7: '#8b4513'}
    x = np.arange(5)
    for cid in range(8):
        ax.plot(x, means.loc[cid].to_numpy(), color=colors[cid],
                marker='o', linewidth=2.2, markersize=6, label=f'C{cid}')
    ax.set_ylim(2, 4)
    ax.set_yticks([2.0, 2.5, 3.0, 3.5, 4.0])
    ax.set_xlim(-.18, 4.18)
    ax.set_xticks(x)
    ax.set_xticklabels(
        ['\n'.join(textwrap.wrap(q['question'], width=23))
         for q in meta['questions']], fontsize=9)
    ax.set_xlabel('Self-perception question', fontsize=10, color='black',
                  labelpad=8)
    _clean_profile_axes(ax, 'Self-Perception Profiles by Narrative Cluster',
                        'Mean self-perception response (0-4)')
    fig.tight_layout(pad=1.1)
    return fig


def plot_irt_item_coverage(data):
    meta = data["meta"]
    fig, ax = plt.subplots(figsize=(9, 5.6), facecolor='white')
    colors = {0: "#e6194b", 1: "#3cb44b", 2: "#4363d8", 3: "#ff9900",
              4: "#9b0dff", 5: "#00c8c8", 6: "#ff69b4", 7: "#8b4513"}
    x = np.arange(len(meta["domains"]))
    by_cluster = {c: data["theta"][i] for i, c in enumerate(data["order"])}
    for cid in range(8):
        ax.plot(x, by_cluster[cid], marker="o", linewidth=2.2,
                markersize=6, color=colors[cid], label=f"C{cid}", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([d["display"] for d in meta["domains"]], fontsize=9)
    ax.set_xlabel("Assessment domain", fontsize=10, color='black', labelpad=8)
    ax.set_xlim(-0.2, 4.2)
    ax.set_ylim(-10, 445)
    ax.set_yticks([0, 100, 200, 300, 400])
    _clean_profile_axes(ax, "IRT Profiles by Narrative Cluster (S1-S5)",
                        "Mean supplied IRT estimate")
    fig.tight_layout(pad=1.1)
    return fig


def _archive_existing(stem):
    # Reversible backup into _archive/style_refresh_<ts>/; never overwrites,
    # never deletes anything outside the archive's own copies.
    dest = None
    for suffix in ("png", "pdf", "svg"):
        p = FIGURES / f"{stem}.{suffix}"
        if not p.exists():
            continue
        if dest is None:
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            dest = FIGURES / "_archive" / f"style_refresh_{ts}"
            i = 1
            while dest.exists():
                dest = FIGURES / "_archive" / f"style_refresh_{ts}-{i}"
                i += 1
            dest.mkdir(parents=True)
        shutil.copy2(p, dest / p.name)
        print(f"  archived {p.name} -> {dest.name}/{p.name}")


def _save(fig, stem):
    outs = []
    for suffix in ("png", "pdf", "svg"):
        out = FIGURES / f"{stem}.{suffix}"
        if suffix == "png":
            fig.savefig(out, dpi=300, facecolor=fig.get_facecolor())
        else:
            fig.savefig(out, facecolor=fig.get_facecolor())
        outs.append(out)
    return outs


def texts_within_canvas(fig):
    """All text artists must stay inside the figure bounds (axis labels may
    sit outside their axes but never outside the canvas)."""
    fig.canvas.draw()
    fw, fh = fig.canvas.get_width_height()
    bad = []
    for t in fig.findobj(match=plt.Text):
        if not t.get_text().strip() or not t.get_visible():
            continue
        bb = t.get_window_extent()
        if (bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fw + 1 or bb.y1 > fh + 1):
            bad.append(t.get_text()[:40])
    return bad


def render_all():
    data = load_snapshot()
    FIGURES.mkdir(parents=True, exist_ok=True)
    outputs = []
    for stem, fn in (
        ("fig14_external_validity_heatmap", plot_score_irt_atlas),
        ("fig13_external_validity_perception", plot_perception_profiles),
    ):
        fig = fn(data)
        bad = texts_within_canvas(fig)
        if bad:
            print(f"WARNING: text outside canvas in {stem}: {bad}")
        _archive_existing(stem)
        outputs.extend(_save(fig, stem))
        plt.close(fig)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--irt-coverage-only", action="store_true",
                       help="Render only the supplied-IRT line chart "
                            "(fig12_theta_line_chart_s1_s5).")
    group.add_argument("--perception-profiles-only", action="store_true",
                       help="Render only the self-perception profile "
                            "lines (fig13_external_validity_perception).")
    args = parser.parse_args()
    if args.irt_coverage_only or args.perception_profiles_only:
        data = load_snapshot()
        FIGURES.mkdir(parents=True, exist_ok=True)
        if args.irt_coverage_only:
            stem, fn = "fig12_theta_line_chart_s1_s5", plot_irt_item_coverage
        else:
            stem, fn = ("fig13_external_validity_perception",
                        plot_perception_profiles)
        fig = fn(data)
        bad = texts_within_canvas(fig)
        if bad:
            print(f"WARNING: text outside canvas in {stem}: {bad}")
        _archive_existing(stem)
        for p in _save(fig, stem):
            print(f"  {p.name}")
        plt.close(fig)
        return
    print(f"Rendering concurrent-profile figures to: {FIGURES}\n")
    for path in render_all():
        print(f"  {path.name}")


if __name__ == "__main__":
    main()

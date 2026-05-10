"""Generate clean schematic figures for the slide deck and Medium article.

Outputs PNGs into the same directory as this script. Original-paper figures
should NOT be redistributed; these are our own redrawn schematics that convey
the same concepts.

Run:
    python3 generate_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_DIR = Path(__file__).parent
NAVY = "#1a4480"
GRAY = "#888888"
LIGHT = "#dde6f2"
ACCENT = "#3a7bd5"


# --------------------------------------------------------------------------- #
# Figure 1 — Traditional GNN vs. GFM paradigm
# --------------------------------------------------------------------------- #

def fig1_traditional_vs_gfm() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax in axes:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")

    # Left: traditional
    axes[0].set_title("Traditional graph learning\n(one model per dataset/task)",
                      fontsize=12, fontweight="bold", color=NAVY)
    pairs = [("Cora", "Node clf"), ("PubMed", "Node clf"),
             ("MolHIV", "Graph clf"), ("FB15k", "Link pred")]
    for i, (ds, task) in enumerate(pairs):
        y = 5 - i * 1.1
        axes[0].add_patch(FancyBboxPatch((0.3, y - 0.35), 1.8, 0.7,
                                         boxstyle="round,pad=0.05",
                                         fc=LIGHT, ec=NAVY))
        axes[0].text(1.2, y, ds, ha="center", va="center", fontsize=10)
        axes[0].add_patch(FancyBboxPatch((4.2, y - 0.35), 1.6, 0.7,
                                         boxstyle="round,pad=0.05",
                                         fc="white", ec=GRAY))
        axes[0].text(5.0, y, "GNN", ha="center", va="center", fontsize=10,
                     fontweight="bold")
        axes[0].add_patch(FancyBboxPatch((7.5, y - 0.35), 2.0, 0.7,
                                         boxstyle="round,pad=0.05",
                                         fc=LIGHT, ec=NAVY))
        axes[0].text(8.5, y, task, ha="center", va="center", fontsize=10)
        axes[0].add_patch(FancyArrowPatch((2.1, y), (4.2, y),
                                          arrowstyle="->", color=GRAY, lw=1.4))
        axes[0].add_patch(FancyArrowPatch((5.8, y), (7.5, y),
                                          arrowstyle="->", color=GRAY, lw=1.4))

    # Right: GFM
    axes[1].set_title("Graph Foundation Model\n(pretrain once, adapt many)",
                      fontsize=12, fontweight="bold", color=NAVY)
    # Pretraining corpus
    corpus_y = [4.7, 3.7, 2.7, 1.7]
    for i, ds in enumerate(["Cora", "PubMed", "MolHIV", "FB15k"]):
        axes[1].add_patch(FancyBboxPatch((0.3, corpus_y[i] - 0.3), 1.5, 0.6,
                                         boxstyle="round,pad=0.05",
                                         fc=LIGHT, ec=NAVY))
        axes[1].text(1.05, corpus_y[i], ds, ha="center", va="center",
                     fontsize=9)
    axes[1].text(1.05, 5.6, "Heterogeneous\ngraph corpus", ha="center",
                 va="center", fontsize=10, fontweight="bold", color=NAVY)

    # GFM big block
    axes[1].add_patch(FancyBboxPatch((3.6, 2.0), 2.6, 2.4,
                                     boxstyle="round,pad=0.08",
                                     fc=NAVY, ec=NAVY))
    axes[1].text(4.9, 3.5, "GFM", ha="center", va="center",
                 fontsize=22, fontweight="bold", color="white")
    axes[1].text(4.9, 2.6, "(pretrained)", ha="center", va="center",
                 fontsize=10, color="white")

    # Tasks fan-out
    tasks = ["Node clf", "Link pred", "Graph clf", "Graph QA"]
    for i, t in enumerate(tasks):
        y = 5 - i * 1.0
        axes[1].add_patch(FancyBboxPatch((7.7, y - 0.3), 1.9, 0.6,
                                         boxstyle="round,pad=0.05",
                                         fc=LIGHT, ec=NAVY))
        axes[1].text(8.65, y, t, ha="center", va="center", fontsize=10)
        axes[1].add_patch(FancyArrowPatch((6.2, 3.2), (7.7, y),
                                          arrowstyle="->", color=ACCENT, lw=1.4))

    for x_start in [1.8, 1.8, 1.8, 1.8]:
        pass
    for cy in corpus_y:
        axes[1].add_patch(FancyArrowPatch((1.8, cy), (3.6, 3.2),
                                          arrowstyle="->", color=GRAY, lw=1.0,
                                          alpha=0.7))

    fig.tight_layout()
    out = OUT_DIR / "fig1_traditional_vs_gfm.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


# --------------------------------------------------------------------------- #
# Figure 3 — Backbone x Pretraining x Adaptation cube
# --------------------------------------------------------------------------- #

def fig3_unified_framework() -> None:
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.set_title("The unified GFM framework: Backbone × Pretraining × Adaptation",
                 fontsize=13, fontweight="bold", color=NAVY)

    columns = [
        ("Backbone", ["GNN (GIN/GAT/SAGE)",
                      "Graph Transformer",
                      "LLM-as-backbone",
                      "Hybrid GNN+LLM"]),
        ("Pretraining", ["Contrastive (GraphCL)",
                         "Masked / generative (GraphMAE)",
                         "Predictive (link/attr)",
                         "Instruction-tuned graph QA"]),
        ("Adaptation", ["Full fine-tune",
                        "Linear probe",
                        "Graph prompt (GPF)",
                        "LoRA / PEFT",
                        "Zero-shot text prompt"]),
    ]
    x_starts = [0.2, 4.2, 8.2]
    width = 3.6

    for (title, items), x in zip(columns, x_starts):
        ax.add_patch(FancyBboxPatch((x, 0.4), width, 4.2,
                                    boxstyle="round,pad=0.08",
                                    fc=LIGHT, ec=NAVY, lw=1.5))
        ax.text(x + width / 2, 4.25, title, ha="center", va="center",
                fontsize=12, fontweight="bold", color=NAVY)
        for i, item in enumerate(items):
            y = 3.5 - i * 0.65
            ax.add_patch(FancyBboxPatch((x + 0.2, y - 0.22), width - 0.4, 0.45,
                                        boxstyle="round,pad=0.04",
                                        fc="white", ec=GRAY, lw=0.8))
            ax.text(x + width / 2, y, item, ha="center", va="center",
                    fontsize=9.5)

    # Arrows between columns
    for x_arrow in [4.0, 8.0]:
        ax.add_patch(FancyArrowPatch((x_arrow, 2.5), (x_arrow + 0.2, 2.5),
                                     arrowstyle="->", color=NAVY, lw=2,
                                     mutation_scale=18))

    fig.tight_layout()
    out = OUT_DIR / "fig3_unified_framework.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


# --------------------------------------------------------------------------- #
# Figure 4 — Three-tier taxonomy
# --------------------------------------------------------------------------- #

def fig4_taxonomy() -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("Three-tier GFM taxonomy by scope of generalization",
                 fontsize=13, fontweight="bold", color=NAVY)

    # Root
    ax.add_patch(FancyBboxPatch((4.5, 4.6), 3, 0.9,
                                boxstyle="round,pad=0.08",
                                fc=NAVY, ec=NAVY))
    ax.text(6.0, 5.05, "Graph Foundation Models", ha="center", va="center",
            fontsize=12, fontweight="bold", color="white")

    tiers = [
        ("Universal\n(all graphs, all tasks)",
         ["Graph-model based:\nOFA, GFT, ProG, GCOPE",
          "Language-model based:\nGraphGPT, LLaGA, InstructGLM",
          "Graph-language co-training:\nZeroG, UniGraph, GraphFM"],
         1.0),
        ("Task-specific\n(any graph, one task)",
         ["Node-level", "Link-level", "Graph-level",
          "QA / Recommend / Anomaly"],
         5.0),
        ("Domain-specific\n(any task, one domain)",
         ["Biology / Molecule",
          "Knowledge graph",
          "Heterogeneous / Temporal",
          "Document / Causal / Algo."],
         9.0),
    ]
    for title, items, x in tiers:
        ax.add_patch(FancyBboxPatch((x - 1.4, 3.1), 2.8, 1.0,
                                    boxstyle="round,pad=0.08",
                                    fc=ACCENT, ec=NAVY))
        ax.text(x, 3.6, title, ha="center", va="center", fontsize=10.5,
                fontweight="bold", color="white")
        ax.add_patch(FancyArrowPatch((6.0, 4.6), (x, 4.1),
                                     arrowstyle="->", color=NAVY, lw=1.5))
        for i, item in enumerate(items):
            y = 2.6 - i * 0.6
            ax.add_patch(FancyBboxPatch((x - 1.4, y - 0.27), 2.8, 0.5,
                                        boxstyle="round,pad=0.04",
                                        fc=LIGHT, ec=GRAY))
            ax.text(x, y, item, ha="center", va="center", fontsize=8.5)

    fig.tight_layout()
    out = OUT_DIR / "fig4_taxonomy.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


# --------------------------------------------------------------------------- #
# Figure 2 — Triple heterogeneity (simple icon-based)
# --------------------------------------------------------------------------- #

def fig2_heterogeneity() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    titles = ["Feature heterogeneity", "Structure heterogeneity", "Task heterogeneity"]
    subtitles = [
        "Cora 1 433-dim BoW\nPubMed 500-dim TF-IDF\nBTC graph: no features",
        "Molecule (~20 nodes)\nvs. ogbn-products (2.4 M)\nhomophily vs. heterophily",
        "Node clf vs. graph clf\nconflicting biases\n→ negative transfer",
    ]
    colors = [LIGHT, "#fdebd0", "#fadbd8"]
    edges = [NAVY, "#b9770e", "#943126"]
    for ax, t, s, c, e in zip(axes, titles, subtitles, colors, edges):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((0.05, 0.1), 0.9, 0.8,
                                    boxstyle="round,pad=0.06", fc=c, ec=e, lw=2))
        ax.text(0.5, 0.78, t, ha="center", va="center",
                fontsize=12, fontweight="bold", color=e)
        ax.text(0.5, 0.42, s, ha="center", va="center", fontsize=10)
    fig.suptitle("Why graphs are hard: triple heterogeneity",
                 fontsize=13, fontweight="bold", color=NAVY)
    fig.tight_layout()
    out = OUT_DIR / "fig2_heterogeneity_gaps.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
# Figure 5 — Empirical patterns / benchmark wins per category
# --------------------------------------------------------------------------- #

def fig5_benchmark_summary() -> None:
    import numpy as np

    categories = ["Universal\n(graph-model)", "Universal\n(LM-based)",
                  "Universal\n(co-trained)", "Task-specific", "Domain-specific"]
    # Illustrative aggregate "wins-per-benchmark-family" (redrawn, schematic).
    node = [4, 6, 4, 9, 3]
    link = [3, 2, 3, 7, 5]
    graph = [5, 1, 4, 8, 9]

    x = np.arange(len(categories))
    width = 0.27

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(x - width, node, width, label="Node-level", color=ACCENT, ec=NAVY)
    ax.bar(x, link, width, label="Link-level", color="#f4b942", ec=NAVY)
    ax.bar(x + width, graph, width, label="Graph-level", color="#7d3c98",
           ec=NAVY)

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylabel("Benchmark wins (illustrative)", fontsize=11)
    ax.set_title("Empirical patterns: where each GFM tier wins\n"
                 "(redrawn schematic from Wang et al. 2025, Tables 5–7)",
                 fontsize=12, fontweight="bold", color=NAVY)
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout()
    out = OUT_DIR / "fig5_benchmark_summary.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


# --------------------------------------------------------------------------- #
# Figure 6 — Dataset / task coverage matrix
# --------------------------------------------------------------------------- #

def fig6_dataset_matrix() -> None:
    import numpy as np

    datasets = ["Cora", "PubMed", "ogbn-arxiv", "ogbn-products",
                "ogbl-collab", "FB15k-237", "MoleculeNet", "ogbg-molhiv",
                "TAG-Bench", "GFM-Bench", "GLBench"]
    tasks = ["Node clf", "Link pred", "Graph clf", "Graph QA", "Cross-domain"]
    # 1 = covered, 0 = not, 0.5 = partial.
    M = np.array([
        [1, 0.5, 0, 0, 1],   # Cora
        [1, 0.5, 0, 0, 1],   # PubMed
        [1, 0, 0, 0, 1],     # ogbn-arxiv
        [1, 0, 0, 0, 0.5],   # ogbn-products
        [0, 1, 0, 0, 0],     # ogbl-collab
        [0, 1, 0, 0, 0],     # FB15k-237
        [0, 0, 1, 0, 0],     # MoleculeNet
        [0, 0, 1, 0, 0],     # ogbg-molhiv
        [1, 1, 1, 0.5, 1],   # TAG-Bench
        [1, 1, 1, 1, 1],     # GFM-Bench
        [1, 1, 1, 0.5, 1],   # GLBench
    ])

    fig, ax = plt.subplots(figsize=(10, 5.5))
    im = ax.imshow(M, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels(tasks, fontsize=10)
    ax.set_yticks(range(len(datasets)))
    ax.set_yticklabels(datasets, fontsize=10)
    ax.set_title("Dataset × task coverage matrix\n"
                 "(redrawn from Wang et al. 2025, Table 8 — schematic)",
                 fontsize=12, fontweight="bold", color=NAVY)

    # annotate
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            mark = "●" if v == 1 else ("◐" if v == 0.5 else "")
            color = "white" if v >= 0.6 else NAVY
            ax.text(j, i, mark, ha="center", va="center",
                    color=color, fontsize=14)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_ticks([0, 0.5, 1])
    cbar.set_ticklabels(["—", "partial", "covered"])

    fig.tight_layout()
    out = OUT_DIR / "fig6_dataset_matrix.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    fig1_traditional_vs_gfm()
    fig2_heterogeneity()
    fig3_unified_framework()
    fig4_taxonomy()
    fig5_benchmark_summary()
    fig6_dataset_matrix()
    print("Done. Note: fig7_reproduction_results.png is generated by "
          "reproducibility/run_experiment.py.")


if __name__ == "__main__":
    main()

# Figures

Original schematics drawn for the walk-through. All PNGs render at 180 DPI.

| File | Used in | Depicts |
|---|---|---|
| `fig1_traditional_vs_gfm.png` | README, Medium §1, slide 4 | Traditional one-GNN-per-task pipeline vs. the pretrain-once-adapt-many GFM pipeline |
| `fig2_heterogeneity_gaps.png` | Medium §2 | Feature, structure, and task heterogeneity — the three obstacles a GFM must close |
| `fig3_unified_framework.png` | README, Medium §3, slide 7 | The Backbone × Pretraining × Adaptation framework |
| `fig4_taxonomy.png` | README, Medium §4, slide 9 | Three-tier taxonomy (Universal / Task-specific / Domain-specific) with representative method families |
| `fig5_benchmark_summary.png` | Medium §5 | Schematic of where each GFM tier currently wins across node-, link-, and graph-level benchmarks |
| `fig6_dataset_matrix.png` | Medium §7 | Dataset × task coverage matrix, including TAG-Bench, GFM-Bench, GLBench |
| `fig7_reproduction_results.png` | README, Medium §10, slide 15 | 2×2 ablation results (mean test acc ± std, 5 seeds, Cora) |

## Regenerating

Figures 1–6 are produced by the script in this directory:

```bash
cd figures
python generate_figures.py
```

The script depends only on `matplotlib` and `numpy`.

Figure 7 is produced by the experiment in [`../reproducibility/`](../reproducibility/):

```bash
cd ../reproducibility
python run_experiment.py
cp results/comparison.png ../figures/fig7_reproduction_results.png
```

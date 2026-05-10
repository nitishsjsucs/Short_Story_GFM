# Graph Foundation Models — A Short-Story Walk-Through

A paraphrased technical deep-dive into **Wang, Z., Zhang, Z., Liu, J., Liu, M., et al. — *Graph Foundation Models: A Comprehensive Survey* (arXiv:2505.15116, May 2025)**, with a small reproduction on Cora that isolates two of the survey's central empirical claims.

[![Paper](https://img.shields.io/badge/arXiv-2505.15116-b31b1b.svg)](https://arxiv.org/abs/2505.15116)
[![Medium](https://img.shields.io/badge/Medium-Article-12100E.svg)](https://medium.com/p/b75956bc7a18)
[![YouTube](https://img.shields.io/badge/YouTube-Walkthrough-FF0000.svg)](https://youtu.be/aircAruvnKk)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)

> **Author**: Nitish Chowdary Ratakonda

---

## Links

| Resource | URL |
|---|---|
| Medium article | <https://medium.com/p/b75956bc7a18> |
| Video walkthrough | <https://youtu.be/aircAruvnKk> |
| Slide deck (PDF) | [`slides/slides.pdf`](slides/slides.pdf) |
| Slide deck (PPTX) | [`slides/slides.pptx`](slides/slides.pptx) |
| Reproduction code | [`reproducibility/`](reproducibility/) |
| Original paper | <https://arxiv.org/abs/2505.15116> |
| Companion list (Wang et al.) | <https://github.com/Zehong-Wang/Awesome-Foundation-Models-on-Graphs> |

---

## What is a Graph Foundation Model?

A **Graph Foundation Model (GFM)** is a single neural model that is *pretrained once* on a heterogeneous corpus of graphs and then *adapted* — via fine-tuning, prompt-tuning, or zero-shot prompting — to many downstream graph tasks (node classification, link prediction, graph classification, recommendation, anomaly detection, graph QA, …). It is the graph-domain analogue of an LLM in NLP or a Vision Transformer in computer vision.

The Wang et al. survey is the most comprehensive 2025 treatment of the field. Across roughly 300 cited works it contributes:

1. **A modular framework** decomposing every GFM into three orthogonal axes — *Backbone × Pretraining × Adaptation* — which makes it possible to compare wildly different methods on a common substrate.
2. **A three-tier taxonomy** by *scope of generalization* — Universal GFMs (any graph, any task), Task-specific GFMs (any graph, one task family), and Domain-specific GFMs (one domain, any task).
3. **A theoretical foundation** combining graphon theory and the Weisfeiler–Lehman hierarchy to bound transferability by the spectral distance between source and target graphons.
4. **An honest empirical catalogue** of ~60 benchmarks, leakage problems, and five clearly stated open questions.

This repository is a self-contained walk-through of those four contributions, plus a runnable reproduction that isolates two of the survey's central trade-offs in code.

---

## The unified framework — Backbone × Pretraining × Adaptation

| Axis | Concrete choices observed in the literature |
|---|---|
| **Backbone** | Pure GNN (GIN, GAT, GraphSAGE) · Graph Transformer (GraphGPS, NodeFormer) · LLM-as-backbone (GraphGPT, InstructGLM, LLaGA) · Hybrid GNN + LLM |
| **Pretraining** | Contrastive (GraphCL, GCC) · Generative / masked (GraphMAE, S2GAE) · Predictive (link prediction, attribute prediction) · Hybrid · Instruction-tuned graph QA |
| **Adaptation** | Full fine-tuning · Linear probe · Graph prompt (GPF, All-in-One) · LoRA / PEFT · Zero-shot natural-language prompting |

Reading any new GFM paper reduces to circling one cell in each column. Schematic: [`figures/fig3_unified_framework.png`](figures/fig3_unified_framework.png).

## The three-tier taxonomy

- **Universal GFMs** — *one model for all graphs and all tasks*. Subdivided into:
  - *Graph-model based*: OFA (One-For-All), GFT, ProG, GCOPE.
  - *Language-model based*: InstructGLM, GraphGPT, LLaGA, GraphLLM.
  - *Graph-language co-training*: ZeroG, UniGraph, GraphFM.
- **Task-specific GFMs** — universal across graphs, specialized for one task family (currently the most empirically successful tier).
- **Domain-specific GFMs** — universal across tasks, specialized for one domain (biology, knowledge graphs, heterogeneous graphs, temporal graphs, …).

Schematic: [`figures/fig4_taxonomy.png`](figures/fig4_taxonomy.png).

## The three heterogeneity gaps

Every GFM is implicitly graded on which of these three obstacles it closes:

| Gap | Concrete instance | Implication |
|---|---|---|
| **Feature** | Cora 1 433-dim BoW vs. PubMed 500-dim TF-IDF vs. ogbn-arxiv 128-dim word2vec vs. Bitcoin (no features) | Incomparable feature spaces — concatenation is meaningless |
| **Structure** | 20-node molecule vs. 2.4 M-node ogbn-products; homophily vs. heterophily | Hard-coded inductive biases break across scales and topologies |
| **Task** | Node classification vs. graph classification — conflicting biases | Documented **negative transfer** within a single model |

---

## Reproduction — 2×2 ablation on Cora

A minimal experiment that isolates two of the survey's central claims — *graph structure as inductive bias* (Pattern 1 in §5 of the paper), and *LM-as-encoder is conditional on real text* — on the same dataset (Cora), same split, same training budget.

### Setup

| Component | Value |
|---|---|
| Dataset | Cora (Planetoid public split: 140 train / 500 val / 1 000 test, 2 708 nodes, 5 429 edges, 7 classes) |
| Architectures | 2-layer **MLP**, 2-layer **GCN** (`torch_geometric.nn.GCNConv`) |
| Hidden width | 64 |
| Optimizer | Adam, lr 0.01, weight decay 5e-4 |
| Training | 200 epochs, dropout 0.5, early-stopping patience 50 on val accuracy |
| Seeds | 5 (results reported as mean ± std) |
| Hardware | Apple Silicon MPS (≈3 minutes total wall-time) |

### Two feature variants

1. **`bow`** — stock 1 433-dim Cora bag-of-words features.
2. **`llm_verbalized`** — each node is verbalized from *its own BoW token IDs only* (never from its label, to avoid leakage), encoded with `sentence-transformers/all-MiniLM-L6-v2` to a 384-dim vector. This is the leakage-free version of the OFA / GFT feature-encoder recipe applied to a non-text-attributed graph.

### Results

| Variant | Architecture | Features | Test accuracy |
|---|---|---|---|
| `mlp_bow` | MLP | BoW (1 433-dim) | 0.567 ± 0.010 |
| **`gcn_bow`** | **GCN** | **BoW (1 433-dim)** | **0.808 ± 0.006** |
| `mlp_llm` | MLP | LLM-verbalized (384-dim) | 0.305 ± 0.016 |
| `gcn_llm` | GCN | LLM-verbalized (384-dim) | 0.328 ± 0.008 |

![Reproduction results](figures/fig7_reproduction_results.png)

### What the numbers say

1. **Graph structure is worth +24 percentage points** on Cora (MLP BoW 56.7 % → GCN BoW 80.8 %, *same features*). This is by far the single biggest lever in the experiment — larger than any feature-encoder choice. It directly supports the survey's argument that GFMs must preserve graph structure even when an LLM backbone is in the loop.
2. **LM-as-encoder is not free money.** Cora's Planetoid release ships *no* raw text, so verbalizing anonymous BoW token IDs and encoding them with a sentence transformer destroys the available signal — both `mlp_llm` and `gcn_llm` underperform their BoW counterparts dramatically. This empirically confirms survey **Pattern 1**: LM-as-encoder shines only on text-attributed graphs with real text (Cora-TAG, Arxiv-TAG, etc.) and collapses otherwise.

### Reproduce

```bash
cd reproducibility
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_experiment.py
```

Outputs land in `reproducibility/results/`:

- `results.json` / `results.csv` — per-seed accuracies and mean ± std for all four variants.
- `comparison.png` — the bar chart shown above (a copy is committed at `figures/fig7_reproduction_results.png`).

All hyper-parameters are exposed in `reproducibility/config.yaml`. The experiment is deterministic given a fixed seed list.

---

## Theory in two minutes

- **Emergence and scaling laws.** Empirically, zero-shot link-prediction quality on at least three benchmarks transitions non-linearly past ≈100 M parameters. Not yet a confirmed scaling law, but the data is no longer fringe.
- **Transferability theory.** The survey leverages graphon theory and the Weisfeiler–Lehman hierarchy to show that transfer is provably bounded by the **spectral distance between the source and target graphons**. Concretely, this explains the empirical observation that a pretraining mix lifts target performance only when the mix is structurally diverse — similar-spectra mixtures transfer; very different ones don't.

## Five open problems flagged by the survey

1. **Scalability** — current "universal" GFMs cap at ~10⁷ nodes; web-scale graphs are 10⁴× larger.
2. **Data scarcity** — there is no Common Crawl of graphs; pretraining corpora are still hand-curated.
3. **Evaluation** — pretrain/eval leakage is rampant, and the same five datasets appear in nearly every paper.
4. **Better utilization** — agentic systems, retrieval-augmented generation, code intelligence.
5. **Theory** — extending transferability bounds beyond graphons to heterogeneous and temporal graphs.

---

## Companion 2025 surveys cross-referenced

- *Towards Graph Foundation Models: A Survey and Beyond* — Liu et al., **TPAMI 2025**.
- *Graph Foundation Models for Recommendation: A Comprehensive Survey* — arXiv:2502.08346.
- *A Survey of Large Language Models for Graphs* — Ren et al., 2024–2025.
- *Position: Graph Foundation Models are Already Here* — Mao et al., **ICML 2024**.
- *Graph Prompt Learning: A Comprehensive Survey and Beyond* — Sun et al.

---

## Repository layout

```
Short_Story_GFM/
├── README.md                         ← this file
├── medium_article.md                 ← long-form paraphrased article (~2.6k words, 7 figures)
├── video_script.md                   ← read-aloud video script cued to the 18-slide deck
├── slides/
│   ├── slides.md                     ← Marp source
│   ├── slides.pdf                    ← exported PDF (committed)
│   └── slides.pptx                   ← exported PPTX (committed, editable)
├── figures/
│   ├── fig1_traditional_vs_gfm.png   ← traditional GNN vs. GFM paradigm
│   ├── fig2_heterogeneity_gaps.png   ← three heterogeneity gaps
│   ├── fig3_unified_framework.png    ← Backbone × Pretraining × Adaptation
│   ├── fig4_taxonomy.png             ← three-tier taxonomy
│   ├── fig5_benchmark_summary.png    ← empirical patterns per tier
│   ├── fig6_dataset_matrix.png       ← dataset × task coverage
│   ├── fig7_reproduction_results.png ← experiment bar chart
│   └── generate_figures.py           ← reproduces figs 1-6
└── reproducibility/
    ├── run_experiment.py             ← entry point
    ├── config.yaml                   ← all hyper-parameters
    ├── requirements.txt
    ├── README.md                     ← experiment notes & dev log
    └── results/                      ← per-seed metrics + comparison.png
```

---

## Citation

If you build on this work, cite the original survey:

```bibtex
@article{wang2025gfmsurvey,
  title  = {Graph Foundation Models: A Comprehensive Survey},
  author = {Wang, Zehong and Zhang, Zheyuan and Liu, Jiawei and Liu, Meng and others},
  journal= {arXiv preprint arXiv:2505.15116},
  year   = {2025},
  url    = {https://arxiv.org/abs/2505.15116}
}
```

---

## License & attribution

Code in this repository: **MIT License** (see [`LICENSE`](LICENSE)).

Text and figures in `medium_article.md`, `video_script.md`, `slides/`, and `figures/` are © Nitish Chowdary Ratakonda and released for educational use. All figures in `figures/` are original schematics drawn for this walk-through; any reference to "Source: Wang et al. 2025" indicates the conceptual origin of the diagram, not a reproduction of the original paper's artwork.

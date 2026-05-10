---
marp: true
theme: default
paginate: true
size: 16:9
header: 'Graph Foundation Models — A Comprehensive Survey  |  Short-story assignment'
footer: 'Paper: Wang et al., arXiv:2505.15116 (May 2025)'
style: |
  section { font-size: 26px; }
  h1 { color: #1a4480; }
  h2 { color: #1a4480; }
  table { font-size: 22px; }
  code { font-size: 22px; }
---

# Graph Foundation Models
## A Comprehensive Survey — Short-Story Walk-Through
**Paper**: Wang, Z. *et al.* — *Graph Foundation Models: A Comprehensive Survey* — arXiv:2505.15116, May 2025

Presenter: **Nitish Chowdary Ratakonda**  ·  Course: **SP26: CMPE-258 Sec 49 — Deep Learning**  ·  Date: **May 2026**

GitHub repo · Medium article · Reproducibility code — all linked at the end.

---

## Why this paper, why now?

- LLMs ate text · ViTs ate pixels · **Graphs are next**.
- Graphs are the most important non-text modality in industry: molecules, fraud, recommendations, knowledge graphs, code.
- Yet **no "GPT for graphs" exists**. Why?
- Wang et al. answer that question by giving the field a *map* and a *vocabulary* — not a new model.

---

## Thesis in one slide

**Traditional graph learning**: one GNN per (dataset, task) pair.
**Graph Foundation Model (GFM)**: pretrain once on a heterogeneous graph corpus → adapt to many tasks.

The survey contributes:

1. A **modular framework**: Backbone × Pretraining × Adaptation.
2. A **three-tier taxonomy**: universal · task-specific · domain-specific.
3. A **catalogue** of theory, datasets, benchmarks, open problems.

---

## Thesis — visualized

![h:460px](../figures/fig1_traditional_vs_gfm.png)

*Left: one GNN per (dataset, task) pair. Right: pretrain once, adapt many.*

---

## Why graphs are hard — *triple heterogeneity*

| Gap | Example | Implication |
|---|---|---|
| **Feature** | Cora 1 433-dim BoW vs. PubMed 500-dim TF-IDF vs. BTC graph (no features) | Incomparable feature spaces |
| **Structure** | 20-node molecule vs. 2.4 M-node ogbn-products; homophily vs. heterophily | Hard-coded inductive biases break |
| **Task** | Node classification vs. graph classification — conflicting biases | Documented **negative transfer** |

> Every method in the survey is implicitly graded on which gap(s) it closes.

---

## The unified framework — Backbone × Pretraining × Adaptation

| Axis | Choices |
|---|---|
| **Backbone** | GNN (GIN/GAT/SAGE) · Graph Transformer (GraphGPS, NodeFormer) · LLM-as-backbone (GraphGPT, InstructGLM) · Hybrid |
| **Pretraining** | Contrastive (GraphCL, GCC) · Generative/masked (GraphMAE) · Predictive · Hybrid · Instruction-tuned graph QA |
| **Adaptation** | Full FT · Linear probe · Graph prompt (GPF, All-in-One) · LoRA/PEFT · Zero-shot text prompt |

> When reading a new GFM paper: ask *"which slot of the cube does it occupy?"* — 80 % of marketing language vanishes.

---

## The framework — visualized

![h:460px](../figures/fig3_unified_framework.png)

*Every GFM paper occupies one cell in this Backbone × Pretraining × Adaptation grid.*

---

## Three-tier taxonomy — *scope of generalization*

- **Universal GFMs** — one model for all graphs and all tasks.
  - *Graph-model based*: OFA, GFT, ProG, GCOPE
  - *Language-model based*: InstructGLM, GraphGPT, LLaGA, GraphLLM
  - *Graph-language co-training*: ZeroG, UniGraph, GraphFM
- **Task-specific GFMs** — universal across graphs, specialized for one task family (currently the most empirically successful).
- **Domain-specific GFMs** — universal across tasks, specialized for one domain (biology, KGs, heterogeneous, temporal, …).

---

## Taxonomy — visualized

![h:460px](../figures/fig4_taxonomy.png)

*Scope of generalization grows left-to-right across Wang et al.'s three tiers.*

---

## What actually works — three empirical patterns

1. **LLM-only backbones** are strong on small text-attributed graphs (Cora/PubMed) but **collapse** at scale (ogbn-products).
2. **Graph prompt tuning ≥ full fine-tuning** in 1-shot / 5-shot settings — updates < 1 % of parameters. Mirrors NLP prompt-tuning story.
3. **Cross-domain transfer is real but fragile** — pretraining mix must be structurally diverse, otherwise *negative transfer* occurs.

---

## Theory in two minutes

- **Emergence & scaling laws** — early empirical evidence: zero-shot link-prediction quality jumps non-linearly past ~100 M parameters. Not yet a confirmed law, but no longer fringe.
- **Transferability theory** — leverages graphon theory + Weisfeiler-Lehman hierarchy.
  - *Punchline*: transfer is provably bounded by the **spectral distance** between source and target graphons.
  - Explains pattern 3 above: similar-spectra mixtures transfer; very different ones don't.

---

## Datasets & benchmarks (Section 9 — the most practical part)

- **Node-level**: Cora · CiteSeer · PubMed · ogbn-{arxiv, products, papers100M} · Reddit · Flickr.
- **Link-level**: ogbl-{ppa, collab, citation2} · FB15k-237 · WN18RR.
- **Graph-level**: MoleculeNet (BBBP, BACE, ToxCast …) · ogbg-{molhiv, ppa} · PROTEINS · ENZYMES.
- **Cross-domain GFM benchmarks**: **TAG-Bench**, **GFM-Bench**, **GLBench** — candidate "ImageNet of graphs".

> Survey explicitly flags **pretrain/eval leakage** as a real, unresolved problem.

---

## Five open problems

1. **Scalability** — universal GFMs cap at ~10 M nodes; the web is 10⁴× bigger.
2. **Data scarcity** — no Common Crawl of graphs.
3. **Evaluation** — pretrain/eval leakage; we need GFM-Bench done right.
4. **Better utilization** — agentic systems, RAG, code intelligence.
5. **Theory** — beyond graphons to heterogeneous and temporal graphs.

> *My take*: (2) + (3) are the **actual bottleneck**, not architectures.

---

## My reproduction — 2×2 ablation on Cora

**Setup**: Cora · public split (140/500/1000) · 2-layer model · 5 seeds · MPS · ~3 min total.

| Model | Features | Test acc | What it isolates |
|---|---|---|---|
| MLP | BoW (1 433-dim) | 56.7 % | Features alone |
| **GCN** | **BoW (1 433-dim)** | **80.8 %** | **+24 pp from graph structure** |
| MLP | LLM-verbalized (384-dim) | 30.5 % | Anonymous-token LM features have no signal |
| GCN | LLM-verbalized (384-dim) | 32.8 % | Structure helps (+2 pp) but can't rescue bad features |

Two honest take-aways: **structure +24 pp**; **LM-as-encoder needs real text** (Pattern 1).

---

## Reproduction — visualized

![h:460px](../figures/fig7_reproduction_results.png)

*Bars: mean test accuracy ± std over 5 seeds. Graph structure is the biggest single lever.*

---

## Companion 2025 surveys I cross-referenced

- *Towards Graph Foundation Models: A Survey and Beyond* — Liu et al., **TPAMI 2025**.
- *Graph Foundation Models for Recommendation: A Comprehensive Survey* — arXiv:2502.08346.
- *A Survey of Large Language Models for Graphs* — Ren et al., 2024–2025.
- *Position: Graph Foundation Models are Already Here* — Mao et al., **ICML 2024**.
- *Graph Prompt Learning: A Comprehensive Survey and Beyond* — Sun et al.

> They all converge on Wang et al.'s modular framework — independent confirmation.

---

## Take-aways

1. **Backbone × Pretraining × Adaptation** is the right mental model.
2. The **three-tier taxonomy** is honest and well-organized.
3. **The bottleneck is data + benchmarks, not architectures.**

If you take **one paper** home from 2025 graph + LLM research — take this one.

---

## Resources

- 📄 **Paper**: arXiv:2505.15116
- 🗂 **Awesome list**: github.com/Zehong-Wang/Awesome-Foundation-Models-on-Graphs
- ✍️ **Medium article**: *(link in repo README)*
- 🎞 **YouTube video**: *(link in repo README)*
- 💻 **Reproducibility code**: `reproducibility/` in the GitHub repo
- ✅ **Teammate-review checklist**: `paper_review_checklist.md`

**Thank you!**

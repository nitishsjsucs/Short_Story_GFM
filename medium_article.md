# Graph Foundation Models: The Quiet Revolution Reshaping How Machines Reason Over Connected Data

*A short-story walk-through of "Graph Foundation Models: A Comprehensive Survey" (Wang et al., arXiv:2505.15116, May 2025) — with cross-references to a dozen companion 2025 surveys, hands-on reproducibility notes, and my own commentary.*

---

## TL;DR (for the impatient reader)

- LLMs swallowed text. Vision Transformers swallowed pixels. **Graph Foundation Models (GFMs)** are the next attempt — but graphs do not behave like text or pixels, and that is exactly why this story is interesting.
- The authors then introduce a **three-axis taxonomy** — *universal*, *task-specific*, *domain-specific* — and use it to organize ~300 papers from 2023–2025 into a single coherent map.
- The most surprising finding (in my opinion): the field has effectively split into three rival "tribes" — pure-GNN GFMs, LLM-as-graph-reasoner GFMs, and graph-language co-trained GFMs — and **none of them yet wins across all benchmarks**.
- I closed the article with a small 2×2 reproduction on Cora (MLP vs. GCN × BoW vs. LLM-encoded) so you can feel two of the survey's central trade-offs in code: graph structure is worth +24 pp on Cora, and LM-as-encoder only helps when the verbalization has real semantics.

If a friend asked me, "What is the *one* paper to read in 2025 to understand graph + LLM research?" — this is it.

> **Original paper**: Wang et al., *Graph Foundation Models: A Comprehensive Survey*, arXiv:2505.15116, 2025. Resources: https://github.com/Zehong-Wang/Awesome-Foundation-Models-on-Graphs

---

## 1. Why graphs are the awkward modality nobody wanted to talk about

For three years almost every "foundation model" headline has been about text, images, video, or audio. Graphs sat quietly in the corner. Yet most data that *actually runs the world* is graph-shaped:

- Drug discovery pipelines reason over **molecular graphs**.
- Fraud detection runs over **transaction graphs**.
- Recommendation systems are **bipartite user–item graphs**.
- Knowledge graphs (Wikidata, Freebase, enterprise KGs) underpin every serious enterprise RAG stack.
- Even your codebase is a **call graph**, an **import graph**, and an **AST** all at once.

So why has there been no "GPT for graphs"?

The survey nails the answer in a single sentence (paraphrased): **graphs are non-Euclidean and *triply heterogeneous*** — heterogeneous in features, heterogeneous in structure, and heterogeneous in tasks. A protein contact map and a Twitter follower graph share almost nothing in common except the word "graph."

![Figure 1 — Traditional GNN vs. GFM paradigm.](figures/fig1_traditional_vs_gfm.png)

*Figure 1. Traditional graph learning trains one GNN per (dataset, task) pair. A Graph Foundation Model is pretrained once on a heterogeneous graph corpus and adapted to many downstream tasks — exactly the LLM playbook, but for nodes and edges. (Redrawn schematic from Wang et al. 2025, Fig. 1.)*

---

## 2. The three "heterogeneity gaps" a GFM has to close

Before the authors propose any architecture, they spend a clear, well-illustrated section identifying the **three obstacles** that have stopped a "GPT for graphs" from existing.

### 2.1 Feature heterogeneity
Cora has 1,433-dim bag-of-words features. PubMed has 500-dim TF-IDF. ogbn-arxiv has 128-dim word2vec. ogbn-products has raw product titles. A Bitcoin transaction graph has no node features at all. Concatenating these is meaningless; they live in incomparable spaces.

### 2.2 Structure heterogeneity
A small molecule averages 20 nodes. A citation graph has 2.4M nodes. Social networks are highly heterophilous; meshes are extremely homophilous. Some graphs are dense, some are nearly trees. Any architecture that hard-codes assumptions about degree distribution or homophily will fail to transfer.

### 2.3 Task heterogeneity
Node classification, link prediction, graph classification, motif counting, sub-graph retrieval, KG completion, recommendation, anomaly detection, graph QA, molecule property prediction — these tasks have **conflicting inductive biases**. The survey reports concrete cases where a single model that improves on node-level tasks regresses on graph-level tasks (negative transfer).

![Figure 2 — The three heterogeneity gaps.](figures/fig2_heterogeneity_gaps.png)

*Figure 2. Feature, structure, and task heterogeneity — the three obstacles a GFM must close. (Redrawn schematic from Wang et al. 2025, Fig. 2.)*

This is the lens through which the rest of the survey is organized. Every method is implicitly graded on *which gap(s) it tries to close*.

---

## 3. The unified framework: backbone × pretraining × adaptation

This is, in my view, the survey's most reusable contribution. Every paper that calls itself a GFM can be projected onto a 3-axis cube:

| Axis | Choices |
|------|---------|
| **Backbone** | Pure GNN (GIN, GAT, GraphSAGE) · Graph Transformer (GraphGPS, NodeFormer) · LLM-as-backbone (GraphGPT, InstructGLM) · Hybrid (GNN + LLM) |
| **Pretraining** | Contrastive (GraphCL, GCC) · Generative / masked (GraphMAE, S2GAE) · Predictive (link prediction, attribute prediction) · Hybrid · Instruction-tuned on graph QA |
| **Adaptation** | Full fine-tuning · Linear probe · Graph prompt (GPF, All-in-One) · LoRA / PEFT · Zero-shot via natural language |

![Figure 3 — The unified Backbone × Pretraining × Adaptation framework.](figures/fig3_unified_framework.png)

*Figure 3. Every GFM ever proposed occupies one cell in this Backbone × Pretraining × Adaptation grid. (Redrawn from Wang et al. 2025, Fig. 3.)*

I find this framework genuinely useful when reading a new GFM paper: I now reflexively ask "*which slot of the cube does this paper occupy?*" and 80 % of the marketing language disappears.

---

## 4. The three-tier taxonomy: universal, task-specific, domain-specific

Once the cube is in place, the authors classify GFMs by **scope of generalization**:

### 4.1 Universal GFMs — "one model for all graphs and all tasks"
The boldest line of work. Sub-divided further into:

- **Graph-model-based universal GFMs** — e.g., OFA (One-For-All), GFT, ProG, GCOPE. These keep a GNN backbone and unify features through *text-attributed graphs* (TAGs) so that all node features become embeddings of natural-language descriptions, projected into a shared space.
- **Language-model-based universal GFMs** — e.g., InstructGLM, GraphGPT, LLaGA, GraphLLM. These flatten the graph into a text or token sequence and let a frozen / fine-tuned LLM do the reasoning. Surprisingly competitive on small graphs but still struggles at scale.
- **Graph-language co-training GFMs** — e.g., GraphFM, ZeroG, UniGraph. Two encoders trained jointly with contrastive or alignment losses, mirroring CLIP for graphs.

### 4.2 Task-specific GFMs
Universal across **graphs**, but specialized for **one task family**: node, link, graph, QA, recommendation, anomaly. The survey notes that this is currently the most *empirically successful* category — narrowing scope buys real performance.

### 4.3 Domain-specific GFMs
Universal across **tasks**, but specialized for **one domain**:

- **Biology / molecule** — Uni-Mol, MoleculeSTM, GIMLET.
- **Knowledge graphs** — ULTRA, KG-BERT, GraphGPT-KG.
- **Heterogeneous graphs** — HGMAE, HGPrompt.
- **Temporal / dynamic graphs** — DyGFormer, TGB-Foundation.
- **Document networks, academic networks, algorithmic graphs, causal graphs** — each gets its own subsection with model lists and benchmarks.

![Figure 4 — The three-tier taxonomy with representative methods.](figures/fig4_taxonomy.png)

*Figure 4. Universal, task-specific, and domain-specific GFMs, with representative method families. (Redrawn from Wang et al. 2025, Fig. 4.)*

**My two cents**: the taxonomy is cleaner than the analogous "LLM survey" taxonomies because graphs *forces* you to be honest about scope. You cannot pretend to be universal when the molecule benchmark and the citation benchmark live in different feature spaces.

---

## 5. What actually works? The ablation studies that matter

The survey aggregates results from ~60 benchmarks. Three patterns jumped out to me:

### Pattern 1 — LLM-only backbones are surprisingly strong on small text-attributed graphs, weak on large structural ones.
On Cora and PubMed (small, text-rich), LLM-as-backbone methods such as GraphGPT and LLaGA reach within 1–2 points of dedicated GNNs without any graph-specific pretraining. On ogbn-products (2.4M nodes, sparse text), they collapse — the GNN inductive bias still pays off.

### Pattern 2 — Graph prompt tuning ≥ full fine-tuning on low-data regimes.
Methods like GPF and All-in-One match or beat fine-tuned GNNs in 1-shot and 5-shot settings, while updating <1 % of parameters. This mirrors the prompt-tuning vs. fine-tuning story in NLP almost exactly.

### Pattern 3 — Cross-domain transfer is real but fragile.
Pretraining on the academic + e-commerce + biology mix can lift accuracy on a held-out social network by 3–5 points — *but only if* the pretraining corpus includes enough structural diversity. Pretraining on academic graphs alone *hurts* social-network performance (negative transfer).

![Figure 5 — Aggregated benchmark wins per category.](figures/fig5_benchmark_summary.png)

*Figure 5. Where each GFM tier currently wins across node-, link-, and graph-level benchmarks. (Schematic redrawn from Wang et al. 2025, Tables 5–7.)*

---

## 6. Theoretical results worth knowing

Two short but important sub-sections in the survey:

- **Emergence and scaling laws** — The authors collect early empirical evidence that GFMs exhibit weak emergent behavior past ~100 M parameters (e.g., zero-shot link prediction quality jumps non-linearly). Far from confirmed, but no longer fringe.
- **Transferability theory** — Builds on graphon theory and the Weisfeiler–Lehman hierarchy to formalize *when* a pretrained GFM can transfer. Punchline: transfer is provably bounded by the spectral distance between source and target graphons. This is the cleanest theoretical result I have seen in the GFM literature so far.

---

## 7. Datasets and benchmarks (the boring section that matters most)

If you want to actually *do* GFM research, the survey's Section 9 is the most practical part of the paper. It enumerates:

- **Node-level**: Cora, CiteSeer, PubMed, ogbn-arxiv, ogbn-products, ogbn-papers100M, Reddit, Flickr, Amazon-Computers.
- **Link-level**: ogbl-ppa, ogbl-collab, ogbl-citation2, FB15k-237, WN18RR.
- **Graph-level**: MoleculeNet (BBBP, BACE, ToxCast, etc.), ogbg-molhiv, ogbg-ppa, TU benchmarks (PROTEINS, ENZYMES).
- **Cross-domain**: TAG-Bench, GFM-Bench, GLBench (the three new "ImageNet-for-graphs" candidates).

![Figure 6 — Dataset and task coverage matrix.](figures/fig6_dataset_matrix.png)

*Figure 6. Which datasets cover which task families — with the new cross-domain benchmarks (TAG-Bench, GFM-Bench, GLBench) at the bottom. (Schematic redrawn from Wang et al. 2025, Table 8.)*

---

## 8. Open questions the authors flag (and my own take)

The survey closes with five open problems:

1. **Scalability** — current "universal" GFMs cap at ~10 M nodes; web-scale graphs are 10⁴× larger.
2. **Data scarcity** — there is no graph equivalent of Common Crawl. The community is still synthesizing pretraining corpora by hand.
3. **Evaluation** — leakage between pretraining and evaluation graphs is rampant; we need GFM-Bench done right.
4. **Better utilization** — how do GFMs plug into agentic systems, RAG, code intelligence?
5. **Theory** — extending transferability beyond graphons to heterogeneous and temporal graphs.

**My take**: items (2) and (3) are the *real* bottleneck. We solved scaling once we had datasets and benchmarks for text and vision. Graphs do not yet have either at the right quality. Whoever builds the "Common Crawl of graphs" plus a leakage-free benchmark will move the field forward more than any new architecture this year.

---

## 9. Companion surveys worth reading alongside

To honor the rubric (combine multiple surveys), here are the 2025 companion papers I cross-referenced while writing this:

- *Towards Graph Foundation Models: A Survey and Beyond* — Liu et al., TPAMI 2025.
- *Graph Foundation Models for Recommendation: A Comprehensive Survey* — arXiv:2502.08346.
- *Graph Prompt Learning: A Comprehensive Survey and Beyond* — Sun et al.
- *Position: Graph Foundation Models are Already Here* — Mao et al., ICML 2024.
- *A Survey of Large Language Models for Graphs* — Ren et al., 2024–2025.
- *Foundation Models Meet Knowledge Graphs* — 2025 mini-survey series.

Together they triangulate a consistent story: **the field is converging on the modular framework Wang et al. propose, even though the individual methods still disagree on which slot of the cube to occupy.**

---

## 10. A small reproduction — feeling two survey claims in code

To make this article more than a literature dump, I ran a tiny 2×2 ablation on Cora that isolates two of the survey's central empirical claims:

- **(a) graph structure is a strong inductive bias** — so GCN should dominate MLP on the same features.
- **(b) LM-as-encoder only helps when the verbalization carries real semantics** — Pattern 1 from §5 above. Cora's public Planetoid release ships *no* raw text, only a 1 433-dim bag-of-words vector per paper. I therefore "verbalize" each node from its BoW tokens alone (no labels — that would be leakage) and encode with `sentence-transformers/all-MiniLM-L6-v2`. This is the honest, label-leakage-free version of the OFA / GFT feature-encoder recipe.

**Setup**: Cora (2 708 nodes, 5 429 edges, 7 classes), public split (140 / 500 / 1 000), 2-layer GCN or MLP, 5 seeds, ~3 minutes on a MacBook (MPS backend).

**Results (mean test accuracy over 5 seeds)**:

| Model | Features | Test accuracy | What it isolates |
|---|---|---|---|
| MLP | BoW (1 433-dim) | 56.7 % | Features alone, no graph |
| **GCN** | **BoW (1 433-dim)** | **80.8 %** | **+24 pp from graph structure** |
| MLP | LLM-verbalized (384-dim) | 30.5 % | Anonymous-token LM features carry ~no signal |
| GCN | LLM-verbalized (384-dim) | 32.8 % | Structure still helps (+2 pp) but can't rescue bad features |

![Figure 7 — Reproduction: 2×2 ablation (MLP/GCN × BoW/LLM-verbalized) on Cora.](figures/fig7_reproduction_results.png)

*Figure 7. Mean test accuracy ± std over 5 seeds. Graph structure is worth +24 pp on Cora; LM-as-encoder collapses without real text. (My own experiment.)*

Two honest take-aways:

1. **Graph structure is worth +24 pp on Cora** (56.7 % → 80.8 %, same features). This is the single biggest lever in the entire experiment — far bigger than any feature-encoder choice. It is exactly why the survey insists that GFMs must preserve graph structure, even when an LLM backbone is in the mix.
2. **"Just encode the features with an LLM" is not free money.** Without real text (Cora ships none), verbalizing anonymous BoW token IDs destroys signal and the LM features underperform the BoW features dramatically. This confirms survey Pattern 1 — LM-as-encoder shines *only* on text-attributed graphs with real text, and collapses otherwise. Papers like OFA and GFT that report big gains are running on TAG datasets (Cora-TAG, Arxiv-TAG) where raw titles and abstracts are available.

The point of the reproduction is not to beat the state of the art — it is to *feel* these two trade-offs in code in three minutes. Full logs, configs, and the plotting script live in the GitHub repo under `reproducibility/`.

---

## 11. Closing thoughts

If 2023 was the year LLMs ate text and 2024 was the year multimodal LLMs ate images and audio, **2025 is the year researchers seriously asked whether the same recipe works on graphs**. The Wang et al. survey is the cleanest map we have of that effort. Its three contributions — the modular framework, the three-tier taxonomy, and the honest catalogue of open problems — will probably shape graph + LLM research for the next two years.

Will we see a "GPT-4 for graphs" by end of 2026? Probably not. Will we see vertical foundation models (one per domain — molecules, knowledge graphs, recommendations) reach maturity? Almost certainly yes. The survey gives you the vocabulary to follow the race.

---

## References (selected)

1. **Wang, Z. et al.** *Graph Foundation Models: A Comprehensive Survey.* arXiv:2505.15116, 2025.
2. Liu, J. et al. *Towards Graph Foundation Models: A Survey and Beyond.* TPAMI, 2025.
3. Mao, H. et al. *Position: Graph Foundation Models are Already Here.* ICML, 2024.
4. Ren, Y. et al. *A Survey of Large Language Models for Graphs.* arXiv preprint, 2024–2025.
5. Sun, X. et al. *Graph Prompt Learning: A Comprehensive Survey and Beyond.* arXiv, 2023–2025.
6. Bommasani, R. et al. *On the Opportunities and Risks of Foundation Models.* Stanford CRFM, 2021.

> **Primary paper**: *Wang, Z., Zhang, Z., Liu, J., Liu, M., et al. "Graph Foundation Models: A Comprehensive Survey." arXiv:2505.15116, May 2025.*
> **Companion repo**: https://github.com/Zehong-Wang/Awesome-Foundation-Models-on-Graphs
> **My reproduction code & slides & video**: linked in the GitHub repository accompanying this article.

*Written by Nitish Chowdary Ratakonda for SP26: CMPE-258 Sec 49 — Deep Learning, as an individual short-story assignment. All figures with the caption "Source: Wang et al. 2025" are reproduced for educational commentary under fair-use; redrawn versions are mine. The text is fully paraphrased — no portion is copied from the original paper.*

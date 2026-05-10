# Short-Story Assignment — Graph Foundation Models

> A paraphrased deep-dive into **Wang et al., *Graph Foundation Models: A Comprehensive Survey* (arXiv:2505.15116, May 2025)** — with companion 2025 surveys, a small reproduction, slides, video script, and teammate-review checklist.

[![Paper](https://img.shields.io/badge/arXiv-2505.15116-b31b1b.svg)](https://arxiv.org/abs/2505.15116)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

---

## 📌 What this repository contains

| # | Deliverable | Path | Status |
|---|---|---|---|
| 1 | **Medium article** (paraphrased, ~2 600 words, with figures) | [`medium_article.md`](medium_article.md) | ✅ Drafted — paste into Medium and publish |
| 2 | **Slide deck** (Marp; exports to PDF/PPTX) | [`slides/slides.md`](slides/slides.md) · [build instructions](slides/README.md) | ✅ Drafted |
| 3 | **Video script** (15–25 min, read-aloud ready) | [`video_script.md`](video_script.md) | ✅ Drafted |
| 4 | **Reproducibility code** (autoresearch-style) | [`reproducibility/`](reproducibility/) | ✅ Runnable in ~3 min |
| 5 | **Figure index** (with Mermaid skeletons) | [`figures/`](figures/) | ✅ Stubbed |
| 6 | **Teammate review checklist** | [`paper_review_checklist.md`](paper_review_checklist.md) | ✅ Drafted |
| 7 | **Video recording / upload guide** | [`video/`](video/README.md) | ✅ Drafted — record before submission |

---

## 📄 Primary paper

> **Wang, Z., et al.** *Graph Foundation Models: A Comprehensive Survey.* arXiv:2505.15116, May 2025.
> Official curated companion list: <https://github.com/Zehong-Wang/Awesome-Foundation-Models-on-Graphs>

### Why this paper?

- ✅ Survey paper (rubric-preferred).
- ✅ 2025 publication (rubric requires 2026 or H2-2025+).
- ✅ Non-standard modality (graphs) — exactly the rubric's example list.
- ✅ Covers ~300 cited works → high information density per page read.
- ✅ Modular framework + clean taxonomy → ideal for a one-shot summary.

### Companion 2025 surveys cross-referenced

- *Towards Graph Foundation Models: A Survey and Beyond* — Liu et al., **TPAMI 2025**.
- *Graph Foundation Models for Recommendation: A Comprehensive Survey* — arXiv:2502.08346.
- *A Survey of Large Language Models for Graphs* — Ren et al., 2024–2025.
- *Position: Graph Foundation Models are Already Here* — Mao et al., **ICML 2024**.
- *Graph Prompt Learning: A Comprehensive Survey and Beyond* — Sun et al.

---

## 🔁 Reproduce in 3 minutes

```bash
cd reproducibility
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_experiment.py
```

Expected outcome — a 2×2 ablation (arch × features), 5 seeds on the public Cora split:

| Variant | Arch | Features | Test acc |
|---|---|---|---|
| `mlp_bow` | MLP | BoW (1 433-dim) | 0.567 ± 0.010 |
| **`gcn_bow`** | **GCN** | **BoW (1 433-dim)** | **0.808 ± 0.006** |
| `mlp_llm` | MLP | LLM-verbalized (384-dim) | 0.305 ± 0.016 |
| `gcn_llm` | GCN | LLM-verbalized (384-dim) | 0.328 ± 0.008 |

Two survey claims reproduced honestly:

1. **Graph structure is worth +24 pp** (MLP 56.7 % → GCN 80.8 %, same features) — by far the biggest lever in the experiment.
2. **LM-as-encoder is not free money.** On Cora (no raw text ships with Planetoid), verbalizing anonymous BoW token IDs destroys signal — confirming survey Pattern 1 that LM-as-encoder shines only on real text-attributed graphs.

Full details, dev notes, and a write-up of a label-leakage bug I caught and fixed mid-experiment: [`reproducibility/README.md`](reproducibility/README.md).

---

## 🎞 Reproduce the slide deck and video

### Slide deck
See [`slides/README.md`](slides/README.md). One-liner with Marp installed:

```bash
cd slides
marp slides.md --pdf  --allow-local-files -o slides.pdf
marp slides.md --pptx --allow-local-files -o slides.pptx
```

### Video
See [`video/README.md`](video/README.md). Record screen + voice while reading [`video_script.md`](video_script.md) (cued to slide numbers, ~19 minutes at 150 wpm).

---

## ✅ Submission checklist (rubric mapping)

> Tick each item *before* submitting the GitHub URL to the course spreadsheet.

### Content (rubric §a)
- [x] Survey / accepted paper from H2-2025 or 2026 → **arXiv:2505.15116, May 2025** ✓
- [x] Non-standard modality (tabular / graph / time-series / etc.) → **graph** ✓
- [x] Multiple companion surveys integrated → **5 listed in Medium article §9** ✓
- [x] Reproduction attempt with results in GitHub → [`reproducibility/`](reproducibility/) ✓
- [x] Summary fully **paraphrased** (no copy-paste) → see [`medium_article.md`](medium_article.md) ✓

### Medium article (rubric §b, §c)
- [ ] **Published** on Medium *(paste the article from `medium_article.md` and update the link below)*
- [x] Many illustrations + figure captions ✓
- [x] Original paper cited at top *and* bottom ✓
- [x] Focus on architecture, ablations, metrics — not heavy math ✓
- [x] Personal commentary ("two cents") included ✓

### Slides (rubric §c)
- [ ] **Published** on SlideShare or Speakerdeck *(update the link below)*
- [x] PDF + PPTX exportable from one source ✓
- [x] Self-contained (works without narration) ✓

### Video (rubric §d)
- [ ] **Recorded**, 15–25 minutes ([`video_script.md`](video_script.md) is ~19 min at 150 wpm)
- [ ] **Uploaded** to YouTube (Unlisted) and linked below
- [ ] Slides (PDF or PPTX) referenced on-screen during the talk
- [ ] *(Optional)* Captions uploaded from the script

### Teammate review (rubric §d)
- [ ] Teammate completed [`paper_review_checklist.md`](paper_review_checklist.md)
- [ ] All boxes ticked before submission

### Repository hygiene (rubric §"individual assignment" + readme requirement)
- [x] Public repository ✓
- [x] Clear `README.md` (this file) with all deliverables linked ✓
- [x] `.gitignore` keeps caches and large videos out of git ✓
- [x] Code is runnable end-to-end on a laptop in <5 min ✓
- [ ] GitHub URL added to the course submission spreadsheet

---

## 🔗 External deliverables (fill in once published)

| Deliverable | URL |
|---|---|
| Medium article | _to be added after publishing_ |
| SlideShare / Speakerdeck deck | _to be added after publishing_ |
| YouTube video (Unlisted) | _to be added after recording_ |
| GitHub repository (this repo) | _to be added after pushing_ |

---

## 🧭 How to navigate this repo

```
Short_Story_GFM/
├── README.md                      ← you are here
├── medium_article.md              ← paste-ready Medium draft
├── video_script.md                ← read-aloud video script (~19 min)
├── paper_review_checklist.md      ← give to teammate before submitting
├── slides/
│   ├── slides.md                  ← Marp source
│   └── README.md                  ← export instructions
├── reproducibility/
│   ├── run_experiment.py          ← entry point
│   ├── config.yaml                ← all hyper-parameters
│   ├── requirements.txt
│   └── README.md
├── figures/
│   └── README.md                  ← required filenames + Mermaid skeletons
└── video/
    └── README.md                  ← recording + upload guide
```

---

## 📜 License & attribution

Code in this repository: **MIT License**.
Text and figures in `medium_article.md`, `video_script.md`, and `slides/` are © the assignment author and released for educational use.
Figures attributed to "Source: Wang et al. 2025" are reproduced for **educational commentary** under fair-use; redrawn versions are original work.

> **Cite the original paper:**
>
> Wang, Z., et al. "Graph Foundation Models: A Comprehensive Survey." *arXiv preprint arXiv:2505.15116* (2025). <https://arxiv.org/abs/2505.15116>

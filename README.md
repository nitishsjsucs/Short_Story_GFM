# Short story: Graph Foundation Models

A student write-up **about a paper I did not write**: *Graph Foundation Models: A
Comprehensive Survey*, by Zehong Wang, Zheyuan Zhang, Jiawei Liu, Meng Liu and co-authors
(arXiv:2505.15116, May 2025). The survey is theirs; the article, slides, figures and the
small Cora experiment in this repository are my paraphrase and commentary on it.

Paper: <https://arxiv.org/abs/2505.15116> · Authors' companion reading list:
<https://github.com/Zehong-Wang/Awesome-Foundation-Models-on-Graphs>

Write-up: [Medium article](https://medium.com/p/b75956bc7a18) ·
[video walkthrough](https://youtu.be/mf2mTjHSbF4)

## What's here

- `medium_article.md` — the write-up, ~2,650 words, paraphrasing the survey's framework
  (Backbone x Pretraining x Adaptation), its three-tier taxonomy, and its open problems.
- `slides/slides.md` — 18-slide Marp deck, exported to `slides.pdf` and `slides.pptx`.
- `figures/generate_figures.py` — matplotlib script that draws figures 1-6. They are my own
  diagrams of the survey's ideas, not scans or copies of the paper's artwork.
- `reproducibility/run_experiment.py` — a 2x2 ablation on Cora (MLP vs. GCN, bag-of-words
  vs. sentence-transformer features), 5 seeds each, with `config.yaml` holding every
  hyper-parameter. Committed outputs live in `reproducibility/results/`.

## Running the experiment

```bash
cd reproducibility
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # torch 2.3.1, torch-geometric 2.5.3, sentence-transformers
python run_experiment.py
```

It downloads Planetoid Cora into `reproducibility/data/`, downloads the
`sentence-transformers/all-MiniLM-L6-v2` checkpoint, and writes `results.json`,
`results.csv` and `comparison.png` into `reproducibility/results/`. About three minutes on
a laptop; no API keys or paid services. Figures 1-6 regenerate separately with
`python figures/generate_figures.py` (matplotlib and numpy only).

Measured test accuracy, mean +/- std over seeds 0-4 on the public split:

| Variant | Architecture | Features | Test accuracy |
|---|---|---|---|
| `mlp_bow` | MLP | bag-of-words (1433-d) | 0.567 +/- 0.010 |
| `gcn_bow` | GCN | bag-of-words (1433-d) | 0.808 +/- 0.006 |
| `mlp_llm` | MLP | MiniLM-encoded (384-d) | 0.305 +/- 0.016 |
| `gcn_llm` | GCN | MiniLM-encoded (384-d) | 0.328 +/- 0.008 |

Two things come out of that. Adding the graph is worth about 24 points on identical
features, and encoding features through a sentence transformer *hurts* here — Planetoid
Cora ships no raw text, so the verbalization is built from anonymous bag-of-words token IDs
and carries little meaning. `reproducibility/README.md` records an earlier draft that
leaked class names into the verbalization and scored ~94%; the committed version does not
do that.

## Course context

SP26 CMPE-258 Sec 49 (Deep Learning) at SJSU — the individual short-story assignment, where
the task is to read a recent paper and re-present it. Author: Nitish Chowdary Ratakonda.

## Attribution

All ideas, taxonomy, theory and the benchmark catalogue summarized here belong to Wang et
al. Cite the survey, not this repository:

```bibtex
@article{wang2025gfmsurvey,
  title  = {Graph Foundation Models: A Comprehensive Survey},
  author = {Wang, Zehong and Zhang, Zheyuan and Liu, Jiawei and Liu, Meng and others},
  journal= {arXiv preprint arXiv:2505.15116},
  year   = {2025},
  url    = {https://arxiv.org/abs/2505.15116}
}
```

The experiment uses Planetoid Cora (Sen et al., 2008; McCallum et al., 2000) via PyTorch
Geometric, and the `all-MiniLM-L6-v2` checkpoint from sentence-transformers. Code in this
repository is MIT licensed (see `LICENSE`); the prose and figures are mine and are shared
for educational use.

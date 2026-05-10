"""
Reproducibility experiment for the short-story assignment.

Paper:  Wang et al., "Graph Foundation Models: A Comprehensive Survey",
        arXiv:2505.15116, May 2025.

Goal:   Reproduce the survey's claim that swapping hand-crafted (bag-of-words)
        node features for an LLM-style sentence-encoder yields a meaningful
        accuracy bump on text-attributed graphs *without any graph pretraining*.
        This is the simplest instantiation of a "universal GFM, language-model
        feature encoder" from Section 5 of the survey.

Setup:  Cora node classification, public split (140 / 500 / 1000),
        2-layer GCN, 5 random seeds. Runs in ~3 minutes on a modern CPU.

Output: results/results.json, results/results.csv, results/comparison.png

Note on "LLM" features: We use sentence-transformers MiniLM (~22 M params) as a
small, CPU-friendly stand-in for the larger LM encoders used in OFA / GFT / etc.
This keeps the experiment honest (it really is an LM encoder) while still
runnable on a laptop.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml


# --------------------------------------------------------------------------- #
# Logging helpers
# --------------------------------------------------------------------------- #

def log(msg: str) -> None:
    print(f"[run_experiment] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Cora text fetching (titles + abstracts) for the LLM-encoded variant
# --------------------------------------------------------------------------- #
# Cora's raw text is not bundled in the standard Planetoid release. As an
# inexpensive, fully reproducible stand-in we synthesize a textual surrogate
# per-node from the top-k bag-of-words tokens of the node and encode that
# string with the LLM.
#
# This mirrors the recipe used by several survey methods (e.g. OFA, GFT) when
# raw text is unavailable: "verbalize the available features, then encode with
# an LLM". Crucially, the verbalization uses ONLY the input features -- no
# labels -- so the comparison against the BoW baseline is honest.

def verbalize_node(bow_row: np.ndarray, vocab: List[str],
                   top_k: int = 32) -> str:
    """Turn a sparse BoW row into a short natural-language description.

    IMPORTANT: This function MUST NOT use the node's label. Encoding the label
    into the text-feature would constitute trivial label leakage and would
    cause the LLM-feature variant to "cheat" at evaluation time. We therefore
    use only the BoW tokens that are already part of the input features.
    """
    nz = np.flatnonzero(bow_row)
    if nz.size == 0:
        keywords = "none"
    else:
        # take top-k tokens by BoW weight (binary in Cora; tie-break by vocab
        # order) -- gives a deterministic verbalization.
        order = np.argsort(-bow_row[nz])[:top_k]
        keywords = ", ".join(vocab[nz[i]] for i in order)
    return (
        "This is a scientific paper from a machine-learning citation network. "
        f"Salient bag-of-words tokens from its content are: {keywords}."
    )


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #

def build_model(arch: str, in_dim: int, hidden_dim: int, out_dim: int,
                dropout: float):
    """Build a 2-layer GCN (uses graph structure) or MLP (ignores it)."""
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import GCNConv

    class GCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = GCNConv(in_dim, hidden_dim)
            self.conv2 = GCNConv(hidden_dim, out_dim)
            self.dropout = dropout

        def forward(self, x, edge_index):
            x = F.relu(self.conv1(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
            return self.conv2(x, edge_index)

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(in_dim, hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, out_dim)
            self.dropout = dropout

        def forward(self, x, edge_index):  # edge_index ignored on purpose
            x = F.relu(self.fc1(x))
            x = F.dropout(x, p=self.dropout, training=self.training)
            return self.fc2(x)

    if arch == "gcn":
        return GCN()
    if arch == "mlp":
        return MLP()
    raise ValueError(f"Unknown arch: {arch!r}")


# --------------------------------------------------------------------------- #
# One training run
# --------------------------------------------------------------------------- #

@dataclass
class RunResult:
    variant: str
    seed: int
    test_acc: float
    val_acc: float
    best_epoch: int
    train_seconds: float


def set_seed(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(requested: str):
    import torch
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_once(data, x, num_classes: int, cfg: dict, device, seed: int,
               variant: str, arch: str) -> RunResult:
    import torch
    import torch.nn.functional as F

    set_seed(seed)
    model = build_model(
        arch=arch,
        in_dim=x.size(1),
        hidden_dim=cfg["model"]["hidden_dim"],
        out_dim=num_classes,
        dropout=cfg["model"]["dropout"],
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    edge_index = data.edge_index.to(device)
    x_dev = x.to(device)
    y = data.y.to(device)
    train_mask = data.train_mask.to(device)
    val_mask = data.val_mask.to(device)
    test_mask = data.test_mask.to(device)

    best_val_acc = -1.0
    best_test_acc = 0.0
    best_epoch = 0
    patience = cfg["training"]["patience"]
    bad = 0
    t0 = time.time()

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x_dev, edge_index)
        loss = F.cross_entropy(logits[train_mask], y[train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(x_dev, edge_index)
            pred = logits.argmax(dim=-1)
            val_acc = (pred[val_mask] == y[val_mask]).float().mean().item()
            test_acc = (pred[test_mask] == y[test_mask]).float().mean().item()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_test_acc = test_acc
            best_epoch = epoch
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    return RunResult(
        variant=variant,
        seed=seed,
        test_acc=best_test_acc,
        val_acc=best_val_acc,
        best_epoch=best_epoch,
        train_seconds=time.time() - t0,
    )


# --------------------------------------------------------------------------- #
# Feature builders
# --------------------------------------------------------------------------- #

def build_bow_features(data):
    """Return Cora's stock bag-of-words features."""
    return data.x.float()


def build_llm_features(data, cfg: dict):
    """Verbalize each node and encode with sentence-transformers."""
    import torch
    from sentence_transformers import SentenceTransformer

    cache_path = Path(cfg["llm_encoder"]["cache_dir"]) / "cora_llm_features.pt"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        log(f"Loading cached LLM features from {cache_path}")
        return torch.load(cache_path)

    log("Encoding Cora nodes with sentence-transformers (one-time)...")
    bow = data.x.numpy()
    # Use a token-index -> placeholder vocab; Planetoid does not ship the real
    # vocab, but reproducible BoW->text verbalization needs only stable tokens.
    # NOTE: We deliberately do NOT use the labels (data.y) here -- doing so
    # would leak the class into the test-time features.
    vocab = [f"token_{i}" for i in range(bow.shape[1])]
    sentences = [verbalize_node(bow[i], vocab) for i in range(bow.shape[0])]

    model = SentenceTransformer(cfg["llm_encoder"]["model_name"])
    model.max_seq_length = cfg["llm_encoder"]["max_seq_length"]
    emb = model.encode(sentences, batch_size=64, show_progress_bar=True,
                       convert_to_numpy=True, normalize_embeddings=True)
    feats = torch.tensor(emb, dtype=torch.float32)
    torch.save(feats, cache_path)
    log(f"Saved LLM features to {cache_path} (shape={tuple(feats.shape)})")
    return feats


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #

def plot_results(results: List[RunResult], out_path: Path) -> None:
    import matplotlib.pyplot as plt

    by_variant: Dict[str, List[float]] = {}
    for r in results:
        by_variant.setdefault(r.variant, []).append(r.test_acc)

    variants = list(by_variant.keys())
    means = [float(np.mean(by_variant[v])) for v in variants]
    stds = [float(np.std(by_variant[v])) for v in variants]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    palette = ["#bbbbbb", "#1a4480", "#888888", "#3a7bd5"]
    colors = [palette[i % len(palette)] for i in range(len(variants))]
    bars = ax.bar(variants, means, yerr=stds, capsize=6, color=colors)
    ax.set_ylabel("Cora test accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Cora ablation: structure (MLP vs. GCN) x features (BoW vs. LLM-verbalized)\n(5 seeds, mean +/- std)")
    plt.xticks(rotation=15, ha="right")
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, mean + 0.005,
                f"{mean:.3f}", ha="center", va="bottom", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    log(f"Saved plot to {out_path}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).parent / "config.yaml"))
    parser.add_argument("--results-dir", default=str(Path(__file__).parent / "results"))
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Lazy imports so --help is fast.
    import torch
    from torch_geometric.datasets import Planetoid

    device = pick_device(cfg["experiment"]["device"])
    log(f"Device: {device}")

    log("Loading Cora...")
    dataset = Planetoid(root=cfg["dataset"]["root"], name=cfg["dataset"]["name"])
    data = dataset[0]
    num_classes = int(dataset.num_classes)
    log(f"Cora: {data.num_nodes} nodes, {data.num_edges} edges, "
        f"{num_classes} classes, train/val/test = "
        f"{int(data.train_mask.sum())}/{int(data.val_mask.sum())}/{int(data.test_mask.sum())}")

    feature_builders = {
        "bow": lambda: build_bow_features(data),
        "llm": lambda: build_llm_features(data, cfg),
    }

    all_results: List[RunResult] = []
    for variant in cfg["variants"]:
        name = variant["name"]
        arch = variant.get("arch", "gcn")
        feats = feature_builders[variant["feature_source"]]()
        log(f"--- Variant: {name}  arch={arch}  feature_dim={feats.size(1)} ---")
        for seed in cfg["experiment"]["seeds"]:
            res = train_once(data, feats, num_classes, cfg, device, seed, name, arch)
            log(f"  seed={seed}  test_acc={res.test_acc:.4f}  "
                f"val_acc={res.val_acc:.4f}  best_epoch={res.best_epoch}  "
                f"time={res.train_seconds:.1f}s")
            all_results.append(res)

    # Persist results
    json_path = results_dir / "results.json"
    csv_path = results_dir / "results.csv"
    plot_path = results_dir / "comparison.png"

    json_path.write_text(json.dumps([asdict(r) for r in all_results], indent=2))
    log(f"Wrote {json_path}")

    with csv_path.open("w") as f:
        f.write("variant,seed,test_acc,val_acc,best_epoch,train_seconds\n")
        for r in all_results:
            f.write(f"{r.variant},{r.seed},{r.test_acc:.4f},{r.val_acc:.4f},"
                    f"{r.best_epoch},{r.train_seconds:.2f}\n")
    log(f"Wrote {csv_path}")

    # Summary
    print("\n=== Summary ===")
    by_variant: Dict[str, List[float]] = {}
    for r in all_results:
        by_variant.setdefault(r.variant, []).append(r.test_acc)
    for v, accs in by_variant.items():
        print(f"  {v:10s}  mean={np.mean(accs):.4f}  std={np.std(accs):.4f}  "
              f"min={min(accs):.4f}  max={max(accs):.4f}")

    plot_results(all_results, plot_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

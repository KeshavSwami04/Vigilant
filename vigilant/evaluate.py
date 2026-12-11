"""Reproducible offline evaluation for Vigilant on a multilabel-stratified split.

Evaluates on the full 159,571-row dataset split into 70% train / 15% val / 15% test
using iterative multilabel stratification (seed=42). If --max-train-rows is set,
only the training partition is subsampled (stratified); validation and test remain
the full held-out partitions.

Evaluates:
  - Baseline 1: Hashing + LogisticRegression (full exposure, Adam, l2=0.0)
  - Baseline 2: Hashing + LogisticRegression (matched max_neg_ratio=3 exposure)
  - Vigilant MultiLabelEnsemble with bow, tfidf, and hashing embedders
  - Individual base-learner diagnosis (ARF, HAT, LR vs. combined ensemble)
  - Validation-only threshold and max_neg_ratio sensitivity analysis

Usage (from repository root):
    python vigilant/evaluate.py --max-train-rows 25000 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from river import linear_model, optim

sys.path.insert(0, str(Path(__file__).resolve().parent))

from embeddings import EMBEDDERS
from models.ensemble import LABELS, MultiLabelEnsemble
from producer import resolve_train_csv

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / "outputs"


def _average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Compute step-function Average Precision (AP) without sklearn."""
    positives = int(y_true.sum())
    if positives == 0:
        return None
    order = np.argsort(-y_score, kind="mergesort")
    sorted_true = y_true[order]
    tp = np.cumsum(sorted_true)
    ranks = np.arange(1, len(sorted_true) + 1)
    precisions = tp / ranks
    return float((precisions * sorted_true).sum() / positives)


def compute_multilabel_metrics(
    y_true_rows: list[dict[str, int]],
    y_prob_rows: list[dict[str, float]],
    threshold: float = 0.5,
) -> dict:
    """Compute comprehensive multi-label classification metrics."""
    n = len(y_true_rows)
    y_true_mat = np.array([[r[l] for l in LABELS] for r in y_true_rows], dtype=int)
    y_prob_mat = np.array([[p[l] for l in LABELS] for p in y_prob_rows], dtype=float)
    y_pred_mat = (y_prob_mat >= threshold).astype(int)

    per_label: dict[str, dict] = {}
    f1s_all: list[float] = []
    f1s_supported: list[float] = []
    unsupported_labels: list[str] = []
    pr_aucs: list[float] = []  # Average Precision (AP) per supported label

    total_tp = total_fp = total_fn = total_tn = 0
    for idx, label in enumerate(LABELS):
        yt = y_true_mat[:, idx]
        yp = y_pred_mat[:, idx]
        ys = y_prob_mat[:, idx]
        support = int(yt.sum())

        tp = int(((yt == 1) & (yp == 1)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        tn = int(((yt == 0) & (yp == 0)).sum())

        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_tn += tn

        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        ap = _average_precision(yt, ys)

        f1s_all.append(f1)
        if support > 0:
            f1s_supported.append(f1)
        else:
            unsupported_labels.append(label)
        if ap is not None:
            pr_aucs.append(ap)

        per_label[label] = {
            "support": support,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "ap": round(ap, 4) if ap is not None else None,
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        }

    micro_prec = total_tp / max(total_tp + total_fp, 1)
    micro_rec = total_tp / max(total_tp + total_fn, 1)
    micro_f1 = (
        2 * micro_prec * micro_rec / (micro_prec + micro_rec)
        if (micro_prec + micro_rec) > 0
        else 0.0
    )
    micro_acc = (total_tp + total_tn) / max(n * len(LABELS), 1)
    hamming_loss = (total_fp + total_fn) / max(n * len(LABELS), 1)
    exact_match = float((y_true_mat == y_pred_mat).all(axis=1).mean()) if n > 0 else 0.0

    return {
        "samples": n,
        "threshold": threshold,
        "accuracy_micro_label": round(micro_acc, 4),
        "hamming_loss": round(hamming_loss, 4),
        "exact_match_ratio": round(exact_match, 4),
        "macro_f1": round(float(np.mean(f1s_all)), 4),
        "macro_f1_supported": round(float(np.mean(f1s_supported)), 4) if f1s_supported else 0.0,
        "unsupported_labels": unsupported_labels,
        "micro_f1": round(micro_f1, 4),
        "macro_ap": round(float(np.mean(pr_aucs)), 4) if pr_aucs else None,
        "per_label": per_label,
    }


def _iterative_stratified_split(
    y_mat: np.ndarray,
    fractions: tuple[float, ...],
    seed: int = 42,
) -> list[list[int]]:
    """Iterative multilabel stratification (Sechidis et al., 2011)."""
    rng = random.Random(seed)
    n_samples, n_labels = y_mat.shape
    n_folds = len(fractions)

    desired = np.array([f * n_samples for f in fractions], dtype=float)
    desired_lbl = np.outer(fractions, y_mat.sum(axis=0)).astype(float)

    folds: list[list[int]] = [[] for _ in range(n_folds)]
    unassigned = np.ones(n_samples, dtype=bool)
    label_indices = [np.flatnonzero(y_mat[:, j]) for j in range(n_labels)]

    while True:
        rem_counts = np.array(
            [int(unassigned[idx].sum()) for idx in label_indices], dtype=int
        )
        positive_labels = np.flatnonzero(rem_counts > 0)
        if len(positive_labels) == 0:
            break

        min_count = rem_counts[positive_labels].min()
        rarest = positive_labels[rem_counts[positive_labels] == min_count]
        target_label = int(rng.choice(rarest.tolist()))

        candidates = label_indices[target_label][unassigned[label_indices[target_label]]]
        rng.shuffle(candidates)
        for idx in candidates:
            max_need = desired_lbl[:, target_label].max()
            best_folds = np.flatnonzero(
                np.isclose(desired_lbl[:, target_label], max_need, atol=1e-9)
            )
            if len(best_folds) > 1:
                max_cap = desired[best_folds].max()
                best_folds = best_folds[
                    np.isclose(desired[best_folds], max_cap, atol=1e-9)
                ]
            chosen = int(rng.choice(best_folds.tolist()))
            folds[chosen].append(int(idx))
            unassigned[idx] = False
            desired[chosen] -= 1.0
            desired_lbl[chosen] -= y_mat[idx]

    # Assign remaining all-negative examples proportionally
    neg_indices = np.flatnonzero(unassigned).tolist()
    rng.shuffle(neg_indices)
    for idx in neg_indices:
        chosen = int(np.argmax(desired))
        folds[chosen].append(idx)
        desired[chosen] -= 1.0

    for fold in folds:
        rng.shuffle(fold)
    return folds


def load_and_split_dataset(
    csv_path: Path,
    seed: int = 42,
    max_train_rows: int | None = None,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Load full CSV and split 70/15/15 via iterative multilabel stratification."""
    rows: list[dict] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "text": row.get("comment_text", ""),
                    "y": {l: int(row.get(l, 0)) for l in LABELS},
                }
            )

    y_mat = np.array([[r["y"][l] for l in LABELS] for r in rows], dtype=int)
    train_idx, val_idx, test_idx = _iterative_stratified_split(
        y_mat, (0.70, 0.15, 0.15), seed=seed
    )

    if max_train_rows is not None and max_train_rows < len(train_idx):
        sub_y = y_mat[train_idx]
        keep_frac = max_train_rows / len(train_idx)
        kept_rel, _ = _iterative_stratified_split(
            sub_y, (keep_frac, 1.0 - keep_frac), seed=seed + 1
        )
        train_idx = [train_idx[i] for i in kept_rel[:max_train_rows]]

    train_rows = [rows[i] for i in train_idx]
    val_rows = [rows[i] for i in val_idx]
    test_rows = [rows[i] for i in test_idx]

    def _label_counts(subset: list[dict]) -> dict[str, int]:
        c = Counter()
        for item in subset:
            for l in LABELS:
                c[l] += item["y"][l]
        return {l: c[l] for l in LABELS}

    meta = {
        "csv_path": str(csv_path),
        "total_available_rows": len(rows),
        "seed": seed,
        "stratification": "iterative_multilabel_70_15_15",
        "max_train_rows": max_train_rows,
        "splits": {
            "train": {"count": len(train_rows), "positives": _label_counts(train_rows)},
            "val": {"count": len(val_rows), "positives": _label_counts(val_rows)},
            "test": {"count": len(test_rows), "positives": _label_counts(test_rows)},
        },
    }
    return train_rows, val_rows, test_rows, meta


class HashingLogisticBaseline:
    """CPU-friendly Hashing + 6 independent online LogisticRegression models."""

    def __init__(self, max_neg_ratio: int | None = None, l2: float = 0.0):
        self.embedder = EMBEDDERS["hashing"]()
        self.max_neg_ratio = max_neg_ratio
        self.models = {
            l: linear_model.LogisticRegression(optimizer=optim.Adam(lr=0.01), l2=l2)
            for l in LABELS
        }
        self._pos = {l: 0 for l in LABELS}
        self._neg = {l: 0 for l in LABELS}

    def train(self, train_rows: list[dict]) -> float:
        t0 = time.perf_counter()
        for item in train_rows:
            x = self.embedder.transform(item["text"])
            if not x:
                continue
            for l in LABELS:
                y_val = item["y"][l]
                if self.max_neg_ratio is not None:
                    if y_val == 1:
                        self._pos[l] += 1
                    else:
                        if self._neg[l] >= self.max_neg_ratio * max(self._pos[l], 1):
                            continue
                        self._neg[l] += 1
                self.models[l].learn_one(x, y_val)
        return time.perf_counter() - t0

    def predict_probas(self, rows: list[dict]) -> tuple[list[dict[str, float]], float]:
        t0 = time.perf_counter()
        out: list[dict[str, float]] = []
        for item in rows:
            x = self.embedder.transform(item["text"])
            if not x:
                out.append({l: 0.0 for l in LABELS})
            else:
                out.append({l: self.models[l].predict_proba_one(x).get(1, 0.0) for l in LABELS})
        return out, time.perf_counter() - t0


def train_ensemble(
    embedding_name: str,
    train_rows: list[dict],
    max_neg_ratio: int = 3,
) -> tuple[MultiLabelEnsemble, object, float]:
    """Train MultiLabelEnsemble on *train_rows* with strict pre-update embedder ordering."""
    embedder = EMBEDDERS[embedding_name]()
    ensemble = MultiLabelEnsemble(threshold=0.5, max_neg_ratio=max_neg_ratio)

    t0 = time.perf_counter()
    for item in train_rows:
        x = embedder.transform(item["text"])
        if hasattr(embedder, "partial_fit"):
            embedder.partial_fit(item["text"])
        ensemble.learn_one(x, item["y"])
    elapsed = time.perf_counter() - t0

    if hasattr(embedder, "freeze"):
        embedder.freeze()
    return ensemble, embedder, elapsed


def predict_ensemble_and_learners(
    ensemble: MultiLabelEnsemble,
    embedder,
    rows: list[dict],
) -> tuple[list[dict[str, float]], dict[str, list[dict[str, float]]], float]:
    """Compute ensemble AND individual base-learner (arf, hat, lr) probabilities in one pass."""
    t0 = time.perf_counter()
    ens_probs: list[dict[str, float]] = []
    learner_names = ("arf", "hat", "lr")
    learner_probs: dict[str, list[dict[str, float]]] = {m: [] for m in learner_names}

    for item in rows:
        x = embedder.transform(item["text"])
        if not x:
            zeros = {l: 0.0 for l in LABELS}
            ens_probs.append(zeros)
            for m in learner_names:
                learner_probs[m].append(zeros)
            continue

        row_ens: dict[str, float] = {}
        row_learners: dict[str, dict[str, float]] = {m: {} for m in learner_names}
        for label in LABELS:
            p_sum = 0.0
            for m in learner_names:
                p = ensemble.models[label][m].predict_proba_one(x).get(1, 0.0)
                row_learners[m][label] = p
                p_sum += p
            row_ens[label] = p_sum / len(learner_names)

        ens_probs.append(row_ens)
        for m in learner_names:
            learner_probs[m].append(row_learners[m])

    return ens_probs, learner_probs, time.perf_counter() - t0


def _plot_model_comparison(results: dict[str, dict], out_dir: Path) -> None:
    names = list(results.keys())
    macro_f1s = [results[n]["test_metrics"]["macro_f1"] for n in names]
    micro_f1s = [results[n]["test_metrics"]["micro_f1"] for n in names]
    pr_aucs = [results[n]["test_metrics"]["macro_ap"] or 0.0 for n in names]

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - w, macro_f1s, w, label="Macro-F1", color="coral")
    ax.bar(x, micro_f1s, w, label="Micro-F1", color="steelblue")
    ax.bar(x + w, pr_aucs, w, label="Macro AP", color="seagreen")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Full Stratified Test-Set Comparison (threshold=0.5)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "evaluation_model_comparison.png", dpi=150)
    plt.close(fig)


def _plot_learner_diagnosis(diagnosis: dict[str, dict], out_dir: Path) -> None:
    names = list(diagnosis.keys())
    macro_f1s = [diagnosis[n]["macro_f1"] for n in names]
    micro_f1s = [diagnosis[n]["micro_f1"] for n in names]
    pr_aucs = [diagnosis[n]["macro_ap"] or 0.0 for n in names]

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - w, macro_f1s, w, label="Macro-F1", color="coral")
    ax.bar(x, micro_f1s, w, label="Micro-F1", color="steelblue")
    ax.bar(x + w, pr_aucs, w, label="Macro AP", color="seagreen")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Hashing Ensemble Base-Learner Diagnosis (Full Test Set, th=0.5)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "evaluation_learner_diagnosis.png", dpi=150)
    plt.close(fig)


def _plot_threshold_and_sampling(
    threshold_sweep: list[dict],
    sampling_sweep: list[dict],
    out_dir: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ts = [r["threshold"] for r in threshold_sweep]
    ax1.plot(ts, [r["macro_f1"] for r in threshold_sweep], marker="o", label="Macro-F1")
    ax1.plot(ts, [r["micro_f1"] for r in threshold_sweep], marker="s", label="Micro-F1")
    ax1.plot(ts, [r["toxic_precision"] for r in threshold_sweep], linestyle="--", label="Toxic Precision")
    ax1.plot(ts, [r["toxic_recall"] for r in threshold_sweep], linestyle=":", label="Toxic Recall")
    ax1.set_xlabel("Probability Threshold")
    ax1.set_ylabel("Score")
    ax1.set_title("Validation Threshold Sweep (Hashing Ensemble)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ratios = [r["max_neg_ratio"] for r in sampling_sweep]
    ax2.plot(ratios, [r["macro_f1"] for r in sampling_sweep], marker="o", label="Macro-F1")
    ax2.plot(ratios, [r["micro_f1"] for r in sampling_sweep], marker="s", label="Micro-F1")
    ax2.plot(ratios, [r["toxic_precision"] for r in sampling_sweep], linestyle="--", label="Toxic Precision")
    ax2.plot(ratios, [r["toxic_recall"] for r in sampling_sweep], linestyle=":", label="Toxic Recall")
    ax2.set_xlabel("max_neg_ratio")
    ax2.set_ylabel("Score")
    ax2.set_title("Validation Negative-Sampling Sweep (Hashing Ensemble)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "evaluation_threshold_sampling.png", dpi=150)
    plt.close(fig)


def _plot_confusion_matrices(metrics: dict, title: str, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, label in zip(axes.flat, LABELS):
        cm_d = metrics["per_label"][label]["confusion_matrix"]
        cm = np.array([[cm_d["tn"], cm_d["fp"]], [cm_d["fn"], cm_d["tp"]]])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, f"{cm[i, j]:,}",
                    ha="center", va="center", fontsize=11,
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"])
        ax.set_yticklabels(["True 0", "True 1"])
        ax.set_title(f"{label} (sup={metrics['per_label'][label]['support']}, F1={metrics['per_label'][label]['f1']:.3f})")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_markdown_report(report: dict, out_path: Path) -> None:
    meta = report["dataset"]
    lines = [
        "# Vigilant Offline Evaluation Report (Stratified Full-Test)",
        "",
        f"- **Dataset:** `{meta['csv_path']}` ({meta['total_available_rows']:,} total rows, seed={meta['seed']})",
        f"- **Split:** `{meta['stratification']}` (max_train_rows={meta['max_train_rows']})",
        f"- **Partition sizes:** Train={meta['splits']['train']['count']:,}, Val={meta['splits']['val']['count']:,}, Test={meta['splits']['test']['count']:,}",
        "",
        "## Test-Set Comparison (Full Held-Out Test Set, Threshold = 0.5)",
        "",
        "| Model | Macro-F1 (all 6) | Macro-F1 (supported) | Micro-F1 | Macro AP | Micro-Label Acc | Train Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, res in report["models"].items():
        m = res["test_metrics"]
        lines.append(
            f"| {name} | {m['macro_f1']:.4f} | {m['macro_f1_supported']:.4f} | {m['micro_f1']:.4f} | "
            f"{m['macro_ap']:.4f} | {m['accuracy_micro_label']:.4f} | {res['train_seconds']:.2f} |"
        )
    lines.extend(["", "## Individual Base-Learner Diagnosis (Hashing Ensemble, Full Test Set, th=0.5)", ""])
    lines.append("| Learner | Macro-F1 | Micro-F1 | Macro AP | Toxic F1 | Toxic Recall |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for lname, lm in report["learner_diagnosis_hashing"].items():
        lines.append(
            f"| {lname} | {lm['macro_f1']:.4f} | {lm['micro_f1']:.4f} | {lm['macro_ap']:.4f} | "
            f"{lm['per_label']['toxic']['f1']:.4f} | {lm['per_label']['toxic']['recall']:.4f} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Stratified offline evaluation for Vigilant")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-rows", type=int, default=25000,
                        help="Stratified cap on training rows only (0 = full train split)")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = resolve_train_csv()
    max_train = None if args.max_train_rows <= 0 else args.max_train_rows

    print(f"Loading & stratifying full dataset: {csv_path} (seed={args.seed}, max_train_rows={max_train})", flush=True)
    train_rows, val_rows, test_rows, meta = load_and_split_dataset(
        csv_path, seed=args.seed, max_train_rows=max_train
    )
    y_val_true = [r["y"] for r in val_rows]
    y_test_true = [r["y"] for r in test_rows]

    models_report: dict[str, dict] = {}

    # 1. CPU-friendly Hashing + LR baselines (full exposure vs matched max_neg_ratio=3 exposure)
    print("Training baseline: Hashing + LR (full exposure, l2=0.0) …", flush=True)
    base_full = HashingLogisticBaseline(max_neg_ratio=None, l2=0.0)
    tr_s = base_full.train(train_rows)
    probs, te_s = base_full.predict_probas(test_rows)
    models_report["baseline_hashing_lr_full"] = {
        "effective_exposure": "100% of train_rows per label",
        "train_seconds": round(tr_s, 2),
        "test_seconds": round(te_s, 2),
        "test_metrics": compute_multilabel_metrics(y_test_true, probs, threshold=0.5),
    }

    print("Training baseline: Hashing + LR (matched max_neg_ratio=3, l2=0.0) …", flush=True)
    base_matched = HashingLogisticBaseline(max_neg_ratio=3, l2=0.0)
    tr_s = base_matched.train(train_rows)
    probs, te_s = base_matched.predict_probas(test_rows)
    models_report["baseline_hashing_lr_matched"] = {
        "effective_exposure": "max_neg_ratio=3 per label (matched to ensemble)",
        "train_seconds": round(tr_s, 2),
        "test_seconds": round(te_s, 2),
        "test_metrics": compute_multilabel_metrics(y_test_true, probs, threshold=0.5),
    }

    # 2. Vigilant Ensembles (hashing, tfidf, bow) + base-learner diagnosis
    val_probs_by_emb: dict[str, list[dict[str, float]]] = {}
    test_probs_by_emb: dict[str, list[dict[str, float]]] = {}
    learner_diagnosis: dict[str, dict[str, dict]] = {}

    for emb_name in ("hashing", "tfidf", "bow"):
        print(f"Training Vigilant ensemble ({emb_name}) …", flush=True)
        ens, emb, tr_s = train_ensemble(emb_name, train_rows, max_neg_ratio=3)
        v_probs, _, _ = predict_ensemble_and_learners(ens, emb, val_rows)
        te_probs, te_learner_probs, te_s = predict_ensemble_and_learners(ens, emb, test_rows)
        val_probs_by_emb[emb_name] = v_probs
        test_probs_by_emb[emb_name] = te_probs

        models_report[f"ensemble_{emb_name}"] = {
            "effective_exposure": "max_neg_ratio=3 per label",
            "train_seconds": round(tr_s, 2),
            "test_seconds": round(te_s, 2),
            "test_metrics": compute_multilabel_metrics(y_test_true, te_probs, threshold=0.5),
        }
        learner_diagnosis[emb_name] = {
            m: compute_multilabel_metrics(y_test_true, te_learner_probs[m], threshold=0.5)
            for m in ("arf", "hat", "lr")
        }
        learner_diagnosis[emb_name]["ensemble"] = models_report[f"ensemble_{emb_name}"]["test_metrics"]

    # 3. Validation-only threshold sweep (Hashing ensemble)
    threshold_sweep: list[dict] = []
    for th in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        vm = compute_multilabel_metrics(y_val_true, val_probs_by_emb["hashing"], threshold=th)
        threshold_sweep.append(
            {
                "threshold": th,
                "macro_f1": vm["macro_f1"],
                "micro_f1": vm["micro_f1"],
                "toxic_precision": vm["per_label"]["toxic"]["precision"],
                "toxic_recall": vm["per_label"]["toxic"]["recall"],
            }
        )
    best_th = max(threshold_sweep, key=lambda r: r["macro_f1"])["threshold"]
    hashing_tuned_test = compute_multilabel_metrics(
        y_test_true, test_probs_by_emb["hashing"], threshold=best_th
    )

    # 4. Validation-only max_neg_ratio sweep (Hashing ensemble)
    sampling_sweep: list[dict] = []
    for ratio in (1, 3, 5, 10):
        print(f"Validation sampling sweep: max_neg_ratio={ratio} (hashing) …", flush=True)
        ens_r, emb_r, _ = train_ensemble("hashing", train_rows, max_neg_ratio=ratio)
        vp_r, _, _ = predict_ensemble_and_learners(ens_r, emb_r, val_rows)
        vm_r = compute_multilabel_metrics(y_val_true, vp_r, threshold=0.5)
        sampling_sweep.append(
            {
                "max_neg_ratio": ratio,
                "macro_f1": vm_r["macro_f1"],
                "micro_f1": vm_r["micro_f1"],
                "toxic_precision": vm_r["per_label"]["toxic"]["precision"],
                "toxic_recall": vm_r["per_label"]["toxic"]["recall"],
            }
        )

    full_report = {
        "dataset": meta,
        "models": models_report,
        "learner_diagnosis_hashing": learner_diagnosis["hashing"],
        "learner_diagnosis_all": learner_diagnosis,
        "validation_analysis": {
            "threshold_sweep_hashing": threshold_sweep,
            "best_val_threshold_hashing": best_th,
            "hashing_test_at_best_val_threshold": hashing_tuned_test,
            "sampling_sweep_hashing": sampling_sweep,
        },
    }

    (OUTPUT_DIR / "evaluation_metrics.json").write_text(
        json.dumps(full_report, indent=2), encoding="utf-8"
    )
    _write_markdown_report(full_report, OUTPUT_DIR / "evaluation_report.md")
    _plot_model_comparison(models_report, OUTPUT_DIR)
    _plot_learner_diagnosis(learner_diagnosis["hashing"], OUTPUT_DIR)
    _plot_threshold_and_sampling(threshold_sweep, sampling_sweep, OUTPUT_DIR)
    _plot_confusion_matrices(
        models_report["ensemble_hashing"]["test_metrics"],
        "Full Test Confusion Matrices — Hashing Ensemble (th=0.5)",
        OUTPUT_DIR / "confusion_matrices_hashing.png",
    )
    print(f"✔ Evaluation complete. Outputs written to {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()

import numpy as np
import torch
from sklearn.metrics import matthews_corrcoef, roc_auc_score


def compute_confusion_metrics(probs: np.ndarray, labels: np.ndarray, threshold: float = 0.5):
    """
    Compute confusion counts and derived metrics at a given threshold.
    """
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs)
    if labels.size == 0:
        return (
            {"tp": 0, "tn": 0, "fp": 0, "fn": 0},
            {
                "acc": 0.0,
                "auc": 0.0,
                "uar": 0.0,
                "se": 0.0,
                "sp": 0.0,
                "precision": 0.0,
                "f1": 0.0,
                "mcc": 0.0,
            },
        )
    preds = (probs >= threshold).astype(int)
    tp = int(((preds == 1) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    total = max(len(labels), 1)
    acc = (tp + tn) / total
    se = tp / (tp + fn) if (tp + fn) else 0.0
    sp = tn / (tn + fp) if (tn + fp) else 0.0
    uar = 0.5 * (se + sp)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * se / (prec + se) if (prec + se) else 0.0
    auc = roc_auc_score(labels, probs) if len(set(labels)) > 1 else 0.0
    mcc = matthews_corrcoef(labels, preds) if len(set(labels)) > 1 or len(set(preds)) > 1 else 0.0
    return (
        {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        {
            "acc": float(acc),
            "auc": float(auc),
            "uar": float(uar),
            "se": float(se),
            "sp": float(sp),
            "precision": float(prec),
            "f1": float(f1),
            "mcc": float(mcc),
        },
    )


def compute_subject_accuracy(probs: np.ndarray, labels: np.ndarray, subjects: list, threshold: float = 0.5) -> float:
    """
    Compute subject-level accuracy by averaging probs per subject then thresholding.
    Assumes each subject has consistent labels.
    """
    if len(subjects) == 0:
        return 0.0
    agg = {}
    for p, y, s in zip(probs, labels, subjects):
        agg.setdefault(s, {"probs": [], "labels": []})
        agg[s]["probs"].append(float(p))
        agg[s]["labels"].append(int(y))
    correct = 0
    for s, d in agg.items():
        mean_prob = sum(d["probs"]) / max(len(d["probs"]), 1)
        pred = int(mean_prob >= threshold)
        # if labels disagree, use majority vote
        true_label = int(round(sum(d["labels"]) / max(len(d["labels"]), 1)))
        if pred == true_label:
            correct += 1
    return correct / max(len(agg), 1)


def compute_subject_confusion_metrics(
    probs: np.ndarray, labels: np.ndarray, subjects: list, threshold: float = 0.5
):
    """
    Aggregate probabilities by subject, then compute subject-level confusion
    counts and derived metrics using the same threshold as sample-level metrics.
    """
    if len(subjects) == 0:
        return (
            {"tp": 0, "tn": 0, "fp": 0, "fn": 0},
            {
                "acc": 0.0,
                "auc": 0.0,
                "uar": 0.0,
                "se": 0.0,
                "sp": 0.0,
                "precision": 0.0,
                "f1": 0.0,
                "mcc": 0.0,
            },
        )
    agg = {}
    for p, y, s in zip(np.asarray(probs), np.asarray(labels).astype(int), subjects):
        agg.setdefault(s, {"probs": [], "labels": []})
        agg[s]["probs"].append(float(p))
        agg[s]["labels"].append(int(y))
    subject_probs, subject_labels = [], []
    for data in agg.values():
        subject_probs.append(float(np.mean(data["probs"])))
        subject_labels.append(int(round(np.mean(data["labels"]))))
    return compute_confusion_metrics(np.array(subject_probs), np.array(subject_labels), threshold=threshold)


def positive_prob_from_logits(logits: torch.Tensor) -> torch.Tensor:
    if logits.dim() == 1 or logits.size(-1) == 1:
        return torch.sigmoid(logits.reshape(-1))
    return torch.softmax(logits, dim=-1)[:, 1]


def logits_from_positive_prob(prob: torch.Tensor) -> torch.Tensor:
    prob = prob.clamp(1e-6, 1.0 - 1e-6)
    return torch.stack([torch.log1p(-prob), torch.log(prob)], dim=-1)

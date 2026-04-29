import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import LeaveOneOut
from torch.utils.data import DataLoader, Dataset

from ..data import (
    CrossModalDataset,
    collate_segment_batch,
    compute_normalization_stats,
    dataloader_kwargs,
    list_subjects,
    load_labels,
)
from ..models import BayesianCoAttentionFusionWithLatentDiffusion
from ..utils.io import Logger, capture_rng_state, label_name, set_seed, write_rows_csv
from ..utils.metrics import compute_confusion_metrics, compute_subject_confusion_metrics, positive_prob_from_logits
from ..utils.plotting import plot_training_curves
from .evaluation import (
    aggregate_subject_rows,
    convert_sample_rows_for_bkcad_excel,
    convert_subject_rows_for_casestudy_excel,
    predict_mc_outputs,
    predict_mc_probs,
    save_sampling_cache,
)


def train_one_fold(model: nn.Module,
                   train_loader: DataLoader,
                   val_loader: DataLoader,
                   val_dataset: Dataset,
                   criterion: nn.Module,
                   optimizer: torch.optim.Optimizer,
                   scheduler,
                   device: torch.device,
                   base_kl_weight: float,
                   epochs: int,
                   fold: int,
                   output_dir: Path,
                   warmup_epochs: int = 10,
                   n_mc_samples: int = 1,
                   eval_mc_passes: int = 1,
                   eval_mc_samples: int = 1,
                   earlystop_patience: int = 15,
                   val_subjects: Optional[List[str]] = None,
                   threshold: float = 0.5,
                   record_history: bool = False) -> Tuple[
                       float, Optional[List[Dict[str, float]]], List[Dict[str, Any]],
                       List[Dict[str, Any]], Dict[str, str]
                   ]:
    best_val_acc = -1.0
    no_improve = 0
    history = [] if record_history else None
    best_sample_rows: List[Dict[str, Any]] = []
    best_subject_rows: List[Dict[str, Any]] = []
    best_cache_paths: Dict[str, str] = {}

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        train_logits, train_labels = [], []

        kl_factor = min(1.0, float(epoch) / max(1.0, float(warmup_epochs)))
        kl_weight = base_kl_weight * kl_factor

        # -------- Train --------
        for eeg, aud, label, lengths in train_loader:
            eeg = eeg.to(device)
            aud = aud.to(device)
            label = label.to(device).long()
            lengths = lengths.to(device)

            logit, kl, diff_loss = model(
                eeg,
                aud,
                eeg_lengths=lengths,
                n_samples=n_mc_samples,
                return_components=True,
            )
            loss = criterion(logit, label) + kl_weight * (kl / len(label)) + diff_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            total_loss += loss.item()
            train_logits.extend(logit.detach().cpu().numpy())
            train_labels.extend(label.detach().cpu().numpy())

        avg_train_loss = total_loss / max(1, len(train_loader))
        train_prob = (
            positive_prob_from_logits(torch.from_numpy(np.asarray(train_logits, dtype=np.float32))).numpy()
            if len(train_logits) > 0 else np.array([])
        )
        train_acc = accuracy_score(train_labels, np.round(train_prob)) if len(train_prob) > 0 else 0.0
        train_auc = roc_auc_score(train_labels, train_prob) if len(set(train_labels)) > 1 else 0.0

        # -------- Validation --------
        model.eval()
        val_loss = 0.0
        val_logits, val_labels = [], []
        val_rng_state = capture_rng_state()
        epoch_sample_rows: List[Dict[str, Any]] = []
        sample_cursor = 0
        with torch.no_grad():
            for eeg, aud, label, lengths in val_loader:
                eeg = eeg.to(device)
                aud = aud.to(device)
                label = label.to(device).long()
                lengths = lengths.to(device)
                logit, prob, kl, diff_loss, details = predict_mc_outputs(
                    model, eeg, aud, lengths,
                    mc_passes=eval_mc_passes,
                    n_samples=eval_mc_samples,
                )
                loss = criterion(logit, label) + base_kl_weight * (kl / len(label)) + diff_loss
                val_loss += loss.item()
                val_logits.extend(logit.detach().cpu().numpy())
                val_labels.extend(label.detach().cpu().numpy())

                batch_size_now = int(label.shape[0])
                batch_meta = val_dataset.samples[sample_cursor: sample_cursor + batch_size_now]
                prob_np = prob.detach().cpu().numpy()
                label_np = label.detach().cpu().numpy().astype(int)
                pred_np = (prob_np >= threshold).astype(int)
                u_eeg_np = details["eeg_uncert"].detach().cpu().numpy()
                u_speech_np = details["aud_uncert"].detach().cpu().numpy()
                alpha_eeg_np = details["alpha_eeg"].detach().cpu().numpy()
                alpha_speech_np = details["alpha_speech"].detach().cpu().numpy()
                for idx_in_batch, (subj, _, audio_path) in enumerate(batch_meta):
                    epoch_sample_rows.append(
                        {
                            "fold": int(fold),
                            "epoch": int(epoch),
                            "subject": str(subj),
                            "sample_id": Path(audio_path).stem,
                            "audio_path": str(audio_path),
                            "label": int(label_np[idx_in_batch]),
                            "label_name": label_name(int(label_np[idx_in_batch])),
                            "prob_mdd": float(prob_np[idx_in_batch]),
                            "pred": int(pred_np[idx_in_batch]),
                            "pred_name": label_name(int(pred_np[idx_in_batch])),
                            "sample_correct": int(pred_np[idx_in_batch] == label_np[idx_in_batch]),
                            "u_eeg": float(u_eeg_np[idx_in_batch]),
                            "u_speech": float(u_speech_np[idx_in_batch]),
                            "alpha_eeg": float(alpha_eeg_np[idx_in_batch]),
                            "alpha_speech": float(alpha_speech_np[idx_in_batch]),
                        }
                    )
                sample_cursor += batch_size_now

        avg_val_loss = val_loss / max(1, len(val_loader))
        val_prob = (
            positive_prob_from_logits(torch.from_numpy(np.asarray(val_logits, dtype=np.float32))).numpy()
            if len(val_logits) > 0 else np.array([])
        )
        val_preds = (val_prob >= threshold).astype(int)
        val_acc = accuracy_score(val_labels, val_preds) if len(val_prob) > 0 else 0.0
        epoch_subject_rows = aggregate_subject_rows(epoch_sample_rows, threshold=threshold)

        if history is not None:
            history.append({
                "epoch": int(epoch),
                "train_loss": float(avg_train_loss),
                "train_acc": float(train_acc),
                "train_auc": float(train_auc),
                "val_loss": float(avg_val_loss),
                "val_acc": float(val_acc),
                "kl_weight": float(kl_weight),
                "lr": float(optimizer.param_groups[0]["lr"]),
            })

        if scheduler is not None:
            try:
                scheduler.step()
            except Exception:
                pass

        correct = int((val_preds == np.array(val_labels)).sum())
        total = len(val_labels)
        subj_id = val_subjects[0] if (val_subjects and len(val_subjects) == 1) else "MULTI"
        subj_info = f"Subject={subj_id}, Samples={total}, Correct={correct}"
        print(f"Fold {fold} Epoch {epoch}/{epochs} - "
              f"Train Loss: {avg_train_loss:.4f} Acc: {train_acc:.3f} AUC: {train_auc:.3f} | "
              f"Val Loss: {avg_val_loss:.4f} {subj_info} Acc={val_acc:.3f} | "
              f"LR:{optimizer.param_groups[0]['lr']:.6g} KLw:{kl_weight:.6f}")

        acc_improved = False
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_acc_ckpt_path = output_dir / f"best_acc_fold{fold}.pth"
            torch.save(model.state_dict(), best_acc_ckpt_path)
            best_cache_paths = save_sampling_cache(
                output_dir=output_dir,
                fold=fold,
                epoch=epoch,
                rng_state=val_rng_state,
                sample_rows=epoch_sample_rows,
                subject_rows=epoch_subject_rows,
                meta={
                    "fold": int(fold),
                    "epoch": int(epoch),
                    "checkpoint": str(best_acc_ckpt_path),
                    "best_acc": float(val_acc),
                    "threshold": float(threshold),
                    "n_mc_samples": int(n_mc_samples),
                    "eval_mc_passes": int(eval_mc_passes),
                    "eval_mc_samples": int(eval_mc_samples),
                    "val_subjects": [str(s) for s in (val_subjects or [])],
                },
            )
            best_sample_rows = [dict(row) for row in epoch_sample_rows]
            best_subject_rows = [dict(row) for row in epoch_subject_rows]
            acc_improved = True

        if acc_improved:
            no_improve = 0
        else:
            no_improve += 1
            if (no_improve >= earlystop_patience):
                print(f"Early stopping after {no_improve} epochs without improvement.")
                break

    torch.save(model.state_dict(), output_dir / f"final_model_fold{fold}.pth")
    return (
        best_val_acc if best_val_acc >= 0.0 else 0.0,
        history,
        best_sample_rows,
        best_subject_rows,
        best_cache_paths,
    )


def cross_validate(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout = Logger(output_dir / "log.txt")
    print("Device:", device)

    labels = load_labels(args.labels)
    subjects = list_subjects(args.eeg_dir)
    if len(subjects) == 0:
        raise RuntimeError("No subjects found in eeg_dir.")

    splitter = LeaveOneOut()
    n_folds = len(subjects)

    fold_acc_scores = []
    fold_summaries = []
    overall_probs = []
    overall_labels = []
    overall_subjects = []
    all_best_sample_rows: List[Dict[str, Any]] = []
    all_best_subject_rows: List[Dict[str, Any]] = []

    for fold, (train_idx, val_idx) in enumerate(splitter.split(np.zeros(len(subjects))), start=1):
        print(f"\n=== Fold {fold}/{n_folds} ===")
        train_subjects = [subjects[i] for i in train_idx]
        val_subjects = [subjects[i] for i in val_idx]

        eeg_mean, eeg_std, aud_mean, aud_std = compute_normalization_stats(
            args.eeg_dir,
            args.audio_dir,
            train_subjects,
        )

        train_ds = CrossModalDataset(args.eeg_dir, args.audio_dir, labels, train_subjects,
                                     eeg_mean, eeg_std, aud_mean, aud_std,
                                     training=True, preload=args.preload,
                                     eeg_noise_std=args.eeg_noise_std,
                                     aud_dropout_prob=args.aud_dropout_prob,
                                     eeg_dropout_prob=args.eeg_dropout_prob,
                                     eeg_scale_range=tuple(args.eeg_scale_range),
                                     eeg_shift_prob=args.eeg_shift_prob)
        val_ds = CrossModalDataset(args.eeg_dir, args.audio_dir, labels, val_subjects,
                                   eeg_mean, eeg_std, aud_mean, aud_std,
                                   training=False, preload=args.preload)

        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=collate_segment_batch,
            **dataloader_kwargs(args.num_workers, args.prefetch_factor, args.persistent_workers),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_segment_batch,
            **dataloader_kwargs(args.val_num_workers, args.prefetch_factor, args.persistent_workers),
        )

        model = BayesianCoAttentionFusionWithLatentDiffusion(
            eeg_dim=args.eeg_dim, aud_dim=args.aud_dim,
            d_model=args.d_model, hidden_dim=args.hidden_dim,
            n_heads=args.n_heads, dropout=args.dropout,
            fusion_hidden=args.fusion_hidden,
            use_kl=(args.kl_weight > 0),
            use_mil=args.use_mil,
            eeg_latent_dim=args.eeg_latent_dim, aud_latent_dim=args.aud_latent_dim,
            eeg_diff_hidden=args.eeg_diff_hidden, aud_diff_hidden=args.aud_diff_hidden,
            diff_steps=args.diff_steps, t_emb_dim=args.t_emb_dim,
            diff_aux_loss_weight=args.diff_aux_loss_weight
        ).to(device)

        criterion = nn.CrossEntropyLoss()

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda e: min(1.0, float(e + 1) / max(1, args.warmup_epochs)),
        )

        best_acc, history, best_sample_rows, best_subject_rows, best_cache_paths = train_one_fold(
            model, train_loader, val_loader, val_ds, criterion, optimizer, scheduler,
            device, args.kl_weight, args.epochs, fold, output_dir,
            warmup_epochs=args.warmup_epochs, n_mc_samples=args.n_mc_samples,
            eval_mc_passes=args.eval_mc_passes, eval_mc_samples=args.eval_mc_samples,
            earlystop_patience=args.earlystop_patience, val_subjects=val_subjects,
            threshold=args.threshold, record_history=args.plot_training
        )
        if args.plot_training and history:
            history_path = output_dir / f"fold{fold}_history.json"
            with open(history_path, "w", encoding="utf-8") as f:
                json.dump(history, f, ensure_ascii=False, indent=2)
            plot_path = output_dir / f"fold{fold}_training.png"
            plot_training_curves(history, plot_path)

        # Pick the best LOSO checkpoint; fallback keeps evaluation available after very short runs.
        best_acc_path = output_dir / f"best_acc_fold{fold}.pth"
        ckpt_path = best_acc_path if best_acc_path.exists() else output_dir / f"final_model_fold{fold}.pth"
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        model.eval()

        val_probs_eval, val_labels_eval = [], []
        with torch.no_grad():
            for eeg, aud, label, lengths in val_loader:
                eeg = eeg.to(device)
                aud = aud.to(device)
                label = label.to(device)
                lengths = lengths.to(device)
                _, prob, _ = predict_mc_probs(
                    model, eeg, aud, lengths,
                    mc_passes=args.eval_mc_passes,
                    n_samples=args.eval_mc_samples,
                )
                val_probs_eval.extend(prob.cpu().numpy().tolist())
                val_labels_eval.extend(label.cpu().numpy().tolist())

        val_sample_subjects = [str(subj) for subj, _, _ in val_ds.samples]
        conf, metrics = compute_confusion_metrics(np.array(val_probs_eval), np.array(val_labels_eval), threshold=args.threshold)
        subject_conf, subject_metrics = compute_subject_confusion_metrics(
            np.array(val_probs_eval), np.array(val_labels_eval), val_sample_subjects, threshold=args.threshold
        )
        fold_acc_scores.append(best_acc)
        all_best_sample_rows.extend(best_sample_rows)
        all_best_subject_rows.extend(best_subject_rows)
        fold_summaries.append(
            {
                "fold": fold,
                "val_subjects": [int(s) if isinstance(s, (int, float, np.integer)) else str(s) for s in val_subjects],
                "checkpoint": str(ckpt_path),
                "best_acc": float(best_acc),
                "confusion": conf,
                "metrics": metrics,
                "subject_confusion": subject_conf,
                "subject_metrics": subject_metrics,
                "sampling_cache": best_cache_paths,
            }
        )
        overall_probs.extend(val_probs_eval)
        overall_labels.extend(val_labels_eval)
        overall_subjects.extend(val_sample_subjects)

        print(f"Fold {fold} | Best Acc: {best_acc:.4f} "
              f"| Sample UAR: {metrics['uar']:.4f} MCC: {metrics['mcc']:.4f} "
              f"| Subject Acc: {subject_metrics['acc']:.4f}")

    accs = fold_acc_scores
    print("\n=== LOSO summary ===")
    print(f"Mean Acc: {np.mean(accs):.4f} ± {np.std(accs):.4f}")

    overall_conf, overall_metrics = compute_confusion_metrics(np.array(overall_probs), np.array(overall_labels), threshold=args.threshold)
    overall_subject_conf, overall_subject_metrics = compute_subject_confusion_metrics(
        np.array(overall_probs), np.array(overall_labels), overall_subjects, threshold=args.threshold
    )
    direct_sample_rows = convert_sample_rows_for_bkcad_excel(all_best_sample_rows)
    direct_subject_rows = convert_subject_rows_for_casestudy_excel(all_best_subject_rows)
    summary = {
        "protocol": "LOSO",
        "n_folds": int(n_folds),
        "mean_acc": float(np.mean(accs)),
        "std_acc": float(np.std(accs)),
        "subject_level_accuracy": float(overall_subject_metrics["acc"]),
        "folds": fold_summaries,
        "overall_confusion": overall_conf,
        "overall_metrics": overall_metrics,
        "overall_subject_confusion": overall_subject_conf,
        "overall_subject_metrics": overall_subject_metrics,
        "sampling_cache_outputs": {
            "all_samples_csv": str(output_dir / "bkcad_all_samples_u_pred.csv"),
            "all_subjects_csv": str(output_dir / "bkcad_subjects_for_casestudy.csv"),
        },
        "params": {
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "dropout": args.dropout,
            "seed": args.seed,
            "num_workers": args.num_workers,
            "val_num_workers": args.val_num_workers,
            "prefetch_factor": args.prefetch_factor,
            "persistent_workers": args.persistent_workers,
            "threshold": args.threshold,
            "n_mc_samples": args.n_mc_samples,
            "eval_mc_passes": args.eval_mc_passes,
            "eval_mc_samples": args.eval_mc_samples,
            "optimizer": "AdamW",
            "loss": "CrossEntropy + kl_weight * KL + diff_aux_loss_weight * Ldiff",
            "kl_weight": args.kl_weight,
            "diff_aux_loss_weight": args.diff_aux_loss_weight,
            "eeg_noise_std": args.eeg_noise_std,
            "eeg_dropout_prob": args.eeg_dropout_prob,
            "aud_dropout_prob": args.aud_dropout_prob,
            "eeg_scale_range": list(args.eeg_scale_range),
            "eeg_shift_prob": args.eeg_shift_prob,
        },
    }
    summary_path = output_dir / "summary.json"
    fold_metrics_path = output_dir / "fold_metrics.json"
    all_samples_csv = output_dir / "bkcad_all_samples_u_pred.csv"
    all_subjects_csv = output_dir / "bkcad_subjects_for_casestudy.csv"
    write_rows_csv(all_samples_csv, direct_sample_rows)
    write_rows_csv(all_subjects_csv, direct_subject_rows)
    with open(fold_metrics_path, "w", encoding="utf-8") as f:
        json.dump(fold_summaries, f, ensure_ascii=False, indent=2)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Saved summary to {summary_path}")
    print(f"Saved fold metrics to {fold_metrics_path}")
    print(f"Saved direct BKCAD sample export to {all_samples_csv}")
    print(f"Saved direct BKCAD subject export to {all_subjects_csv}")
    print(
        f"Overall sample confusion: tp={overall_conf['tp']} tn={overall_conf['tn']} "
        f"fp={overall_conf['fp']} fn={overall_conf['fn']}"
    )
    print(
        f"Overall sample metrics: Acc={overall_metrics['acc']:.4f} UAR={overall_metrics['uar']:.4f} "
        f"Se={overall_metrics['se']:.4f} Sp={overall_metrics['sp']:.4f} "
        f"F1={overall_metrics['f1']:.4f} MCC={overall_metrics['mcc']:.4f}"
    )
    print(
        f"Overall subject confusion: tp={overall_subject_conf['tp']} tn={overall_subject_conf['tn']} "
        f"fp={overall_subject_conf['fp']} fn={overall_subject_conf['fn']}"
    )
    print(
        f"Subject-level metrics: Acc={overall_subject_metrics['acc']:.4f} "
        f"UAR={overall_subject_metrics['uar']:.4f} MCC={overall_subject_metrics['mcc']:.4f}"
    )

    if args.save_best_global:
        best_fold = int(np.argmax(accs)) + 1
        best_path = output_dir / f"best_acc_fold{best_fold}.pth"
        if best_path.exists():
            shutil.copy(best_path, output_dir / "best_model.pth")
            print(f"Saved global best model (fold {best_fold}) to {output_dir/'best_model.pth'}")

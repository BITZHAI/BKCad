import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from ..utils.io import label_name, save_rng_state, write_rows_csv
from ..utils.metrics import logits_from_positive_prob, positive_prob_from_logits


def predict_mc_probs(model: nn.Module,
                     eeg: torch.Tensor,
                     aud: torch.Tensor,
                     lengths: torch.Tensor,
                     mc_passes: int = 1,
                     n_samples: int = 1):
    mc_passes = max(int(mc_passes), 1)
    n_samples = max(int(n_samples), 1)
    probs = []
    kls = []
    for _ in range(mc_passes):
        logit, kl = model(eeg, aud, eeg_lengths=lengths, n_samples=n_samples)
        probs.append(positive_prob_from_logits(logit).unsqueeze(0))
        if isinstance(kl, torch.Tensor):
            kls.append(kl)
    mean_prob = torch.cat(probs, dim=0).mean(dim=0)
    mean_logit = logits_from_positive_prob(mean_prob)
    if kls:
        mean_kl = torch.stack(kls).mean()
    else:
        mean_kl = torch.tensor(0.0, device=eeg.device)
    return mean_logit, mean_prob, mean_kl


def forward_with_details(model: nn.Module,
                         eeg_feats: torch.Tensor,
                         aud_feats: torch.Tensor,
                         eeg_lengths: Optional[torch.Tensor] = None,
                         n_samples: int = 1):
    if eeg_feats.dim() == 3:
        if eeg_lengths is not None:
            mask = torch.arange(eeg_feats.size(1), device=eeg_feats.device).unsqueeze(0) < eeg_lengths.unsqueeze(1)
        else:
            mask = torch.ones(
                eeg_feats.size(0),
                eeg_feats.size(1),
                dtype=torch.bool,
                device=eeg_feats.device,
            )
        eeg_feats = model.eeg_pool(eeg_feats, mask=mask)

    if model.use_mil and aud_feats.dim() == 3:
        aud_feats = model.mil_pool(aud_feats)

    return_loss = model.diff_aux_loss_weight > 0.0
    eeg_clean, eeg_diff_loss = model.eeg_denoiser(eeg_feats, return_loss=return_loss)
    aud_clean, aud_diff_loss = model.aud_denoiser(aud_feats, return_loss=return_loss)

    aux_diff_loss = eeg_feats.new_tensor(0.0)
    if return_loss:
        if eeg_diff_loss is not None:
            aux_diff_loss += eeg_diff_loss
        if aud_diff_loss is not None:
            aux_diff_loss += aud_diff_loss
        aux_diff_loss = aux_diff_loss * model.diff_aux_loss_weight

    eeg_mu = model.eeg_mu(eeg_clean)
    eeg_logvar = model.eeg_logvar(eeg_clean)
    aud_mu = model.aud_mu(aud_clean)
    aud_logvar = model.aud_logvar(aud_clean)

    eeg_sample, kl_eeg = model.sampler(eeg_mu, eeg_logvar, n_samples)
    aud_sample, kl_aud = model.sampler(aud_mu, aud_logvar, n_samples)
    total_kl = (kl_eeg + kl_aud) if model.use_kl else torch.tensor(0.0, device=eeg_feats.device)

    q_e = model.q_eeg(eeg_sample)
    k_e = model.k_eeg(eeg_sample)
    v_e = model.v_eeg(eeg_sample)
    q_a = model.q_aud(aud_sample)
    k_a = model.k_aud(aud_sample)
    v_a = model.v_aud(aud_sample)

    q_e_h = model._split_heads(q_e)
    k_e_h = model._split_heads(k_e)
    v_e_h = model._split_heads(v_e)
    q_a_h = model._split_heads(q_a)
    k_a_h = model._split_heads(k_a)
    v_a_h = model._split_heads(v_a)

    attn_e2a, _ = model._scaled_dot_attn(q_e_h, k_a_h, v_a_h)
    attn_a2e, _ = model._scaled_dot_attn(q_a_h, k_e_h, v_e_h)

    attn_e2a = model.eeg_attn_norm(model.out_proj(attn_e2a) + eeg_sample)
    attn_a2e = model.aud_attn_norm(model.out_proj(attn_a2e) + aud_sample)
    concat = torch.cat([attn_e2a, attn_a2e], dim=1)
    fused_mlp = model.fusion_mlp(concat)

    eeg_heads = model._split_heads(attn_e2a)
    aud_heads = model._split_heads(attn_a2e)
    eeg_uncert = torch.exp(eeg_logvar)
    aud_uncert = torch.exp(aud_logvar)
    eeg_uncert_heads = model._split_heads(eeg_uncert)
    aud_uncert_heads = model._split_heads(aud_uncert)

    gated_outs = []
    gate_probs_all = []
    for h in range(model.n_heads):
        gate_in = torch.cat([
            eeg_heads[:, h, :],
            aud_heads[:, h, :],
            eeg_uncert_heads[:, h, :].mean(dim=1, keepdim=True),
            aud_uncert_heads[:, h, :].mean(dim=1, keepdim=True),
        ], dim=1)
        probs = model.multi_gate.gates[h](gate_in)
        gated = probs[:, 0:1] * eeg_heads[:, h, :] + probs[:, 1:2] * aud_heads[:, h, :]
        gated_outs.append(gated.unsqueeze(1))
        gate_probs_all.append(probs.unsqueeze(1))

    gated = torch.cat(gated_outs, dim=1).reshape(eeg_feats.size(0), -1)
    gate_probs_all = torch.cat(gate_probs_all, dim=1)
    alpha_eeg = gate_probs_all[:, :, 0].mean(dim=1, keepdim=True)
    alpha_speech = gate_probs_all[:, :, 1].mean(dim=1, keepdim=True)

    fused = fused_mlp + gated
    logit = model.classifier(fused)
    details = {
        "eeg_uncert": eeg_uncert.mean(dim=1),
        "aud_uncert": aud_uncert.mean(dim=1),
        "alpha_eeg": alpha_eeg.squeeze(1),
        "alpha_speech": alpha_speech.squeeze(1),
    }
    return logit, total_kl, aux_diff_loss, details


def predict_mc_outputs(model: nn.Module,
                       eeg: torch.Tensor,
                       aud: torch.Tensor,
                       lengths: torch.Tensor,
                       mc_passes: int = 1,
                       n_samples: int = 1):
    mc_passes = max(int(mc_passes), 1)
    n_samples = max(int(n_samples), 1)
    probs = []
    kls = []
    diff_losses = []
    details_acc = {
        "eeg_uncert": [],
        "aud_uncert": [],
        "alpha_eeg": [],
        "alpha_speech": [],
    }
    for _ in range(mc_passes):
        logit, kl, diff_loss, details = forward_with_details(model, eeg, aud, eeg_lengths=lengths, n_samples=n_samples)
        probs.append(positive_prob_from_logits(logit).unsqueeze(0))
        if isinstance(kl, torch.Tensor):
            kls.append(kl)
        if isinstance(diff_loss, torch.Tensor):
            diff_losses.append(diff_loss)
        for key in details_acc:
            details_acc[key].append(details[key].unsqueeze(0))

    mean_prob = torch.cat(probs, dim=0).mean(dim=0)
    mean_logit = logits_from_positive_prob(mean_prob)
    mean_kl = torch.stack(kls).mean() if kls else torch.tensor(0.0, device=eeg.device)
    mean_diff_loss = torch.stack(diff_losses).mean() if diff_losses else torch.tensor(0.0, device=eeg.device)
    mean_details = {key: torch.cat(values, dim=0).mean(dim=0) for key, values in details_acc.items()}
    return mean_logit, mean_prob, mean_kl, mean_diff_loss, mean_details


def aggregate_subject_rows(sample_rows: List[Dict[str, Any]], threshold: float = 0.5) -> List[Dict[str, Any]]:
    grouped: Dict[str, Dict[str, Any]] = {}
    for row in sample_rows:
        subj = str(row["subject"])
        bucket = grouped.setdefault(
            subj,
            {
                "probs": [],
                "labels": [],
                "preds": [],
                "u_eeg": [],
                "u_speech": [],
                "alpha_eeg": [],
                "alpha_speech": [],
                "sample_correct": [],
                "fold": int(row["fold"]),
            },
        )
        bucket["probs"].append(float(row["prob_mdd"]))
        bucket["labels"].append(int(row["label"]))
        bucket["preds"].append(int(row["pred"]))
        bucket["u_eeg"].append(float(row["u_eeg"]))
        bucket["u_speech"].append(float(row["u_speech"]))
        bucket["alpha_eeg"].append(float(row["alpha_eeg"]))
        bucket["alpha_speech"].append(float(row["alpha_speech"]))
        bucket["sample_correct"].append(int(row["sample_correct"]))

    subject_rows = []
    for subj in sorted(grouped.keys(), key=lambda x: int("".join(ch for ch in x if ch.isdigit()) or -1)):
        bucket = grouped[subj]
        probs = np.asarray(bucket["probs"], dtype=np.float64)
        labels = np.asarray(bucket["labels"], dtype=np.int64)
        preds = np.asarray(bucket["preds"], dtype=np.int64)
        true_label = int(round(labels.mean()))
        mean_prob = float(probs.mean())
        pred_label = int(mean_prob >= threshold)
        subject_rows.append(
            {
                "fold": int(bucket["fold"]),
                "subject": subj,
                "ground_truth": true_label,
                "ground_truth_name": label_name(true_label),
                "mean_prob_mdd": mean_prob,
                "subject_prediction": pred_label,
                "subject_prediction_name": label_name(pred_label),
                "subject_correct": int(pred_label == true_label),
                "vote_ratio_true": float(np.mean(preds == true_label)),
                "vote_ratio_pred": float(np.mean(preds == pred_label)),
                "probability_std": float(probs.std()),
                "confidence_margin": float(abs(mean_prob - threshold)),
                "mean_u_eeg": float(np.mean(bucket["u_eeg"])),
                "mean_u_speech": float(np.mean(bucket["u_speech"])),
                "mean_alpha_eeg": float(np.mean(bucket["alpha_eeg"])),
                "mean_alpha_speech": float(np.mean(bucket["alpha_speech"])),
                "sample_acc": float(np.mean(bucket["sample_correct"])),
                "val_samples": int(len(bucket["probs"])),
            }
        )
    return subject_rows


def convert_sample_rows_for_bkcad_excel(sample_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for row in sample_rows:
        rows.append(
            {
                "subject": row["subject"],
                "sample_id": row["sample_id"],
                "label_name": row["label_name"],
                "pred_name": row["pred_name"],
                "sample_correct": row["sample_correct"],
                "prob_mdd": round(float(row["prob_mdd"]), 4),
                "u_eeg": float(row["u_eeg"]),
                "u_speech": float(row["u_speech"]),
                "alpha_eeg": float(row["alpha_eeg"]),
                "alpha_speech": float(row["alpha_speech"]),
            }
        )
    return rows


def convert_subject_rows_for_casestudy_excel(subject_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for row in subject_rows:
        rows.append(
            {
                "subject": row["subject"],
                "模型": "BKCAD",
                "真实标签": row["ground_truth_name"],
                "PHQ-9": "",
                "正确的投票比例": round(float(row["sample_acc"]), 4),
                "投票结果": row["subject_prediction_name"],
                "sample预测的平均值": round(float(row["mean_prob_mdd"]), 4),
                "sample预测平均值的标准差": round(float(row["probability_std"]), 4),
                "mean_alpha_eeg": float(row["mean_alpha_eeg"]),
                "mean_alpha_speech": float(row["mean_alpha_speech"]),
                "mean_u_eeg": float(row["mean_u_eeg"]),
                "mean_u_speech": float(row["mean_u_speech"]),
            }
        )
    return rows


def save_sampling_cache(output_dir: Path,
                        fold: int,
                        epoch: int,
                        rng_state: Dict[str, Any],
                        sample_rows: List[Dict[str, Any]],
                        subject_rows: List[Dict[str, Any]],
                        meta: Dict[str, Any]) -> Dict[str, str]:
    sample_csv = output_dir / f"best_acc_fold{fold}_samples.csv"
    subject_csv = output_dir / f"best_acc_fold{fold}_subjects.csv"
    meta_json = output_dir / f"best_acc_fold{fold}_sampling_meta.json"
    rng_pt = output_dir / f"best_acc_fold{fold}_rng_state.pt"
    write_rows_csv(sample_csv, sample_rows)
    write_rows_csv(subject_csv, subject_rows)
    with meta_json.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    save_rng_state(rng_pt, rng_state)
    print(f"Saved sampling cache for fold {fold} epoch {epoch} to {sample_csv.name}, {subject_csv.name}, {meta_json.name}, {rng_pt.name}")
    return {
        "sample_csv": str(sample_csv),
        "subject_csv": str(subject_csv),
        "meta_json": str(meta_json),
        "rng_state_pt": str(rng_pt),
    }

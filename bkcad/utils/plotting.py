from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import make_interp_spline


def plot_training_curves(history: List[Dict[str, float]], output_path: Path):
    """
    Draw smoothed training curves for loss and LOSO validation accuracy.
    """
    if not history:
        return

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # === 原始数据 ===
    epochs = np.array([int(h['epoch']) for h in history])
    train_loss = np.array([float(h['train_loss']) for h in history])
    val_loss = np.array([float(h['val_loss']) for h in history])
    train_acc = np.array([float(h['train_acc']) for h in history])
    val_acc = np.array([float(h['val_acc']) for h in history])
    train_auc = np.array([float(h['train_auc']) for h in history])

    # === 平滑辅助函数 ===
    def smooth_curve(x, y, n_points=300):
        """使用三次样条平滑曲线"""
        if len(x) < 4:  # 数据太少不平滑
            return x, y
        x_new = np.linspace(x.min(), x.max(), n_points)
        spline = make_interp_spline(x, y, k=3)
        y_smooth = spline(x_new)
        return x_new, y_smooth

    # === 创建画布 ===
    fig, axes = plt.subplots(2, 1, figsize=(8, 8))

    # --- Loss 曲线 ---
    x_t, y_t = smooth_curve(epochs, train_loss)
    x_v, y_v = smooth_curve(epochs, val_loss)
    axes[0].plot(x_t, y_t, label='Train Loss', linewidth=2)
    axes[0].plot(x_v, y_v, label='Val Loss', linewidth=2)
    axes[0].scatter(epochs, train_loss, color='C0', s=25, alpha=0.7)
    axes[0].scatter(epochs, val_loss, color='C1', s=25, alpha=0.7)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss Curves ')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # --- Accuracy / train AUC curves ---
    for label, data, color in [
        ('Train Acc', train_acc, 'C0'),
        ('Val Acc', val_acc, 'C1'),
        ('Train AUC', train_auc, 'C2'),
    ]:
        x_s, y_s = smooth_curve(epochs, data)
        axes[1].plot(x_s, y_s, label=label, linewidth=2, color=color)
        axes[1].scatter(epochs, data, s=25, alpha=0.7, color=color)

    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Score')
    axes[1].set_title('Accuracy / AUC ')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

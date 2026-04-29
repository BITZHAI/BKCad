import argparse

from .training import cross_validate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and evaluate BKCad with leave-one-subject-out validation.")
    parser.add_argument("--eeg_dir", type=str, required=True)
    parser.add_argument("--audio_dir", type=str, required=True)
    parser.add_argument("--labels", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./outputs_ld")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--kl_weight", type=float, default=1e-4)
    parser.add_argument("--warmup_epochs", type=int, default=10)
    parser.add_argument("--n_mc_samples", type=int, default=1)
    parser.add_argument("--eval_mc_passes", type=int, default=1)
    parser.add_argument("--eval_mc_samples", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--fusion_hidden", type=int, default=128)
    parser.add_argument("--n_heads", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--val_num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=4)
    parser.add_argument("--persistent_workers", dest="persistent_workers", action="store_true", default=True)
    parser.add_argument("--no_persistent_workers", dest="persistent_workers", action="store_false")
    parser.add_argument("--earlystop_patience", type=int, default=15)
    parser.add_argument("--save_best_global", action="store_true")
    parser.add_argument("--preload", action="store_true")
    parser.add_argument("--eeg_dim", type=int, default=200)
    parser.add_argument("--aud_dim", type=int, default=768)
    parser.add_argument("--latent_dim", type=int, default=None,
                        help="Shared latent dimension override for both EEG and audio diffusion encoders.")
    parser.add_argument("--eeg_latent_dim", type=int, default=64)
    parser.add_argument("--aud_latent_dim", type=int, default=128)
    parser.add_argument("--eeg_diff_hidden", type=int, default=128)
    parser.add_argument("--aud_diff_hidden", type=int, default=256)
    parser.add_argument("--diff_steps", type=int, default=50)
    parser.add_argument("--t_emb_dim", type=int, default=64)
    parser.add_argument("--diff_aux_loss_weight", type=float, default=1.0)
    parser.add_argument("--eeg_noise_std", type=float, default=0.0)
    parser.add_argument("--eeg_dropout_prob", type=float, default=0.0)
    parser.add_argument("--aud_dropout_prob", type=float, default=0.0)
    parser.add_argument("--eeg_scale_range", type=float, nargs=2, default=[1.0, 1.0])
    parser.add_argument("--eeg_shift_prob", type=float, default=0.0)
    parser.add_argument("--use_mil", action="store_true")
    parser.add_argument("--plot_training", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.latent_dim is not None:
        args.eeg_latent_dim = int(args.latent_dim)
        args.aud_latent_dim = int(args.latent_dim)
    cross_validate(args)


if __name__ == "__main__":
    main()

"""Fine-tune ProCAI-MPP on a MoleculeNet dataset."""

import argparse
import json
import warnings
from pathlib import Path

from config import add_encoder_options
from downstream_finetune import main
from Utils.experiment_config import apply_config
from Utils.load_utils import dataset_args


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, help="Training YAML. Defaults to configs/DATASET.yaml.")
    parser.add_argument("--print_config", action="store_true", help="Show effective options and exit.")
    dataset_args(parser)
    add_encoder_options(parser)
    parser.add_argument("--weight_dir", type=Path, default=Path("model_weight"))
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--iterate", type=int, default=5, help="Number of runs (random seeds by default).")
    parser.add_argument("--seed", type=int, help="Use consecutive seeds starting at this value.")
    parser.add_argument(
        "--seeds", nargs="+", type=int, help="Explicit seed list. Overrides --seed and --iterate."
    )
    parser.add_argument("--output_dir", type=Path, default=Path("runs"))
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--split_file", type=Path, help="Scaffold JSON with original CSV row IDs")
    split.add_argument("--ogb_split", action="store_true", help="Use the supplied OGB scaffold CSV indices.")
    parser.add_argument("--lr_1d_feat", type=float, default=1e-4)
    parser.add_argument("--lr_2d_feat", type=float, default=1e-4)
    parser.add_argument("--lr_pred", type=float, default=1e-4)
    parser.add_argument("--weight_decay_1d", type=float, default=1e-5)
    parser.add_argument("--weight_decay_2d", type=float, default=1e-5)
    parser.add_argument("--weight_decay_pred", type=float, default=1e-4)
    parser.add_argument(
        "--schedule_method", choices=["none", "cos", "cos-warm", "step", "exp", "reduce"], default="none"
    )
    parser.add_argument("--dropout_1d", type=float, default=0.2)
    parser.add_argument(
        "--fusion",
        default="dualTokenSelfAttention",
        choices=["dualTokenSelfAttention", "concat", "attention", "multiHeadAttention", "gating"],
    )
    parser.add_argument("--fusion_num_heads", type=int, default=8)
    parser.add_argument("--fusion_dropout", type=float, default=0.1)
    parser.add_argument("--fingerprints", choices=["both", "traditional", "transformer"], default="both")
    parser.add_argument(
        "--wo_traditional_fp", nargs="+", choices=["maccs", "erg", "pubchem", "ecfp"], default=[]
    )
    parser.add_argument("--freeze_1D", action="store_true")
    parser.add_argument("--freeze_2D", action="store_true")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument(
        "--input_model_weight", type=Path, help="Exact path to the pretrained ProCAI state dict"
    )
    weights.add_argument("--not_pretrain", action="store_true", help="Initialize ProCAI randomly")
    apply_config(parser, argv)
    args = parser.parse_args(argv)
    if min(args.epoch, args.iterate, args.batch_size) < 1:
        parser.error("epoch, iterate and batch_size must be positive")
    if args.seeds is not None:
        if len(set(args.seeds)) != len(args.seeds):
            parser.error("Use distinct seeds")
        if min(args.seeds) < 0 or max(args.seeds) >= 2**32:
            parser.error("Seeds must be in the range 0 to 2**32 - 1.")
        args.seed_mode = "explicit"
        args.seed = None
        args.iterate = len(args.seeds)
    elif args.seed is not None:
        if args.seed < 0 or args.seed + args.iterate > 2**32:
            parser.error("Seeds must be in the range 0 to 2**32 - 1.")
        args.seed_mode = "consecutive"
    else:
        if args.iterate > 2**32:
            parser.error("Too many runs for distinct 32-bit seeds.")
        args.seed_mode = "random"
    if args.fusion in {"attention", "multiHeadAttention"}:
        warnings.warn(
            "Historical ablation only. With one key, 'attention' ignores the fingerprint query. "
            "'multiHeadAttention' normalizes across heads. See README before interpreting results.",
            UserWarning,
        )
    return args


if __name__ == "__main__":
    options = parse_arguments()
    if options.print_config:
        print(json.dumps(vars(options), indent=2, default=str))
    else:
        main(options)

"""Shared command-line settings for both ProCAI-MPP training stages."""

import random

import numpy as np
import torch

from Models.procai import ProCAI

ENCODER_NAME = ProCAI.__name__


def _encoder_name(value):
    return ENCODER_NAME if value.lower() == ENCODER_NAME.lower() else value


def add_encoder_options(parser):
    group = parser.add_argument_group("ProCAI structure encoder")
    group.add_argument(
        "--model_2d", "--model_2d_type", type=_encoder_name, choices=[ENCODER_NAME], default=ENCODER_NAME
    )
    group.add_argument("--hidden_dim", type=int, default=512)
    group.add_argument("--num_layer_2d", type=int, default=2)
    group.add_argument("--dropout_2d", "--dropout", type=float, default=0.2)
    group.add_argument(
        "--ae_fusion_method", choices=["pham", "a", "e", "sum", "concat", "attention", "gate"], default="pham"
    )
    group.add_argument("--num_prototypes", type=int, default=16)
    group.add_argument("--grg_method", choices=["asgrg", "none"], default="asgrg")
    group.add_argument(
        "--cam_method", choices=["hierarchical_cam", "cam", "none"], default="hierarchical_cam"
    )
    group.add_argument("--top_k", type=int, default=8)
    group.add_argument("--dist_sigma", type=float, default=4.0)
    group.add_argument("--no_dist_prior", action="store_true")
    group.add_argument("--num_workers", type=int, default=0)
    group.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:0")
    group.add_argument(
        "--tasks",
        nargs="+",
        choices=["as", "sg", "phy", "sca"],
        default=["as", "sg", "phy"],
        help="Pretraining objectives or the checkpoint to load. Use sca only with a scaffold vocabulary.",
    )


def make_encoder(args):
    if min(args.num_layer_2d, args.num_prototypes, args.top_k, args.dist_sigma) <= 0:
        raise ValueError("Layer count, prototype count, top_k and dist_sigma must be positive.")
    return ProCAI(
        with_no_bond=True,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout_2d,
        num_layers=args.num_layer_2d,
        ae_fusion_method=args.ae_fusion_method,
        grg_method=args.grg_method,
        cam_method=args.cam_method,
        num_prototypes=args.num_prototypes,
        asgrg_kwargs=dict(
            num_heads=4, top_k=args.top_k, use_dist_prior=not args.no_dist_prior, dist_sigma=args.dist_sigma
        ),
    )


def checkpoint_name(args):
    fusion = args.ae_fusion_method
    if fusion == "pham":
        fusion += str(args.num_prototypes)
    tasks = "_".join(t for t in ("as", "sg", "phy", "sca") if t in args.tasks)
    name = f"{ENCODER_NAME}_{fusion}_{args.grg_method}_{args.cam_method}_{args.num_layer_2d}_{tasks}"
    if args.hidden_dim != 512:
        name += f"_d{args.hidden_dim}"
    if args.top_k != 8 or args.dist_sigma != 4 or args.no_dist_prior:
        name += f"_k{args.top_k}_sigma{args.dist_sigma:g}" + ("_nodist" if args.no_dist_prior else "")
    return name + ".pth"


def get_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

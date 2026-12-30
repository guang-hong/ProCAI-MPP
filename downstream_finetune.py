"""Train and evaluate ProCAI-MPP on a fixed scaffold split."""

import json
from datetime import datetime
from random import SystemRandom

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from config import checkpoint_name, get_device, make_encoder, seed_everything
from Models.procai_mpp import ProCAIMPP
from Utils.load_utils import FP_CACHE_KEY, REGRESSION, TASKS, input_path, table_digest
from Utils.loss_util import FinetuneLoss
from Utils.lr_schedule_factory import setup_scheduler


def resolve_seeds(args):
    if args.seeds is not None:
        return list(args.seeds)
    if args.seed is not None:
        return list(range(args.seed, args.seed + args.iterate))
    # Draw the entire plan before seed_everything resets the training RNGs.
    return SystemRandom().sample(range(2**32), args.iterate)


def load_splits(args):
    root = args.dataset_dir / args.dataset / "processed"
    cache = torch.load(root / "procai_graphs.pt", map_location="cpu", weights_only=False)
    rebuild = f"Run bash scripts/run.sh prepare {args.dataset} to rebuild all features."
    if not isinstance(cache, dict) or cache.get("features") != FP_CACHE_KEY:
        raise ValueError(f"Incompatible cached fingerprints. {rebuild}")
    graphs = cache["graphs"]
    try:
        table = input_path(args.dataset_dir, args.dataset)
    except FileNotFoundError:
        table = None  # Processed-only datasets can be moved to offline compute nodes.
    if table is not None and table_digest(table) != cache["table_sha256"]:
        raise ValueError(f"Input table changed. {rebuild}")
    split_file = args.split_file or root / "scaffold_split.json"
    if getattr(args, "ogb_split", False):
        from Utils.ogb_data import ogb_split

        retained = {int(graph.id.item()) for graph in graphs}
        split = ogb_split(root.parent, args.dataset, cache["table_sha256"], retained)
        split_file = root.parent / "split/scaffold"
    else:
        split = json.loads(split_file.read_text(encoding="utf-8"))
    if split.get("dataset") != args.dataset:
        raise ValueError(f"{split_file} does not match {args.dataset}")
    if split.get("table_sha256", cache["table_sha256"]) != cache["table_sha256"]:
        raise ValueError(f"{split_file} was generated from a different input table.")
    by_row = {int(graph.id.item()): graph for graph in graphs}
    if len(by_row) != len(graphs):
        raise ValueError(f"Duplicate graph row IDs. {rebuild}")
    keys = ("train", "valid", "test")
    rows = [idx for key in keys for idx in split[key]]
    if not all(split[k] for k in keys) or len(rows) != len(set(rows)) or set(rows) != set(by_row):
        raise ValueError("Split IDs must be disjoint and cover the retained graphs exactly once.")
    if args.split_file or getattr(args, "ogb_split", False):
        from finetune.splitters import generate_scaffold

        owners = {}
        for key in keys:
            for idx in split[key]:
                scaffold = generate_scaffold(by_row[idx].smiles, include_chirality=True)
                if owners.setdefault(scaffold, key) != key:
                    raise ValueError(f"Scaffold crosses partitions at CSV row {idx} in {split_file}.")
    widths = dict(transformer=1024, maccs=167, erg=441, pubchem=881, ecfp=1024)
    keep = []
    for name in widths:
        if name == "transformer":
            keep.append(args.fingerprints != "traditional")
        else:
            keep.append(args.fingerprints != "transformer" and name not in args.wo_traditional_fp)
    if not any(keep):
        raise ValueError("At least one fingerprint must be enabled.")
    if not all(keep):
        for graph in graphs:
            parts = graph.fingerprint.split(list(widths.values()), dim=1)
            graph.fingerprint = torch.cat([part for part, use in zip(parts, keep) if use], dim=1)
    if "conformers" in cache:
        split["conformers"] = cache["conformers"]
    return {k: [by_row[idx] for idx in split[k]] for k in keys}, split


def metric(predictions, targets, regression):
    # Aggregate over the complete partition, including the last short batch.
    if regression:
        return float((predictions - targets).square().mean().sqrt())
    scores = []
    for pred, target in zip(predictions.sigmoid().T, targets.T):
        valid = torch.isfinite(target) & (target != -1)
        if target[valid].unique().numel() == 2:
            scores.append(roc_auc_score(target[valid].numpy(), pred[valid].numpy()))
    if not scores:
        raise ValueError("ROC-AUC is undefined. No task has both classes in this partition.")
    return float(np.mean(scores))


@torch.no_grad()
def evaluate(model, loader, device, regression):
    model.eval()
    predictions, targets = [], []
    for batch in loader:
        batch = batch.to(device)
        predictions.append(model(batch).cpu())
        targets.append(batch.y.cpu())
    return metric(torch.cat(predictions), torch.cat(targets), regression)


def train_one_seed(args, partitions, seed, output):
    seed_everything(seed)
    device = get_device(args.device)
    num_tasks = TASKS[args.dataset]
    regression = args.dataset in REGRESSION
    criterion = FinetuneLoss(
        "reg" if regression else "cla", num_tasks, criterion_type="mse" if regression else "bce"
    )
    loaders = {
        key: DataLoader(
            graphs,
            batch_size=args.batch_size,
            shuffle=(key == "train"),
            num_workers=args.num_workers,
            # Creating the extra test iterators must not advance the training RNG.
            generator=torch.Generator().manual_seed(seed) if key == "test" else None,
        )
        for key, graphs in partitions.items()
    }
    model = ProCAIMPP(
        num_tasks,
        encoder=make_encoder(args),
        fingerprint_dim=partitions["train"][0].fingerprint.size(1),
        fusion=args.fusion,
        fusion_num_heads=args.fusion_num_heads,
        fusion_dropout=args.fusion_dropout,
        dropout_1d=args.dropout_1d,
    )
    if not args.not_pretrain:
        path = args.input_model_weight or args.weight_dir / checkpoint_name(args)
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing encoder {path}. Pass --input_model_weight FILE or --not_pretrain."
            )
        print(f"Loading encoder {path}")
        model.from_pretrained(path)
    model.to(device)
    if args.freeze_1D:
        model.model_1d.requires_grad_(False)
    if args.freeze_2D:
        model.model_2d.requires_grad_(False)
    optimizer = torch.optim.Adam(
        [
            dict(params=model.model_1d.parameters(), lr=args.lr_1d_feat, weight_decay=args.weight_decay_1d),
            dict(params=model.model_2d.parameters(), lr=args.lr_2d_feat, weight_decay=args.weight_decay_2d),
            dict(
                params=model.fusion_module.parameters(), lr=args.lr_pred, weight_decay=args.weight_decay_pred
            ),
            dict(
                params=model.graph_pred_linear.parameters(),
                lr=args.lr_pred,
                weight_decay=args.weight_decay_pred,
            ),
        ]
    )
    scheduler = setup_scheduler(args, optimizer)
    best_path = output / f"seed_{seed}.pth"
    best_valid = None
    with (output / f"seed_{seed}.csv").open("w", encoding="utf-8") as log:
        print("epoch,train_loss,valid_metric,test_metric", file=log)
        for epoch in range(1, args.epoch + 1):
            model.train()
            if args.freeze_1D:
                model.model_1d.eval()
            if args.freeze_2D:
                model.model_2d.eval()
            total, count = 0.0, 0
            for batch in tqdm(loaders["train"], desc=f"Seed {seed} epoch {epoch}"):
                batch = batch.to(device)
                optimizer.zero_grad()
                loss, n = criterion(model(batch), batch.y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
                loss.backward()
                optimizer.step()
                total += loss.item() * n
                count += n
            valid = evaluate(model, loaders["valid"], device, regression)
            if not np.isfinite(valid):
                raise FloatingPointError(f"Non-finite validation score at epoch {epoch}.")
            # Select before testing. Strict improvement keeps the first epoch on ties.
            if best_valid is None or (valid < best_valid if regression else valid > best_valid):
                best_valid, best_epoch = valid, epoch
                torch.save(model.state_dict(), best_path)
            epoch_test = evaluate(model, loaders["test"], device, regression)
            if not np.isfinite(epoch_test):
                raise FloatingPointError(f"Non-finite test score at epoch {epoch}.")
            print(
                f"Epoch {epoch}: train loss {total / count:.6f} | validation {valid:.6f} "
                f"| test {epoch_test:.6f}", flush=True
            )
            print(f"{epoch},{total / count},{valid},{epoch_test}", file=log, flush=True)
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(valid if regression else -valid)
            elif scheduler is not None:
                scheduler.step()
    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    retest = evaluate(model, loaders["test"], device, regression)
    if not np.isfinite(retest):
        raise FloatingPointError(f"Non-finite final retest score for seed {seed}.")
    print(
        f"Seed {seed} | best epoch {best_epoch} | validation {best_valid:.6f} | final retest {retest:.6f}",
        flush=True,
    )
    return dict(seed=seed, best_epoch=best_epoch, validation=best_valid, test=retest)


def main(args):
    partitions, split = load_splits(args)
    seeds = resolve_seeds(args)
    output = args.output_dir / args.dataset / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    print(f"ProCAI-MPP | {args.dataset} | {get_device(args.device)} | {output}")
    source = split.get("source") or args.split_file or "generated scaffold"
    sizes = {part: len(rows) for part, rows in partitions.items()}
    print(f"Split: {source} | sizes: {sizes}")
    print(f"Seeds ({args.seed_mode}): {seeds}", flush=True)
    config = dict(vars(args), seeds=seeds, evaluation_protocol="best_validation_retest")
    (output / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    (output / "scaffold_split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    results = []
    for seed in seeds:
        result = train_one_seed(args, partitions, seed, output)
        results.append(result)
        print(result)
        scores = [row["test"] for row in results]
        summary = dict(
            metric="RMSE" if args.dataset in REGRESSION else "ROC-AUC",
            evaluation_protocol=config["evaluation_protocol"],
            runs=results,
            mean=float(np.mean(scores)),
            std=float(np.std(scores)),
        )
        (output / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Final retest {summary['metric']}: {summary['mean']:.6f} +/- {summary['std']:.6f}")

"""Stage I. Self-supervised training on PCQM4Mv2."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from config import add_encoder_options, checkpoint_name, get_device, make_encoder, seed_everything
from Models.decoder import PretrainingHeads
from Utils.data_utils import MaskAtomTransform, MoleculeIterableDataset
from Utils.safety_utils import TrainingSafetyChecker, init_weights


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    add_encoder_options(parser)
    parser.add_argument("--data_root", type=Path, default=Path("dataset/pcqm4m"))
    parser.add_argument("--dataset", default="pcqm4m-v2-train")
    parser.add_argument("--with_gap", action="store_true", help="Read chunks filtered using the OGB gap map.")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--type_decoder_lr", type=float, default=2e-4)
    parser.add_argument("--decay", type=float, default=0)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--output_model_file", type=Path, help="Exact path for the final encoder state.")
    return parser.parse_args()


def do_train(model_list, loader, optimizer, device, w_as, w_sg, w_phy, w_sca):
    model, decoder = model_list
    model.train()
    decoder.train()
    checker = TrainingSafetyChecker(model, save_dir="checkpoints_debug", grad_clip_threshold=2000.0)
    final_loss = 0.0
    num_graphs = 0

    for step, batch in enumerate(tqdm(loader, desc="Training")):
        batch = batch.to(device)
        mask_idx = batch.mask_idx if hasattr(batch, "mask_idx") else None

        # ---- AttrMask：掩蔽原子属性置 0 ----
        if mask_idx is not None and mask_idx.numel() > 0:
            batch.static_x[mask_idx], batch.dynamic_x[mask_idx] = 0.0, 0.0
        # Apply Gaussian noise to all atomic coordinates.
        true_pos = batch.pos.clone()
        input_pos = true_pos.clone()
        noise = torch.randn_like(input_pos) * 0.5
        input_pos = input_pos + noise
        coord_target = noise  # [M,3] 预测位移
        graph_emb, node_emb = model(
            batch.static_x,
            batch.dynamic_x,
            input_pos,
            batch.edge_attr,
            batch.edge_index,
            batch.batch,
            batch.fg_mask,
        )
        outputs_3d = decoder(graph_emb, node_emb, mask_idx)
        # ================= 标准损失 =================
        losses = {}
        # Geometry objective: predict the added noise.
        if coord_target is not None:
            losses["denoise"] = F.mse_loss(outputs_3d["pred_noise"], coord_target)
        else:
            losses["denoise"] = torch.tensor(0.0, device=device)
        # T1b：掩蔽原子属性重建（AttrMask，CE）
        if mask_idx is not None and mask_idx.numel() > 0 and "pred_element" in outputs_3d:
            losses["mam_element"] = F.cross_entropy(outputs_3d["pred_element"], batch.y_element[mask_idx])
            losses["mam_hybrid"] = F.cross_entropy(outputs_3d["pred_hybrid"], batch.y_hybrid[mask_idx])
            losses["mam_chiral"] = F.cross_entropy(outputs_3d["pred_chiral"], batch.y_chiral[mask_idx])
            losses["mam"] = (losses["mam_element"] + losses["mam_hybrid"] + losses["mam_chiral"]) / 3.0
        else:
            losses["mam"] = torch.tensor(0.0, device=device)
        # Molecule-level regression.
        if w_phy:
            batch.y_physchem = batch.y_physchem.reshape(graph_emb.size(0), 4)
            valid_phys = ~torch.isnan(batch.y_physchem).any(dim=-1)
            if valid_phys.sum() > 0:
                losses["physchem"] = F.mse_loss(
                    outputs_3d["pred_physchem"][valid_phys], batch.y_physchem[valid_phys]
                )
            else:
                losses["physchem"] = torch.tensor(0.0, device=device)
        else:
            losses["physchem"] = torch.tensor(0.0, device=device)
        if w_sca:
            losses["scaffold"] = F.cross_entropy(outputs_3d["pred_scaffold"], batch.y_scaffold)

        total_loss = 0.0
        if w_as:
            total_loss += 1.0 * losses["mam"]
        if w_sg:
            total_loss += 1.0 * losses["denoise"]
        if w_phy:
            total_loss += 0.5 * losses["physchem"]
        if w_sca:
            total_loss += 1 * losses["scaffold"]
        if not total_loss.requires_grad:
            continue  # A MAM-only batch may contain no masked atoms.
        final_loss += total_loss.item() * batch.num_graphs
        num_graphs += batch.num_graphs
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(decoder.parameters()), max_norm=1000.0)
        if not checker.check_all(total_loss, step):
            raise FloatingPointError(f"Unstable training at step {step}")
        optimizer.step()
    if num_graphs == 0:
        raise ValueError("Empty pretraining epoch. Check input chunks and selected objectives.")
    return final_loss / num_graphs


def do_test(model_list, loader, device, w_as, w_sg, w_phy, w_sca):
    # 1. 解析模型
    model, decoder = model_list
    model.eval()
    decoder.eval()

    total_loss = 0.0
    total_samples = 0

    # 用于记录各个子任务的 loss，方便打印日志
    task_losses = {"denoise": 0.0, "mam": 0.0, "physchem": 0.0, "scaffold": 0.0}

    with torch.no_grad():
        for batch in tqdm(loader, desc="Testing"):
            batch = batch.to(device)
            mask_idx = batch.mask_idx if hasattr(batch, "mask_idx") else None
            if mask_idx is not None and mask_idx.numel() > 0:
                batch.static_x[mask_idx], batch.dynamic_x[mask_idx] = 0.0, 0.0
            true_pos = batch.pos.clone()
            input_pos = true_pos.clone()

            noise = torch.randn_like(input_pos) * 0.5
            input_pos = input_pos + noise
            coord_target = noise  # [M,3] 预测位移
            graph_emb, node_emb = model(
                batch.static_x,
                batch.dynamic_x,
                input_pos,
                batch.edge_attr,
                batch.edge_index,
                batch.batch,
                batch.fg_mask,
            )
            outputs = decoder(graph_emb, node_emb, mask_idx)
            losses = {}
            if coord_target is not None:
                losses["denoise"] = F.mse_loss(outputs["pred_noise"], coord_target)
            else:
                losses["denoise"] = torch.tensor(0.0, device=device)
            if mask_idx is not None and mask_idx.numel() > 0 and "pred_element" in outputs:
                losses["mam"] = (
                    F.cross_entropy(outputs["pred_element"], batch.y_element[mask_idx])
                    + F.cross_entropy(outputs["pred_hybrid"], batch.y_hybrid[mask_idx])
                    + F.cross_entropy(outputs["pred_chiral"], batch.y_chiral[mask_idx])
                ) / 3.0
            else:
                losses["mam"] = torch.tensor(0.0, device=device)
            if w_phy:
                batch.y_physchem = batch.y_physchem.reshape(graph_emb.size(0), 4)
                valid_phys = ~torch.isnan(batch.y_physchem).any(dim=-1)
                losses["physchem"] = (
                    F.mse_loss(outputs["pred_physchem"][valid_phys], batch.y_physchem[valid_phys])
                    if valid_phys.sum() > 0
                    else torch.tensor(0.0, device=device)
                )
            else:
                losses["physchem"] = torch.tensor(0.0, device=device)
            if w_sca:
                losses["scaffold"] = F.cross_entropy(outputs["pred_scaffold"], batch.y_scaffold)
            else:
                losses["scaffold"] = torch.tensor(0.0, device=device)

            batch_loss = 0.0
            if w_as:
                batch_loss += 1.0 * losses["mam"]
            if w_sg:
                batch_loss += 1.0 * losses["denoise"]
            if w_phy:
                batch_loss += 0.5 * losses["physchem"]
            if w_sca:
                batch_loss += 1.0 * losses["scaffold"]
            num_graphs = batch.num_graphs
            total_loss += batch_loss.item() * num_graphs
            total_samples += num_graphs
            for k in task_losses:
                task_losses[k] += losses[k].item() * num_graphs
    if not total_samples:
        raise ValueError("No held-out molecules for evaluation.")
    avg_total = total_loss / total_samples
    avg_tasks = {k: v / total_samples for k, v in task_losses.items()}
    print(
        f"\n[Test] Total: {avg_total:.4f} | Denoise: {avg_tasks['denoise']:.4f} "
        f"| MAM: {avg_tasks['mam']:.4f} | Physchem: {avg_tasks['physchem']:.4f} "
        f"| Scaffold: {avg_tasks['scaffold']:.4f}"
    )
    return avg_total


def main(args):
    seed_everything(args.seed)
    device = get_device(args.device)
    target = args.output_model_file or Path("saved_model") / checkpoint_name(args)
    target.parent.mkdir(parents=True, exist_ok=True)
    for path in [target] + [target.with_name(f"{target.stem}_e{i}.pth") for i in range(1, args.epochs)]:
        if path.exists():
            raise FileExistsError(f"{path} exists. Choose a new --output_model_file.")
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    params = dict(
        data_root=args.data_root,
        dataset_name=args.dataset,
        with_gap=args.with_gap,
        with_no_bond=True,
        transform=MaskAtomTransform(mask_ratio=0.15),
    )
    train = MoleculeIterableDataset(split="train", **params)
    heldout = MoleculeIterableDataset(split="test", **params)
    if "sca" in args.tasks and len(train.scaffold_vocab) < 2:
        raise ValueError("Run build_scaffold_vocab.py before using the optional sca objective.")
    loader_args = dict(batch_size=args.batch_size, num_workers=args.num_workers)
    train_loader, test_loader = DataLoader(train, **loader_args), DataLoader(heldout, **loader_args)
    model = make_encoder(args).to(device)
    decoder = PretrainingHeads(out_dim=model.out_dim, num_scaffolds=len(train.scaffold_vocab)).to(device)
    model.apply(init_weights)
    decoder.apply(init_weights)
    optimizer = torch.optim.Adam(
        [
            {"params": model.parameters(), "lr": args.lr},
            {"params": decoder.parameters(), "lr": args.type_decoder_lr},
        ],
        weight_decay=args.decay,
    )
    tasks = [task in args.tasks for task in ("as", "sg", "phy", "sca")]
    print(f"ProCAI | {device} | tasks={args.tasks} | output={target}")
    for epoch in range(1, args.epochs + 1):
        models = (model, decoder)
        train_loss = do_train(models, train_loader, optimizer, device, *tasks)
        test_loss = do_test(models, test_loader, device, *tasks)
        print(f"Epoch {epoch}/{args.epochs} | train={train_loss:.5f} | held-out={test_loss:.5f}")
        path = target if epoch == args.epochs else target.with_name(f"{target.stem}_e{epoch}.pth")
        torch.save(model.state_dict(), path)
        print(f"Saved encoder to {path}")


if __name__ == "__main__":
    main(parse_arguments())

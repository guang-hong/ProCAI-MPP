import torch
from torch import nn


class FinetuneLoss(nn.Module):
    def __init__(self, task_type="cla", num_tasks=1, pos_weight=None, criterion_type="huber"):
        """
        task_type: 'cla' (二分类) 或 'reg' (回归)
        num_tasks: 任务数量 (如 Tox21 是 12，BBBP 是 1)
        pos_weight: 形状为 [num_tasks] 的 Tensor，包含每个任务的全局正样本权重。
        """
        super().__init__()
        self.task_type = task_type
        self.num_tasks = num_tasks
        self.criterion_type = criterion_type

        if self.task_type == "cla":
            # 使用 BCEWithLogitsLoss，它内部自带 Sigmoid，数值更稳定
            # 传入全局计算好的 pos_weight
            if criterion_type == "bcePos":
                self.loss_fn = nn.BCEWithLogitsLoss(
                    pos_weight=pos_weight,
                    reduction="none",  # 必须设为 none，方便后续手动 mask
                )
            elif criterion_type == "bce":
                self.loss_fn = nn.BCEWithLogitsLoss(reduction="none")
            else:
                raise ValueError(f"wrong criterion_type: {self.criterion_type} for {self.task_type}")
        elif self.task_type == "reg":
            # 回归任务推荐使用 Huber Loss (Smooth L1)，对异常值比 MSE 更鲁棒
            if criterion_type == "huber":
                self.loss_fn = nn.HuberLoss(reduction="none")
            elif criterion_type == "mse":
                self.loss_fn = nn.MSELoss(reduction="none")
            else:
                raise ValueError(f"wrong criterion_type: {self.criterion_type} for {self.task_type}")
        else:
            raise ValueError("task_type must be 'classification' or 'regression'")

    def forward(self, logits, targets):
        if self.task_type == "cla":
            # 分类任务：过滤掉 -1
            valid_mask = (targets != -1) & (~torch.isnan(targets))
        else:
            # 回归任务：过滤掉 NaN
            valid_mask = ~torch.isnan(targets)

        valid_count = valid_mask.sum().item()

        if valid_count == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True), 0

        # 计算原始 loss
        targets_safe = targets.clone()
        targets_safe[~valid_mask] = 0.0  # 或用 targets_safe.nan_to_num(0.0)
        raw_loss = self.loss_fn(logits, targets_safe)

        # 应用 mask
        masked_loss = raw_loss.masked_fill(valid_mask == 0, 0.0)

        # 求平均
        loss = masked_loss.sum() / valid_count

        return loss, valid_count

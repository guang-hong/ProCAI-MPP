import os

import numpy as np
import torch


def init_weights(module):
    """对模型进行更稳定的初始化"""
    if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d)):
        if getattr(module, "zero_init", False):
            torch.nn.init.zeros_(module.weight)
        else:
            torch.nn.init.xavier_uniform_(module.weight, gain=0.5)
        if module.bias is not None:
            torch.nn.init.zeros_(module.bias)
    elif isinstance(module, (torch.nn.LayerNorm, torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
        # 不动这些归一化层
        pass


class TrainingSafetyChecker:
    def __init__(self, model, save_dir="checkpoints", grad_clip_threshold=1000.0):
        self.model = model
        self.save_dir = save_dir
        self.grad_clip_threshold = grad_clip_threshold
        os.makedirs(save_dir, exist_ok=True)

    # -------------------------------
    # 基础检测
    # -------------------------------
    def check_loss(self, loss):
        """检测 loss 是否 NaN / Inf"""
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"[Loss Warning] Loss is NaN or Inf! ({loss.item()})")
            return False
        return True

    def check_params(self):
        """检测模型参数 NaN / Inf"""
        has_issue = False
        for name, param in self.model.named_parameters():
            if torch.isnan(param).any():
                print(f"[NaN Param] {name} contains NaN values.")
                has_issue = True
            if torch.isinf(param).any():
                print(f"[Inf Param] {name} contains Inf values.")
                has_issue = True
        return not has_issue

    def check_grads(self):
        """检测梯度 NaN / Inf / 爆炸"""
        has_issue = False
        total_norm = 0.0
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any():
                    print(f"[NaN Grad] {name} grad contains NaN!")
                    has_issue = True
                if torch.isinf(param.grad).any():
                    print(f"[Inf Grad] {name} grad contains Inf!")
                    has_issue = True
                total_norm += param.grad.data.norm(2).item() ** 2
        total_norm = total_norm**0.5
        if total_norm > self.grad_clip_threshold:
            print(f"[Gradient Explosion] norm={total_norm:.2f} > {self.grad_clip_threshold}")
            has_issue = True
        return not has_issue

    # -------------------------------
    # 通用变量安全检查
    # -------------------------------
    @staticmethod
    def check_variable(var, name="variable"):
        """
        通用变量检测：
        - None
        - 空 list / tuple
        - 空 Tensor
        - NaN / Inf
        """
        # None
        if var is None:
            print(f"[Empty] {name} is None!")
            return False

        # list / tuple
        if isinstance(var, (list, tuple)):
            if len(var) == 0:
                print(f"[Empty] {name} is an empty list/tuple!")
                return False
            # 检查元素是否 None
            if any(v is None for v in var):
                print(f"[Empty] {name} contains None element!")
                return False

        # numpy array
        if isinstance(var, np.ndarray):
            if var.size == 0:
                print(f"[Empty] {name} is an empty numpy array!")
                return False
            if np.isnan(var).any():
                print(f"[NaN] {name} contains NaN values!")
                return False

        # tensor
        if isinstance(var, torch.Tensor):
            if var.numel() == 0:
                print(f"[Empty] {name} is an empty Tensor!")
                return False
            if torch.isnan(var).any():
                print(f"[NaN] {name} contains NaN values!")
                return False
            if torch.isinf(var).any():
                print(f"[Inf] {name} contains Inf values!")
                return False

        return True

    # -------------------------------
    # 统一接口
    # -------------------------------
    def handle_error(self, step=None):
        """保存出错模型"""
        fname = f"nan_model_step{step}.pt" if step is not None else "nan_model.pt"
        path = os.path.join(self.save_dir, fname)
        torch.save(self.model.state_dict(), path)
        print(f"[Saved] Model with NaN/Inf to {path}")

    def check_all(self, loss, step=None, extra_vars=None):
        """
        主检测入口
        extra_vars: dict[str, any]
            用于检测中间 tensor 或 list，例如：
            {'fp_tensor': fp_tensor, 'gnn_out': gnn_out}
        """
        ok = self.check_loss(loss)
        ok &= self.check_params()
        ok &= self.check_grads()

        if extra_vars:
            for k, v in extra_vars.items():
                ok &= self.check_variable(v, name=k)

        if not ok:
            self.handle_error(step)
            return False
        return True

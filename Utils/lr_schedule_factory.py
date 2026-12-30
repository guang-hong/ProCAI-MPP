from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    ExponentialLR,
    ReduceLROnPlateau,
    StepLR,
)


def setup_scheduler(args, optimizer, verbose=True):
    """
    设置学习率调度器

    Args:
        args: 包含调度器参数的对象
        optimizer: 优化器
        verbose: 是否打印调度器信息

    Returns:
        调度器实例，如果不需要调度则返回None
    """

    # 确保调度器方法已设置
    schedule_method = getattr(args, "schedule_method", "none").lower()

    if schedule_method == "none":
        return None
    elif schedule_method == "cos-warm":
        # 余弦退火热重启
        T_0 = getattr(args, "T_0", 10)  # 默认初始周期长度
        T_mult = getattr(args, "T_mult", 2)  # 周期倍增因子
        eta_min = getattr(args, "eta_min", 1e-6)  # 最小学习率

        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=T_0, T_mult=T_mult, eta_min=eta_min)

        if verbose:
            print(f"使用余弦退火热重启调度器: T_0={T_0}, T_mult={T_mult}, eta_min={eta_min}")

    elif schedule_method == "step":
        # 阶梯式衰减
        step_size = getattr(args, "lr_step_size", 30)  # 默认每30个epoch衰减一次
        gamma = getattr(args, "lr_step_gamma", 0.1)  # 衰减系数

        scheduler = StepLR(optimizer, step_size=step_size, gamma=gamma)

        if verbose:
            print(f"使用StepLR调度器: step_size={step_size}, gamma={gamma}")

    elif schedule_method == "exp":
        # 指数衰减
        gamma = getattr(args, "lr_step_gamma", 0.95)  # 衰减系数

        scheduler = ExponentialLR(optimizer, gamma=gamma)

        if verbose:
            print(f"使用ExponentialLR调度器: gamma={gamma}")

    elif schedule_method == "cos":
        # 余弦退火（无热重启）
        T_max = getattr(args, "T_max", args.epoch)  # 最大迭代次数
        eta_min = getattr(args, "eta_min", 1e-6)

        scheduler = CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min)

        if verbose:
            print(f"使用CosineAnnealingLR调度器: T_max={T_max}, eta_min={eta_min}")

    elif schedule_method == "reduce":
        # 基于验证集性能衰减
        factor = getattr(args, "factor", 0.1)
        patience = getattr(args, "patience", 10)
        mode = getattr(args, "mode", "min")
        threshold = getattr(args, "threshold", 1e-4)
        cooldown = getattr(args, "cooldown", 0)

        scheduler = ReduceLROnPlateau(
            optimizer,
            mode=mode,
            factor=factor,
            patience=patience,
            verbose=verbose,
            threshold=threshold,
            cooldown=cooldown,
        )

        if verbose:
            print(
                f"使用ReduceLROnPlateau调度器: mode={mode}, factor={factor}, "
                f"patience={patience}, threshold={threshold}"
            )

    else:
        # 添加更多调度器支持
        supported_methods = ["none", "cos-warm", "step", "exp", "cos", "reduce"]
        raise ValueError(f"不支持的调度器类型: {schedule_method} 支持的调度器: {supported_methods}")

    return scheduler

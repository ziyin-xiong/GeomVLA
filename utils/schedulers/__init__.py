from torch.optim.lr_scheduler import ConstantLR

from .tristage_scheduler import TriStageLRScheduler


def fetch_scheduler(type_, optimizer, train_iters):
    if type_ == "constant":
        scheduler = ConstantLR(optimizer, factor=1.0, total_iters=train_iters)
    elif type_ == "tristage":
        base_lrs = [group.get("lr", 0.0) for group in optimizer.param_groups]
        peak_lr = max(base_lrs) if base_lrs else 0.0
        scheduler = TriStageLRScheduler(
            optimizer,
            total_steps=train_iters,
            lr=peak_lr,
        )
    else:
        raise NotImplementedError

    return scheduler

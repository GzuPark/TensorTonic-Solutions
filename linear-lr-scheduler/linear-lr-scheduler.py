def linear_lr(step: int, total_steps: int, initial_lr: float, final_lr: float = 0.0, warmup_steps: int = 0) -> float:
    """
    Returns the learning rate as a float.
    """
    if step >= total_steps:
        return float(final_lr)

    if step < warmup_steps:
        return initial_lr * (step / warmup_steps)

    if not final_lr:
        return initial_lr * ((total_steps - step) / (total_steps - warmup_steps))

    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return initial_lr + progress * (final_lr - initial_lr)

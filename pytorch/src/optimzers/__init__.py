from .optimize import create_adam
from .optimize import create_adamw
from .optimize import create_sgd


def create_optimizer(
    optimizer_name,
    model,
    learning_rate,
    weight_decay=0.0,
):

    if optimizer_name == "adam":

        return create_adam(
            model=model,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )

    if optimizer_name == "adamw":

        return create_adamw(
            model=model,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )

    if optimizer_name == "sgd":

        return create_sgd(
            model=model,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )

    raise ValueError(
        f"Unknown optimizer: {optimizer_name}"
    )


__all__ = [
    "create_optimizer",
]


import torch


def create_adam(parameters, lr=1e-3, weight_decay=0.0, **kwargs):
    return torch.optim.Adam(
        parameters,
        lr=lr,
        weight_decay=weight_decay,
        **kwargs,
    )


def create_adamw(parameters,lr=1e-3,weight_decay=0.01,**kwargs,):
    return torch.optim.AdamW(
        params=parameters,
        lr=lr,
        weight_decay=weight_decay,
        **kwargs,
    )

def create_sgd(
    parameters,
    lr=1e-2,
    momentum=0.9,
    weight_decay=0.0,
    **kwargs,
):
    return torch.optim.SGD(
        parameters,
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
        **kwargs,
    )


def create_optimizer(
    parameters,
    name="adam",
    lr=None,
    weight_decay=None,
    **kwargs,
):
    name = name.lower()

    if name == "adam":
        return create_adam(
            parameters,
            lr=1e-3 if lr is None else lr,
            weight_decay=0.0 if weight_decay is None else weight_decay,
            **kwargs,
        )

    elif name == "adamw":
        return create_adamw(
            parameters,
            lr=1e-3 if lr is None else lr,
            weight_decay=1e-2 if weight_decay is None else weight_decay,
            **kwargs,
        )

    elif name == "sgd":
        return create_sgd(
            parameters,
            lr=1e-2 if lr is None else lr,
            weight_decay=0.0 if weight_decay is None else weight_decay,
            **kwargs,
        )

    else:
        raise ValueError(
            f"Unsupported optimizer: {name}. "
            "Choose from: adam, adamw, sgd."
        )
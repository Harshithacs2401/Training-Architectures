from .architectures.cnn import CNN
from .architectures.unet import UNetModel

def create_model(
    model_name="cnn",
    num_classes=10,
):

    if model_name == "cnn":
        return CNN(
            num_classes=num_classes
        )
    if model_name == "UNetModel":
            return UNetModel(
                num_classes=num_classes
            )
    
    raise ValueError(
        f"Unknown model: {model_name}"
    )

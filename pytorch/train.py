import torch

from src.data import (create_datasets,create_dataloaders,)
from src.models import create_model
from src.losses import create_loss
from src.optimzers.optimize import (create_optimizer)
from src.optimzers.scheduler import (create_scheduler)
from src.training import Trainer
import torch.nn as nn 


def main():

    # -------------------------
    # Configuration
    # -------------------------

    batch_size = 16
    num_workers = 0
    epochs = 50

    model_name = "UNetModel"
    loss_name = "instance_segmentation_loss"
    optimizer_name = "adamw"
    scheduler_name = "cosine"

    learning_rate = 0.001
    weight_decay = 0.0001

    # -------------------------
    # Device
    # -------------------------

    device = torch.device("cuda"if torch.cuda.is_available()else "cpu")
    print(f"Device: {device}")

    # -------------------------
    # Data
    # -------------------------

    # (train_dataset,validation_dataset,test_dataset) = create_datasets()
    train_dataset = torch.load(r"C:\Users\TITAN\Desktop\jwellery\dataset\datas\tensor_loader\train.pt", map_location="cpu", weights_only=True)
    validation_dataset = torch.load(r"C:\Users\TITAN\Desktop\jwellery\dataset\datas\tensor_loader\valid.pt", map_location="cpu", weights_only=True)
    test_dataset = torch.load(r"C:\Users\TITAN\Desktop\jwellery\dataset\datas\tensor_loader\test.pt", map_location="cpu", weights_only=True)

    (train_loader) = create_dataloaders(dataset=train_dataset,batch_size=batch_size,num_workers=num_workers)
    (validation_loader) = create_dataloaders(dataset=validation_dataset,batch_size=batch_size,num_workers=num_workers)
    (test_loader) = create_dataloaders(dataset=test_dataset,batch_size=batch_size,num_workers=num_workers)

    # -------------------------
    # Model
    # -------------------------

    model = create_model(model_name=model_name,num_classes=2)

    model = model.to(device)

    # -------------------------
    # Loss
    # -------------------------
    # loss_fn = instance_segmentation_loss(outputs, targets)
    loss_fn = create_loss(
        loss_name
    )

    # -------------------------
    # Optimizer
    # -------------------------
    optimizer = create_optimizer(
        name=optimizer_name,
        parameters=model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    # -------------------------
    # Scheduler
    # -------------------------

    scheduler = create_scheduler(
        scheduler_name=scheduler_name,
        optimizer=optimizer,
        epochs=epochs,
        min_lr=1e-5,
    )

    # -------------------------
    # Trainer
    # -------------------------

    trainer = Trainer(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        validation_loader=validation_loader,
        device=device,
        epochs=epochs,
        checkpoint_dir="checkpoints",
        grad_clip=1.0,
    )

    # -------------------------
    # Start Training
    # -------------------------

    trainer.train()


if __name__ == "__main__":
    main()

from src.data import (create_datasets,create_dataloaders,)
import torch
train_dataset = None
validation_dataset = None
test_dataset = None

batch_size = 2
num_workers = 0
device =  device = torch.device("cuda"if torch.cuda.is_available()else "cpu")

(train_loader) = create_dataloaders(dataset=train_dataset,batch_size=batch_size,num_workers=num_workers)
(validation_loader) = create_dataloaders(dataset=validation_dataset,batch_size=batch_size,num_workers=num_workers)
(test_loader) = create_dataloaders(dataset=test_dataset,batch_size=batch_size,num_workers=num_workers)


for i in range(0,10):
    for batch in train_dataset:
        print("Batch keys:", batch.keys())
        # Move batch to device
        # print(batch)
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["target"]
        masks = targets["masks"].to(device, non_blocking=True)
        labels = targets["labels"].to(device, non_blocking=True)
        annotation_ids = targets["annotation_ids"].to(
            device, non_blocking=True
        )
        image_ids = targets["image_id"].to(device, non_blocking=True)
        print("images:",images.shape)
        print("masks:" , masks.shape,"labels:",labels.shape, "annotation_ids:",annotation_ids.shape,"image_ids",image_ids.shape)
    i += 1
        
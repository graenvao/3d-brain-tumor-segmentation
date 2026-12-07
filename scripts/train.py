"""Train the 3D U-Net on the available BraTS patients."""

from pathlib import Path

import torch
from monai.losses import DiceFocalLoss

from dataset import create_dataloader
from model import create_model


def train() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    checkpoint = root / "output" / "unet3d_best.pth"
    checkpoint.parent.mkdir(exist_ok=True)
    train_loader = create_dataloader(data_dir, split="train")
    val_loader = create_dataloader(data_dir, split="val")

    device = torch.device("cuda")
    model = create_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = DiceFocalLoss(softmax=True, to_onehot_y=True, gamma=2.0)
    scaler = torch.amp.GradScaler("cuda")

    def batch_loss(batch):
        image = batch["image"].as_tensor().to(device)
        label = batch["label"].as_tensor().to(device)
        with torch.autocast(device_type="cuda"):
            logits = model(image)
        return criterion(logits.float(), label)

    best_loss = float("inf")
    epochs = 15
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for _ in range(8):
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                loss = batch_loss(batch)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                train_loss += loss.item()
        train_loss /= 8 * len(train_loader)

        model.eval()
        with torch.inference_mode():
            val_loss = sum(batch_loss(batch).item() for batch in val_loader) / len(val_loader)
        if val_loss < best_loss:
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(model.state_dict(), temporary)
            temporary.replace(checkpoint)
            best_loss = val_loss
        print(f"Epoch {epoch:02d}/{epochs}  train loss {train_loss:.6f}  val loss {val_loss:.6f}", flush=True)


if __name__ == "__main__":
    train()

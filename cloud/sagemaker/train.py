"""SageMaker training entry point for the dynamic-object masker.

Fine-tunes a semantic segmentation backbone on driving imagery
(Cityscapes-format labels: the dynamic classes are person, rider, car,
truck, bus, motorcycle, bicycle) and exports ONNX, which is the only
artifact the vehicle ever sees. The masking node hot-swaps the file,
so the full deployment path is: this job writes masker.onnx to the
models bucket, a fleet update copies it onto vehicles, done.

Launch (from a notebook or CI):

    from sagemaker.pytorch import PyTorch
    PyTorch(
        entry_point="train.py",
        source_dir="cloud/sagemaker",
        role=TRAINING_ROLE_ARN,
        instance_type="ml.g4dn.xlarge",
        instance_count=1,
        framework_version="2.3",
        py_version="py311",
        hyperparameters={"epochs": 12, "lr": 1e-4},
    ).fit({"training": "s3://datum-models/datasets/cityscapes/"})

The model choice (a small DeepLabV3-MobileNetV3) is deliberate: the
target compute is a Jetson-class board sharing power with the rest of
the stack, and masking runs at camera rate ahead of localization, so
latency budget beats a few points of mIoU.
"""

from __future__ import annotations

import argparse
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large

DYNAMIC_TRAIN_IDS = [11, 12, 13, 14, 15, 17, 18]  # Cityscapes dynamic classes
NUM_CLASSES = 20  # 19 Cityscapes train classes + ignore


def build_model() -> nn.Module:
    model = deeplabv3_mobilenet_v3_large(weights="DEFAULT")
    model.classifier[-1] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
    return model


def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=255)

    # Dataset loading is intentionally behind one function so the same
    # script trains on Cityscapes, a customer's labeled drive data, or
    # a mixed set. See load_dataset docstring.
    train_loader = load_dataset(args.data_dir, args.batch_size)

    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images)["out"], targets)
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"epoch {epoch + 1}/{args.epochs} loss {total / max(len(train_loader), 1):.4f}")

    export_onnx(model.cpu(), args.model_dir)


def export_onnx(model: nn.Module, model_dir: str, size: int = 384):
    """Export the artifact the vehicle actually loads."""

    class InferenceWrapper(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m(x)["out"]

    model.eval()
    dummy = torch.zeros(1, 3, size, size)
    path = os.path.join(model_dir, "masker.onnx")
    torch.onnx.export(
        InferenceWrapper(model),
        dummy,
        path,
        input_names=["image"],
        output_names=["logits"],
        opset_version=17,
    )
    print(f"exported {path}")


def load_dataset(data_dir: str, batch_size: int) -> DataLoader:
    """Cityscapes-format loader.

    Expects data_dir with leftImg8bit/ and gtFine/ in the standard
    layout. torchvision.datasets.Cityscapes handles it directly; kept
    as a seam so drive-collected data can be mixed in later.
    """
    from torchvision import transforms
    from torchvision.datasets import Cityscapes

    tf = transforms.Compose([transforms.Resize((384, 384)), transforms.ToTensor()])
    dataset = Cityscapes(
        data_dir, split="train", mode="fine", target_type="semantic",
        transform=tf,
        target_transform=transforms.Compose(
            [transforms.Resize((384, 384)), transforms.PILToTensor(),
             transforms.Lambda(lambda t: t.squeeze(0).long())]
        ),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--data-dir", default=os.environ.get("SM_CHANNEL_TRAINING", "./data"))
    parser.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "./out"))
    train(parser.parse_args())

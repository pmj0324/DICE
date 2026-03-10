from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from dataloader.collate import dino_collate_fn
from dataloader.icecube_dataset import IceCubeH5Dataset
from dataloader.transforms import DinoTwoViewTransform
from models.dino import DinoModel
from training.trainer import train_one_epoch
from utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5-path", type=str, required=True)
    parser.add_argument("--dataset-key", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    dataset = IceCubeH5Dataset(
        h5_path=args.h5_path,
        dataset_key=args.dataset_key,
        transform=DinoTwoViewTransform(),
    )
    sample = dataset[0][0]
    input_dim = int(sample.numel())

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=dino_collate_fn,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DinoModel(input_dim=input_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        loss = train_one_epoch(model, loader, optimizer, device=device)
        print(f"[epoch {epoch + 1}/{args.epochs}] loss={loss:.6f}")


if __name__ == "__main__":
    main()

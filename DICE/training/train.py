from __future__ import annotations

import argparse
from dataclasses import asdict

import torch
import yaml
from torch.utils.data import DataLoader

from DICE.dataloader.collate import dino_collate_fn
from DICE.dataloader.icecube_dataset import IceCubeH5Dataset
from DICE.dataloader.transforms import DinoTwoViewTransform
from DICE.models.dino import DinoModel
from DICE.training.trainer import train_one_epoch
from DICE.utils.config import TrainConfig
from DICE.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="DICE/configs/train.yaml")
    parser.add_argument("--h5-path", type=str, default=None)
    parser.add_argument("--dataset-key", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--noise-std", type=float, default=None)
    parser.add_argument("--dropout-p", type=float, default=None)
    return parser.parse_args()


def load_config(args: argparse.Namespace) -> TrainConfig:
    with open(args.config, "r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f) or {}

    for arg_key, cfg_key in [
        ("h5_path", "h5_path"),
        ("dataset_key", "dataset_key"),
        ("epochs", "epochs"),
        ("batch_size", "batch_size"),
        ("lr", "lr"),
        ("seed", "seed"),
        ("noise_std", "noise_std"),
        ("dropout_p", "dropout_p"),
    ]:
        value = getattr(args, arg_key)
        if value is not None:
            cfg_dict[cfg_key] = value

    return TrainConfig(**cfg_dict)


def main() -> None:
    args = parse_args()
    cfg = load_config(args)
    set_seed(cfg.seed)

    dataset = IceCubeH5Dataset(
        h5_path=cfg.h5_path,
        dataset_key=cfg.dataset_key,
        transform=DinoTwoViewTransform(noise_std=cfg.noise_std, dropout_p=cfg.dropout_p),
    )
    sample = dataset[0][0]
    input_dim = int(sample.numel())

    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=dino_collate_fn,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DinoModel(input_dim=input_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    print("train config:", asdict(cfg))
    for epoch in range(cfg.epochs):
        loss = train_one_epoch(model, loader, optimizer, device=device)
        print(f"[epoch {epoch + 1}/{cfg.epochs}] loss={loss:.6f}")


if __name__ == "__main__":
    main()

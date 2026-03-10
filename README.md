# icecube-dino

Minimal PyTorch starter structure for applying DINO-style self-supervised learning to IceCube HDF5 data.

## Project layout

- `dataloader/`: HDF5 reader, dataset, collate, augmentations
- `models/`: backbone, projection head, DINO wrapper
- `training/`: loss, EMA update, trainer loop, train entrypoint
- `utils/`: config, seed, logging, checkpoint helpers
- `configs/train.yaml`: default train config

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m training.train --config configs/train.yaml
python -m training.train --config configs/train.yaml --h5-path /path/to/data.h5 --dataset-key events
```

## Notes

- This is a baseline skeleton for fast iteration.
- Replace the backbone and transforms with IceCube-specific logic as needed.

# icecube-dino

Minimal PyTorch starter structure for applying DINO-style self-supervised learning to IceCube HDF5 data.

## Project layout

- `DICE/dataloader/`: HDF5 reader, dataset, collate, augmentations
- `DICE/models/`: backbone, projection head, DINO wrapper
- `DICE/training/`: loss, EMA update, trainer loop, train entrypoint
- `DICE/utils/`: config, seed, logging, checkpoint helpers
- `DICE/configs/train.yaml`: default train config

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m DICE.training.train --config DICE/configs/train.yaml
python -m DICE.training.train --config DICE/configs/train.yaml --h5-path /path/to/data.h5 --dataset-key events
```

## Notes

- This is a baseline skeleton for fast iteration.
- Replace the backbone and transforms with IceCube-specific logic as needed.

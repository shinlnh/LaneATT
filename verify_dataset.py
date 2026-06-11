"""Verify the CARLA dataset loads end-to-end through LaneATT's own loader.

Builds the LaneDataset for each split via the config (which parses labels,
transforms annotations to the model target format) and decodes one sample image
to confirm the image paths resolve. Run from repo root with the venv python:

    .venv\\Scripts\\python.exe verify_dataset.py
"""
from lib.config import Config


def main():
    cfg = Config("cfgs/laneatt_carla_resnet34.yml")
    for split in ["val", "test", "train"]:
        ds = cfg.get_dataset(split)
        n = len(ds)
        # touch one sample: reads the image off disk + builds the target tensor
        img, label, idx = ds[0]
        print(f"{split:5s}: {n:6d} samples | sample img {tuple(img.shape)} "
              f"| label {tuple(label.shape)} | max_lanes={ds.dataset.max_lanes}")
    print("\nDATASET OK")


if __name__ == "__main__":
    main()

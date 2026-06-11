"""Run a pretrained LaneATT model on the CARLA dataset and save visualizations.

Uses the original TuSimple-trained weights (experiments/laneatt_r34_tusimple)
with the CARLA config, and writes annotated images to outputs/carla_preds/.
Blue = ground truth, green = predicted lane that matched GT, red = predicted miss.

    python infer_carla.py [--split test] [--per-cat 2] [--ckpt <path>]
"""
import os
import argparse

import cv2
import torch
import numpy as np

from lib.config import Config

CKPT_DEFAULT = "experiments/laneatt_r34_tusimple/models/model_0100.pt"
OUT_DIR = "outputs/carla_preds"


def pick_indices(dataset, per_cat):
    """A few sample indices spread across the scene categories."""
    chosen = {}
    for i, anno in enumerate(dataset.dataset.annotations):
        cat = anno["old_anno"]["org_path"].replace("\\", "/").split("/")[0]
        chosen.setdefault(cat, [])
        if len(chosen[cat]) < per_cat:
            chosen[cat].append(i)
    out = []
    for cat in sorted(chosen):
        out.extend(chosen[cat])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--per-cat", type=int, default=2)
    ap.add_argument("--ckpt", default=CKPT_DEFAULT)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    cfg = Config("cfgs/laneatt_carla_resnet34.yml")
    model = cfg.get_model().cuda().eval()
    model.load_state_dict(torch.load(args.ckpt, weights_only=False)["model"])
    print(f"loaded weights: {args.ckpt}")

    dataset = cfg.get_dataset(args.split)
    test_params = cfg.get_test_parameters()
    idxs = pick_indices(dataset, args.per_cat)
    print(f"running on {len(idxs)} sample images from split '{args.split}'")

    with torch.no_grad():
        for idx in idxs:
            img_t, _, _ = dataset[idx]
            x = img_t.unsqueeze(0).cuda()
            output = model(x, **test_params)
            pred = model.decode(output, as_lanes=True)

            vis_in = (img_t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            vis, fp, fn = dataset.draw_annotation(idx, img=vis_in, pred=pred[0])

            name = dataset.dataset.annotations[idx]["old_anno"]["org_path"].replace("\\", "/").replace("/", "_")
            out_path = os.path.join(OUT_DIR, name)
            cv2.imwrite(out_path, vis)
            print(f"  {name}: {len(pred[0])} lanes pred | FP={fp} FN={fn} -> {out_path}")

    print(f"\nSaved visualizations to {OUT_DIR}/")


if __name__ == "__main__":
    main()

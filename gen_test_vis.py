"""Generate test visualizations: draw predicted lanes on the original CARLA images.

Runs the pretrained LaneATT model on test images and overlays each predicted lane
(one colour per lane) on the full-resolution image. Output -> outputs/test_vis/.

    python gen_test_vis.py [--split test] [--num 40] [--ckpt <path>]
"""
import os
import argparse

import cv2
import torch
import numpy as np

from lib.config import Config

CKPT_DEFAULT = "experiments/laneatt_r34_tusimple/models/model_0100.pt"
OUT_DIR = "outputs/test_vis"

# distinct bright BGR colours, one per lane
PALETTE = [(0, 255, 0), (0, 0, 255), (255, 0, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0)]


def pick_indices(dataset, num):
    """Evenly-spaced indices within each scene category for variety."""
    cats = {}
    for i, anno in enumerate(dataset.dataset.annotations):
        cat = anno["old_anno"]["org_path"].replace("\\", "/").split("/")[0]
        cats.setdefault(cat, []).append(i)
    per_cat = max(1, num // len(cats))
    out = []
    for cat in sorted(cats):
        ids = cats[cat]
        step = max(1, len(ids) // per_cat)
        out.extend(ids[::step][:per_cat])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--num", type=int, default=40)
    ap.add_argument("--ckpt", default=CKPT_DEFAULT)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    cfg = Config("cfgs/laneatt_carla_resnet34.yml")
    model = cfg.get_model().cuda().eval()
    model.load_state_dict(torch.load(args.ckpt, weights_only=False)["model"])

    dataset = cfg.get_dataset(args.split)
    test_params = cfg.get_test_parameters()
    idxs = pick_indices(dataset, args.num)
    print(f"generating {len(idxs)} visualizations from split '{args.split}'")

    with torch.no_grad():
        for idx in idxs:
            anno = dataset.dataset.annotations[idx]
            img = cv2.imread(anno["path"])          # original full-res BGR
            if img is None:
                print("  [skip] cannot read", anno["path"])
                continue
            h, w = img.shape[:2]

            img_t, _, _ = dataset[idx]
            output = model(img_t.unsqueeze(0).cuda(), **test_params)
            lanes = model.decode(output, as_lanes=True)[0]

            for li, lane in enumerate(lanes):
                pts = lane.points.copy()
                pts[:, 0] *= w
                pts[:, 1] *= h
                pts = pts.round().astype(int)
                color = PALETTE[li % len(PALETTE)]
                for p1, p2 in zip(pts[:-1], pts[1:]):
                    cv2.line(img, tuple(p1), tuple(p2), color, 6)
                for p in pts:
                    cv2.circle(img, tuple(p), 4, color, -1)

            cv2.putText(img, f"{len(lanes)} lanes", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

            name = anno["old_anno"]["org_path"].replace("\\", "/").replace("/", "_")
            cv2.imwrite(os.path.join(OUT_DIR, name), img)

    print(f"\nSaved to {OUT_DIR}/")


if __name__ == "__main__":
    main()

"""Convert the shin0412/LaneData (CARLA Town04) labels into TuSimple format.

The HF labels are JSON-lines where the FIRST line holds the shared y-samples
    {"Ys": [0, 10, ..., 710]}
and every subsequent line is one image
    {"lines": [[x...], ...], "types": [...], "image": "cat/split/000006.jpg"}

LaneATT's stock TuSimple loader expects each line to be
    {"lanes": [[x...], ...], "h_samples": [...], "raw_file": "cat/split/000006.jpg"}
and reads fixed filenames per split (see lib/datasets/tusimple.py SPLIT_FILES):
    train -> label_data_0313.json + label_data_0601.json
    val   -> label_data_0531.json
    test  -> test_label.json

So we map: train -> label_data_0313.json, val -> label_data_0531.json,
test -> test_label.json, and write an empty label_data_0601.json.

Usage (from repo root, venv python):
    python convert_carla_labels.py datasets/carla_town04
"""
import os
import sys
import json


# HF split file -> TuSimple split file expected by the loader
SPLIT_MAP = {
    "label_raw_train.json": "label_data_0313.json",
    "label_raw_val.json": "label_data_0531.json",
    "label_raw_test.json": "test_label.json",
}


def convert_one(src_path, dst_path):
    with open(src_path, "r") as f:
        raw_lines = f.read().splitlines()

    ys = json.loads(raw_lines[0])["Ys"]
    out_lines = []
    max_lanes = 0
    for line in raw_lines[1:]:
        if not line.strip():
            continue
        rec = json.loads(line)
        lanes = rec["lines"]
        max_lanes = max(max_lanes, sum(1 for lane in lanes if any(x >= 0 for x in lane)))
        out_lines.append(json.dumps({
            "lanes": lanes,
            "h_samples": ys,
            "raw_file": rec["image"],
        }))

    with open(dst_path, "w") as f:
        f.write("\n".join(out_lines))
    return len(out_lines), max_lanes


def main(root):
    overall_max = 0
    for src_name, dst_name in SPLIT_MAP.items():
        src = os.path.join(root, src_name)
        dst = os.path.join(root, dst_name)
        if not os.path.exists(src):
            print(f"[skip] {src_name} not found")
            continue
        n, ml = convert_one(src, dst)
        overall_max = max(overall_max, ml)
        print(f"{src_name:24s} -> {dst_name:22s}  {n:6d} images, max {ml} lanes")

    # The loader reads label_data_0601.json for the 'train'/'train+val' splits;
    # we keep all training data in label_data_0313.json, so make 0601 empty.
    empty = os.path.join(root, "label_data_0601.json")
    open(empty, "w").close()
    print(f"wrote empty {os.path.basename(empty)} (train split padding)")

    print(f"\nOverall max lanes across splits: {overall_max}")
    print("Set `max_lanes` in the config to a value >= this number.")


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "datasets/carla_town04"
    main(root)

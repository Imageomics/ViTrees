#!/usr/bin/env python3
"""
Predict disturbance class for every patch using a trained model,
then add a 'prediction' column to the original CSV.

Usage (GPU node):
    python predict_all_patches.py \
        --model_dir <path_to_experiment_dir> \
        --csv <input_csv> \
        --out_csv <output_csv>
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

SHARD_DIR = Path("/fs/ess/PAS2136/SAtrEes/saev/shards/8b497ad8")
TOKENS_PER_IMAGE = 256
D_MODEL = 1024


def load_activations(shard_dir: Path) -> np.ndarray:
    with open(shard_dir / "metadata.json") as f:
        meta = json.load(f)
    with open(shard_dir / "shards.json") as f:
        shards_info = json.load(f)
    has_cls = meta.get("cls_token", False)
    tokens_total = meta["content_tokens_per_example"] + (1 if has_cls else 0)
    d = meta["d_model"]
    arrays = []
    for sinfo in shards_info:
        n = sinfo["n_examples"]
        mm = np.memmap(shard_dir / sinfo["name"], dtype="float32", mode="r",
                       shape=(n, tokens_total, d))
        if has_cls:
            arrays.append(mm[:, 1:, :])
        else:
            arrays.append(mm)
    return np.concatenate(arrays, axis=0)


def find_shard_filenames(img_dir: str) -> list:
    import os
    entries = os.listdir(img_dir)
    tifs = sorted(f for f in entries if f.endswith(".tif"))
    if tifs:
        return tifs
    subdirs = [d for d in entries if os.path.isdir(os.path.join(img_dir, d))]
    if len(subdirs) == 1:
        sub = os.path.join(img_dir, subdirs[0])
        return sorted(f for f in os.listdir(sub) if f.endswith(".tif"))
    raise RuntimeError(f"Cannot determine image list from {img_dir}")


def build_model(n_classes, hidden=0):
    if hidden > 0:
        return nn.Sequential(
            nn.Linear(D_MODEL, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, n_classes))
    return nn.Linear(D_MODEL, n_classes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True,
                        help="Experiment directory containing best_model.pt and split_info.json")
    parser.add_argument("--shard_dir", type=str, default=str(SHARD_DIR))
    parser.add_argument("--img_dir", type=str,
                        default="/fs/ess/PAS2136/SAtrEes/Imagery/NEON/HARV/RGB_256px_crops_img_folder/all")
    parser.add_argument("--csv", type=str,
                        default="/fs/ess/PAS2136/SAtrEes/HARV_grid_256px_sub16_disturbance.csv")
    parser.add_argument("--out_csv", type=str,
                        default="/fs/ess/PAS2136/SAtrEes/HARV_grid_256px_sub16_disturbance_predicted.csv")
    parser.add_argument("--batch_size", type=int, default=8192)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else args.device if args.device != "auto" else "cpu")
    print(f"Device: {device}")

    # Load model info
    model_dir = Path(args.model_dir)
    split_info = json.loads((model_dir / "split_info.json").read_text())
    n_classes = split_info["n_classes"]
    class_names = split_info["class_names"]
    print(f"Model: {n_classes} classes: {class_names}")

    state = torch.load(model_dir / "best_model.pt", map_location="cpu", weights_only=True)
    hidden = state["0.weight"].shape[0] if "0.weight" in state else 0
    model = build_model(n_classes, hidden=hidden).to(device)
    model.load_state_dict(state)
    model.eval()

    # Load activations
    print("Loading activations...")
    t0 = time.time()
    acts = load_activations(Path(args.shard_dir))
    n_images = acts.shape[0]
    print(f"  {n_images} images x {TOKENS_PER_IMAGE} patches ({time.time()-t0:.1f}s)")

    # Get shard filename ordering
    print("Getting shard image order...")
    shard_filenames = find_shard_filenames(args.img_dir)
    assert len(shard_filenames) == n_images
    filename_to_idx = {fn: i for i, fn in enumerate(shard_filenames)}

    # Predict all patches in batches
    print("Running predictions on all patches...")
    t0 = time.time()
    n_total = n_images * TOKENS_PER_IMAGE
    all_preds = np.empty(n_total, dtype=np.int32)

    with torch.no_grad():
        for start in range(0, n_total, args.batch_size):
            end = min(start + args.batch_size, n_total)
            img_start = start // TOKENS_PER_IMAGE
            patch_start = start % TOKENS_PER_IMAGE
            img_end = (end - 1) // TOKENS_PER_IMAGE

            batch_acts = []
            for global_idx in range(start, end):
                img_idx = global_idx // TOKENS_PER_IMAGE
                patch_pos = global_idx % TOKENS_PER_IMAGE
                batch_acts.append(acts[img_idx, patch_pos])

            x = torch.from_numpy(np.stack(batch_acts)).to(device)
            preds = model(x).argmax(dim=1).cpu().numpy()
            all_preds[start:end] = preds

            if (start // args.batch_size) % 50 == 0:
                done = end / n_total * 100
                print(f"  {done:.1f}% ({end:,}/{n_total:,})")

    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s")

    # Map predictions to class names
    pred_names = np.array(class_names)[all_preds]

    # Build lookup: (image_file, cell_order_0based) -> prediction
    # all_preds is indexed as: filename_to_idx[image_file] * 256 + (cell_order - 1)

    # Read CSV and write with new column
    print(f"Reading CSV and writing predictions to {args.out_csv} ...")
    t0 = time.time()
    n_written = 0
    n_missing = 0

    with open(args.csv, newline="") as fin, open(args.out_csv, "w", newline="") as fout:
        reader = csv.DictReader(fin)
        fieldnames = reader.fieldnames + ["prediction"]
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()

        for row in reader:
            img_file = row["image_file"]
            cell_order = int(row["cell_order"])  # 1-based

            if img_file in filename_to_idx:
                img_idx = filename_to_idx[img_file]
                global_idx = img_idx * TOKENS_PER_IMAGE + (cell_order - 1)
                row["prediction"] = pred_names[global_idx]
            else:
                row["prediction"] = ""
                n_missing += 1

            writer.writerow(row)
            n_written += 1

    elapsed = time.time() - t0
    print(f"  Wrote {n_written:,} rows ({elapsed:.1f}s)")
    if n_missing > 0:
        print(f"  WARNING: {n_missing} rows had no matching shard image")

    # Summary stats
    from collections import Counter
    pred_counter = Counter(pred_names)
    print("\nPrediction distribution:")
    for name in class_names:
        print(f"  {name}: {pred_counter.get(name, 0):,}")

    print(f"\nOutput saved to: {args.out_csv}")


if __name__ == "__main__":
    main()

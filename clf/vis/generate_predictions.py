#!/usr/bin/env python3
"""
Run inference on each saved model to generate predictions for visualization.
Saves predictions and true labels as .npz per experiment.

Usage (GPU node or SLURM):
    python generate_predictions.py --results_dir <path_to_results>
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "clf"))

SHARD_DIR = Path("/fs/ess/PAS2136/SAtrEes/saev/shards/8b497ad8")
LABELS_NPZ = Path("/fs/ess/PAS2136/fangxun/FloraPalooza/SAtrEes/clf/output/disturbance_labels.npz")
TOKENS_PER_IMAGE = 256
D_MODEL = 1024
NO_LABEL = "_NO_LABEL_"


def load_activations(shard_dir: Path) -> np.ndarray:
    with open(shard_dir / "metadata.json") as f:
        meta = json.load(f)
    with open(shard_dir / "shards.json") as f:
        shards_info = json.load(f)
    n_images = meta["n_examples"]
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


class FilteredPatchDataset(Dataset):
    def __init__(self, acts, labels, image_indices, exclude_labels, patch_mask=None):
        self.acts = acts
        self.labels = labels
        valid = []
        for img_idx in image_indices:
            for p in range(TOKENS_PER_IMAGE):
                global_idx = img_idx * TOKENS_PER_IMAGE + p
                if labels[global_idx] in exclude_labels:
                    continue
                if patch_mask is not None and not patch_mask[global_idx]:
                    continue
                valid.append((img_idx, p))
        self.valid_indices = valid

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        img_idx, patch_pos = self.valid_indices[idx]
        x = torch.from_numpy(self.acts[img_idx, patch_pos].copy())
        y = self.labels[img_idx * TOKENS_PER_IMAGE + patch_pos]
        return x, y


def build_model(n_classes, hidden=0):
    if hidden > 0:
        return nn.Sequential(
            nn.Linear(D_MODEL, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, n_classes))
    return nn.Linear(D_MODEL, n_classes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, required=True)
    parser.add_argument("--shard_dir", type=str, default=str(SHARD_DIR))
    parser.add_argument("--labels_npz", type=str, default=str(LABELS_NPZ))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch_size", type=int, default=8192)
    parser.add_argument("--force", action="store_true",
                        help="Regenerate predictions even if predictions.npz exists")
    args = parser.parse_args()

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else args.device if args.device != "auto" else "cpu")
    print(f"Device: {device}")

    results_dir = Path(args.results_dir)
    experiments = sorted([d for d in results_dir.iterdir() if d.is_dir() and (d / "best_model.pt").exists()])
    print(f"Found {len(experiments)} experiments in {results_dir}")

    # Load shared data
    print("Loading activations...")
    acts = load_activations(Path(args.shard_dir))
    n_images = acts.shape[0]

    npz_data = np.load(args.labels_npz, allow_pickle=True)
    raw_labels = npz_data["disturb_recent_class"]
    has_label = npz_data["has_label"] if "has_label" in npz_data else np.ones(n_images, dtype=bool)

    for exp_dir in experiments:
        pred_file = exp_dir / "predictions.npz"
        if pred_file.exists() and not args.force:
            print(f"  {exp_dir.name}: predictions already exist, skipping "
                  f"(use --force to regenerate)")
            continue

        print(f"  {exp_dir.name}: generating predictions...")

        split_info = json.loads((exp_dir / "split_info.json").read_text())
        test_idx = np.array(split_info["test_image_indices"])
        n_classes = split_info["n_classes"]
        hidden = 1024 if split_info.get("n_classes") and n_classes < 1060000 else 0
        class_names = split_info.get("class_names", [])

        # Determine hidden size from model file
        state = torch.load(exp_dir / "best_model.pt", map_location="cpu", weights_only=True)
        if "0.weight" in state:
            hidden = state["0.weight"].shape[0]
        else:
            hidden = 0

        # Reconstruct filters
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        valid_mask = raw_labels != NO_LABEL
        le.fit(raw_labels[valid_mask])
        encoded_labels = np.full(len(raw_labels), -1, dtype=np.int64)
        encoded_labels[valid_mask] = le.transform(raw_labels[valid_mask])

        exclude_labels = set()
        if split_info.get("exclude_not_mapped", False):
            not_mapped_idx = int(np.where(le.classes_ == "Not Mapped")[0][0])
            exclude_labels.add(not_mapped_idx)

        # Build patch mask
        patch_mask = (encoded_labels != -1)
        if split_info.get("exclude_out_boundary", False) and "in_boundary" in npz_data:
            patch_mask = patch_mask & npz_data["in_boundary"]
        max_ys = split_info.get("max_years_since")
        if max_ys is not None:
            ys = npz_data["disturb_years_since"]
            patch_mask = patch_mask & ~np.isnan(ys) & (ys <= max_ys)
        min_yr = split_info.get("min_recent_yr")
        if min_yr is not None:
            yr = npz_data["disturb_recent_yr"]
            patch_mask = patch_mask & ~np.isnan(yr) & (yr >= min_yr)

        # Build dataset before remapping (same order as train_disturbance_classifier.py):
        # FilteredPatchDataset uses pre-remap exclude_labels; then update labels in-place.
        test_ds = FilteredPatchDataset(acts, encoded_labels, test_idx, exclude_labels, patch_mask)
        if split_info.get("exclude_not_mapped", False):
            remap = np.full(len(le.classes_), -1, dtype=np.int64)
            new_idx = 0
            for old_idx in range(len(le.classes_)):
                if old_idx not in exclude_labels:
                    remap[old_idx] = new_idx
                    new_idx += 1
            valid = encoded_labels >= 0
            remapped = np.full_like(encoded_labels, -1)
            remapped[valid] = remap[encoded_labels[valid]]
            encoded_labels = remapped
            test_ds.labels = encoded_labels

        expected_patches = split_info.get("n_test_patches")
        if expected_patches is not None and len(test_ds) != expected_patches:
            raise RuntimeError(
                f"{exp_dir.name}: test patch count mismatch "
                f"({len(test_ds)} vs {expected_patches} in split_info.json). "
                f"Check label filtering logic."
            )

        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=4, pin_memory=True)

        model = build_model(n_classes, hidden=hidden).to(device)
        model.load_state_dict(state)
        model.eval()

        all_preds, all_labels = [], []
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(device)
                pred = model(x).argmax(dim=1).cpu()
                all_preds.append(pred)
                all_labels.append(y)

        preds = torch.cat(all_preds).numpy()
        labels = torch.cat(all_labels).numpy()

        np.savez(pred_file, preds=preds, labels=labels, class_names=np.array(class_names))
        print(f"    Saved {len(preds)} predictions to {pred_file.name}")

    print("Done.")


if __name__ == "__main__":
    main()

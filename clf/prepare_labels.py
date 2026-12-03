#!/usr/bin/env python3
"""
Extract disturbance labels from the CSV and save as a numpy file,
ordered to match the shard image sequence (sorted filename / lexicographic).

The CSV provides `image_file` and `cell_order` (1-based ViT token index),
so alignment is explicit. Images in the shard folder but missing from the
CSV are assigned placeholder labels ("_NO_LABEL_") and NaN temporal values.

Output: {out_dir}/disturbance_labels.npz
  - disturb_majority:     (n_images * 256,) in shard+token order
  - disturb_recent_class: (n_images * 256,) in shard+token order
  - disturb_recent_yr:    (n_images * 256,) float32, NaN if unmapped
  - disturb_years_since:  (n_images * 256,) float32, NaN if unmapped
  - in_boundary:          (n_images * 256,) bool, True if patch is in AOP boundary
  - has_label:            (n_images,) bool, False for images missing from CSV
  - shard_filenames:      (n_images,) sorted image filenames (shard order)

Usage:
    python prepare_labels.py --csv /path/to/csv --img_dir /path/to/images \
        [--out_dir /path/to/output]
"""

import argparse
import csv
import os
import time
from collections import defaultdict

import numpy as np

CSV_PATH = "/fs/ess/PAS2136/SAtrEes/HARV_grid_256px_sub16_disturbance.csv"
IMG_DIR = "/fs/ess/PAS2136/SAtrEes/Imagery/NEON/HARV/RGB_256px_crops_img_folder/all"
DEFAULT_OUT = "/fs/ess/PAS2136/fangxun/FloraPalooza/SAtrEes/clf/output"

NO_LABEL = "_NO_LABEL_"


def find_shard_filenames(img_dir: str) -> list:
    """
    Get sorted .tif filenames matching ImgFolder ordering.
    Handles both flat directories and single-subfolder ImgFolder layouts.
    """
    # Check if img_dir itself contains .tif files
    entries = os.listdir(img_dir)
    tifs = sorted(f for f in entries if f.endswith(".tif"))
    if tifs:
        return tifs
    # Otherwise check for single subfolder (ImgFolder style)
    subdirs = [d for d in entries if os.path.isdir(os.path.join(img_dir, d))]
    if len(subdirs) == 1:
        sub = os.path.join(img_dir, subdirs[0])
        return sorted(f for f in os.listdir(sub) if f.endswith(".tif"))
    raise RuntimeError(f"Cannot determine image list from {img_dir}")


def main():
    parser = argparse.ArgumentParser(description="Extract disturbance labels from CSV")
    parser.add_argument("--csv", type=str, default=CSV_PATH)
    parser.add_argument("--img_dir", type=str, default=IMG_DIR)
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Determine shard image ordering from folder
    print(f"Scanning image directory: {args.img_dir}")
    shard_filenames = find_shard_filenames(args.img_dir)
    n_shard = len(shard_filenames)
    print(f"  {n_shard} images in shard folder")

    # 2. Parse CSV
    print(f"Reading {args.csv} ...")
    t0 = time.time()

    images = {}
    with open(args.csv, newline="") as f:
        reader = csv.DictReader(f)
        has_boundary_col = "in_boundary" in reader.fieldnames
        n_rows = 0
        for row in reader:
            n_rows += 1
            img = row["image_file"]
            idx = int(row["cell_order"]) - 1  # 0-based

            if img not in images:
                images[img] = {
                    "majority": [None] * 256,
                    "recent_class": [None] * 256,
                    "recent_yr": [np.nan] * 256,
                    "years_since": [np.nan] * 256,
                    "in_boundary": [False] * 256,
                }

            images[img]["majority"][idx] = row["disturb_majority"]
            images[img]["recent_class"][idx] = row["disturb_recent_class"]
            yr = row["disturb_recent_yr"]
            images[img]["recent_yr"][idx] = float(yr) if yr != "NA" else np.nan
            ys = row["disturb_years_since"]
            images[img]["years_since"][idx] = float(ys) if ys != "NA" else np.nan
            if has_boundary_col:
                images[img]["in_boundary"][idx] = (row["in_boundary"] == "TRUE")

    n_csv_images = len(images)
    print(f"  {n_rows} rows, {n_csv_images} images ({time.time()-t0:.1f}s)")

    # 3. Align shard order with CSV, handling missing images
    n_missing = 0
    has_label = []
    all_majority = []
    all_recent_class = []
    all_recent_yr = []
    all_years_since = []
    all_in_boundary = []

    for fn in shard_filenames:
        if fn in images:
            has_label.append(True)
            d = images[fn]
            assert None not in d["majority"], f"{fn}: missing majority labels"
            assert None not in d["recent_class"], f"{fn}: missing recent_class labels"
            all_majority.extend(d["majority"])
            all_recent_class.extend(d["recent_class"])
            all_recent_yr.extend(d["recent_yr"])
            all_years_since.extend(d["years_since"])
            all_in_boundary.extend(d["in_boundary"])
        else:
            has_label.append(False)
            n_missing += 1
            all_majority.extend([NO_LABEL] * 256)
            all_recent_class.extend([NO_LABEL] * 256)
            all_recent_yr.extend([np.nan] * 256)
            all_years_since.extend([np.nan] * 256)
            all_in_boundary.extend([False] * 256)

    if n_missing > 0:
        print(f"  WARNING: {n_missing} shard images have no CSV entry (labeled '{NO_LABEL}')")

    all_majority = np.array(all_majority, dtype=object)
    all_recent_class = np.array(all_recent_class, dtype=object)
    all_recent_yr = np.array(all_recent_yr, dtype=np.float32)
    all_years_since = np.array(all_years_since, dtype=np.float32)
    all_in_boundary = np.array(all_in_boundary, dtype=bool)
    has_label = np.array(has_label, dtype=bool)
    shard_filenames_arr = np.array(shard_filenames, dtype=object)

    assert all_majority.shape[0] == n_shard * 256

    # 4. Save
    out_path = os.path.join(args.out_dir, "disturbance_labels.npz")
    np.savez(
        out_path,
        disturb_majority=all_majority,
        disturb_recent_class=all_recent_class,
        disturb_recent_yr=all_recent_yr,
        disturb_years_since=all_years_since,
        in_boundary=all_in_boundary,
        has_label=has_label,
        shard_filenames=shard_filenames_arr,
    )
    print(f"  Saved to {out_path}")
    print(f"  Total shard images: {n_shard} (with label: {has_label.sum()}, "
          f"missing: {n_missing})")
    print(f"  disturb_majority unique:     {len(np.unique(all_majority[all_majority != NO_LABEL]))}")
    print(f"  disturb_recent_class unique: {len(np.unique(all_recent_class[all_recent_class != NO_LABEL]))}")
    valid_yr = all_recent_yr[~np.isnan(all_recent_yr)]
    if len(valid_yr) > 0:
        print(f"  disturb_recent_yr: non-NaN {len(valid_yr)}, "
              f"range [{valid_yr.min():.0f}, {valid_yr.max():.0f}]")
    valid_ys = all_years_since[~np.isnan(all_years_since)]
    if len(valid_ys) > 0:
        print(f"  disturb_years_since: non-NaN {len(valid_ys)}, "
              f"range [{valid_ys.min():.0f}, {valid_ys.max():.0f}]")
    print(f"  in_boundary: {all_in_boundary.sum():,} TRUE "
          f"({100*all_in_boundary.sum()/len(all_in_boundary):.1f}%)")
    print(f"  First 3 shard files: {shard_filenames[:3]}")
    print(f"  Last  3 shard files: {shard_filenames[-3:]}")


if __name__ == "__main__":
    main()

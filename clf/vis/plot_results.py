#!/usr/bin/env python3
"""
Generate visualization plots from classification results.

Reads classification_report.txt and predictions.npz from each experiment
subdirectory and produces:
  1. Accuracy & balanced accuracy bar chart across experiments
  2. Per-class precision/recall/f1 bar charts across experiments
  3. Per-experiment confusion matrices
  4. Per-experiment per-class precision/recall/f1 bar charts

Usage:
    python plot_results.py --results_dir <path> [--out_dir <path>]
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
})


def parse_report(report_path: Path) -> dict:
    """Parse classification_report.txt to extract metrics."""
    text = report_path.read_text()
    result = {}

    # Accuracy and balanced accuracy
    m = re.search(r"Accuracy:\s+([\d.]+)", text)
    result["accuracy"] = float(m.group(1)) if m else None
    m = re.search(r"Balanced accuracy:\s+([\d.]+)", text)
    result["balanced_accuracy"] = float(m.group(1)) if m else None

    # Max years since
    m = re.search(r"Max years since:\s+([\d.]+)", text)
    result["max_years_since"] = float(m.group(1)) if m else None

    # Per-class metrics from sklearn classification_report format
    classes = {}
    # Match lines like: "   class name       0.48      0.45      0.46     72475"
    pattern = re.compile(
        r"^\s*(.+?)\s{2,}([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s*$", re.MULTILINE
    )
    for m in pattern.finditer(text):
        name = m.group(1).strip()
        if name in ("accuracy", "macro avg", "weighted avg"):
            continue
        classes[name] = {
            "precision": float(m.group(2)),
            "recall": float(m.group(3)),
            "f1": float(m.group(4)),
            "support": int(m.group(5)),
        }
    result["classes"] = classes
    return result


def get_experiment_label(name: str) -> str:
    """Convert directory name to display label."""
    if name == "all-years":
        return "All years"
    m = re.match(r"recent-(\d+)-years", name)
    if m:
        return f"≤{m.group(1)} yrs"
    return name


def class_name_to_filename(name: str) -> str:
    """Convert class name to a safe filename slug."""
    slug = re.sub(r"[^\w]+", "_", name.strip()).strip("_")
    return slug or "unknown"


def plot_accuracy_comparison(experiments: dict, out_dir: Path):
    """Bar chart comparing accuracy and balanced accuracy across experiments."""
    names = list(experiments.keys())
    labels = [get_experiment_label(n) for n in names]
    accs = [experiments[n]["accuracy"] for n in names]
    bal_accs = [experiments[n]["balanced_accuracy"] for n in names]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.5), 5))
    bars1 = ax.bar(x - width/2, accs, width, label="Accuracy", color="#4C72B0")
    bars2 = ax.bar(x + width/2, bal_accs, width, label="Balanced Accuracy", color="#DD8452")

    ax.set_xlabel("Temporal Filter")
    ax.set_ylabel("Score")
    ax.set_title("Accuracy & Balanced Accuracy by Temporal Filter")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for bar in bars1 + bars2:
        h = bar.get_height()
        ax.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    fig.savefig(out_dir / "accuracy_comparison.png")
    plt.close(fig)
    print(f"  Saved accuracy_comparison.png")


def plot_per_class_metrics_comparison(experiments: dict, out_dir: Path):
    """Per-class precision/recall/f1 across temporal filters."""
    exp_names = list(experiments.keys())
    x_labels = [get_experiment_label(n) for n in exp_names]

    all_classes = set()
    for report in experiments.values():
        for name, metrics in report["classes"].items():
            if metrics["support"] > 0:
                all_classes.add(name)

    if not all_classes:
        return

    per_class_dir = out_dir / "per_class_metrics"
    per_class_dir.mkdir(parents=True, exist_ok=True)

    for class_name in sorted(all_classes):
        precision, recall, f1 = [], [], []
        for exp_name in exp_names:
            cls = experiments[exp_name]["classes"].get(class_name)
            if cls and cls["support"] > 0:
                precision.append(cls["precision"])
                recall.append(cls["recall"])
                f1.append(cls["f1"])
            else:
                precision.append(np.nan)
                recall.append(np.nan)
                f1.append(np.nan)

        x = np.arange(len(exp_names))
        width = 0.25
        fig, ax = plt.subplots(figsize=(max(10, len(exp_names) * 2), 5))
        ax.bar(x - width, precision, width, label="Precision", color="#4C72B0")
        ax.bar(x, recall, width, label="Recall", color="#55A868")
        ax.bar(x + width, f1, width, label="F1-score", color="#DD8452")

        ax.set_xlabel("Temporal Filter")
        ax.set_ylabel("Score")
        ax.set_title(f"Per-class Metrics — {class_name}")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        fname = f"metrics_{class_name_to_filename(class_name)}.png"
        fig.savefig(per_class_dir / fname)
        plt.close(fig)
        print(f"  Saved per_class_metrics/{fname}")


def plot_per_class_metrics(exp_name: str, report: dict, out_dir: Path):
    """Grouped bar chart of precision/recall/f1 for each class in one experiment."""
    classes = report["classes"]
    # Only plot classes with support > 0
    active = {k: v for k, v in classes.items() if v["support"] > 0}
    if not active:
        return

    names = list(active.keys())
    short_names = [n.replace("Silviculture - ", "Silv-").replace("Agricultural ", "Agri-")
                   for n in names]
    precision = [active[n]["precision"] for n in names]
    recall = [active[n]["recall"] for n in names]
    f1 = [active[n]["f1"] for n in names]

    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.2), 5))
    ax.bar(x - width, precision, width, label="Precision", color="#4C72B0")
    ax.bar(x, recall, width, label="Recall", color="#55A868")
    ax.bar(x + width, f1, width, label="F1-score", color="#DD8452")

    label = get_experiment_label(exp_name)
    ax.set_title(f"Per-class Metrics — {label}")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_dir / f"per_class_{exp_name}.png")
    plt.close(fig)
    print(f"  Saved per_class_{exp_name}.png")


def plot_confusion_matrix(exp_name: str, pred_file: Path, out_dir: Path):
    """Confusion matrix heatmap for one experiment."""
    data = np.load(str(pred_file), allow_pickle=True)
    preds = data["preds"]
    labels = data["labels"]
    class_names = data["class_names"].tolist() if "class_names" in data else None

    # Only include classes with test support in y_true
    if class_names:
        active_classes = [i for i in range(len(class_names))
                          if np.sum(labels == i) > 0]
        active_names = [class_names[i] for i in active_classes]
    else:
        active_classes = sorted(set(labels.tolist()))
        active_names = [str(c) for c in active_classes]

    if len(active_classes) == 0:
        return

    cm = confusion_matrix(labels, preds, labels=active_classes)
    # Normalize by row (true class)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    short_names = [n.replace("Silviculture - ", "Silv-").replace("Agricultural ", "Agri-")
                   for n in active_names]

    fig, ax = plt.subplots(figsize=(max(7, len(active_classes) * 0.9),
                                    max(6, len(active_classes) * 0.8)))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=short_names, yticklabels=short_names,
                vmin=0, vmax=1, ax=ax, cbar_kws={"label": "Fraction"})
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    label = get_experiment_label(exp_name)
    ax.set_title(f"Confusion Matrix (normalized) — {label}")
    plt.tight_layout()
    fig.savefig(out_dir / f"confusion_matrix_{exp_name}.png")
    plt.close(fig)
    print(f"  Saved confusion_matrix_{exp_name}.png")


def main():
    parser = argparse.ArgumentParser(description="Plot classification results")
    parser.add_argument("--results_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default=None,
                        help="Output directory for plots (default: results_dir/plots)")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir) if args.out_dir else results_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Discover experiments
    exp_dirs = sorted([d for d in results_dir.iterdir()
                       if d.is_dir() and (d / "classification_report.txt").exists()])

    # Custom sort: all-years last, recent-X sorted by X
    def sort_key(d):
        name = d.name
        if name == "all-years":
            return (1, 999)
        m = re.match(r"recent-(\d+)-years", name)
        if m:
            return (0, int(m.group(1)))
        return (2, 0)

    exp_dirs = sorted(exp_dirs, key=sort_key)
    print(f"Found {len(exp_dirs)} experiments: {[d.name for d in exp_dirs]}")

    # Parse all reports
    experiments = {}
    for d in exp_dirs:
        report = parse_report(d / "classification_report.txt")
        experiments[d.name] = report

    # 1. Accuracy comparison bar chart
    print("\nGenerating accuracy comparison...")
    plot_accuracy_comparison(experiments, out_dir)

    # 2. Per-class metrics across experiments
    print("\nGenerating per-class metrics comparisons...")
    plot_per_class_metrics_comparison(experiments, out_dir)

    # 3 & 4. Per-experiment plots
    for d in exp_dirs:
        exp_name = d.name
        report = experiments[exp_name]

        # Per-class metrics bar chart
        print(f"\nGenerating per-class metrics for {exp_name}...")
        plot_per_class_metrics(exp_name, report, out_dir)

        # Confusion matrix (only if predictions exist)
        pred_file = d / "predictions.npz"
        if pred_file.exists():
            split_info_path = d / "split_info.json"
            if split_info_path.exists():
                split_info = json.loads(split_info_path.read_text())
                data = np.load(str(pred_file), allow_pickle=True)
                expected = split_info.get("n_test_patches")
                actual = len(data["labels"])
                if expected is not None and actual != expected:
                    print(f"  WARNING: stale predictions for {exp_name} "
                          f"({actual} patches, expected {expected}). "
                          f"Re-run generate_predictions.py --force")
            print(f"Generating confusion matrix for {exp_name}...")
            plot_confusion_matrix(exp_name, pred_file, out_dir)
        else:
            print(f"  No predictions.npz for {exp_name}, skipping confusion matrix. "
                  f"Run generate_predictions.py first.")

    print(f"\nAll plots saved to {out_dir}")


if __name__ == "__main__":
    main()

#!/bin/bash
#SBATCH --account=pas2136
#SBATCH --job-name=visualize_results
#SBATCH --time=1:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mail-type=ALL
#SBATCH --mail-user=liu.12122@osu.edu
#SBATCH --output=slurm_output/visualize_results.out.%j

set -x

cd /fs/ess/PAS2136/fangxun/FloraPalooza/SAtrEes/clf/vis

RESULTS_DIR="/fs/ess/PAS2136/fangxun/FloraPalooza/SAtrEes/clf/output/v2_256px/MLP_1024_balanced_no-not-mapped"

echo "=== Generating predictions: $(date) ==="
python generate_predictions.py --results_dir "$RESULTS_DIR"

echo "=== Plotting results: $(date) ==="
python plot_results.py --results_dir "$RESULTS_DIR"

echo "=== Done: $(date) ==="

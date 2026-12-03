#!/bin/bash
#SBATCH --account=pas2136
#SBATCH --job-name=predict_all_patches
#SBATCH --time=1:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=liu.12122@osu.edu
#SBATCH --output=slurm_output/predict_all_patches.out.%j

set -x

cd /fs/ess/PAS2136/fangxun/FloraPalooza/SAtrEes/clf

MODEL_DIR="/fs/ess/PAS2136/fangxun/FloraPalooza/SAtrEes/clf/output/v2_256px/MLP_1024_balanced_no-not-mapped/all-years"

echo "=== Predicting all patches: $(date) ==="
python predict_all_patches.py \
    --model_dir "$MODEL_DIR" \
    --out_csv /fs/ess/PAS2136/SAtrEes/HARV_grid_256px_sub16_disturbance_predicted.csv

echo "=== Done: $(date) ==="

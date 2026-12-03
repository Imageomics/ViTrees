#!/bin/bash
#SBATCH --account=pas2136
#SBATCH --job-name=train_disturbance_classifier
#SBATCH --time=1:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mail-type=ALL
#SBATCH --mail-user=liu.12122@osu.edu
#SBATCH --output=slurm_output/train_disturbance_classifier.out.%j

set -x

cd /fs/ess/PAS2136/fangxun/FloraPalooza/SAtrEes/clf

echo "=== Job started: $(date) ==="

# Step 1: prepare labels
if [ ! -f output/disturbance_labels.npz ]; then
    echo "--- Preparing labels ---"
    python prepare_labels.py \
        --csv /fs/ess/PAS2136/SAtrEes/HARV_grid_256px_sub16_disturbance.csv \
        --img_dir /fs/ess/PAS2136/SAtrEes/Imagery/NEON/HARV/RGB_256px_crops_img_folder/all \
        --out_dir output
fi

# Step 2: train classifier (default: disturb_recent_class, 10 classes)
echo "--- Training classifier ---"
python train_disturbance_classifier.py \
    --target disturb_recent_class \
    --balanced \
    --exclude_not_mapped \
    --max_years_since 100 \
    --epochs 30 \
    --batch_size 4096 \
    --lr 1e-3 \
    --hidden 1024 \
    --out_dir output/v2_256px/MLP_1024_balanced_no-not-mapped/recent-100-years

echo "=== Job finished: $(date) ==="

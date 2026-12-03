#!/bin/bash
#SBATCH --account=PAS2136
#SBATCH --job-name=save_activations_HARV
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mail-type=ALL
#SBATCH --mail-user=liu.12122@osu.edu
#SBATCH --output=slurm_output/save_activations_HARV.out.%j

set -x

cd /fs/ess/PAS2136/fangxun/FloraPalooza/SAtrEes

uv run saes/launch.py shards \
    --cfg.shards-root /fs/ess/PAS2136/SAtrEes/saev/shards/ \
    --cfg.family dinov3 \
    --cfg.ckpt /fs/scratch/PAS2136/jbeattie/models/dino/dinov3_vitl16_pretrain_sat493m-noclslocal.pth \
    --cfg.n-workers 1 \
    --cfg.d-model 1024 \
    --cfg.layers -2 \
    --cfg.content-tokens-per-example 256 \
    cfg.data:img-folder \
    --cfg.data.root /fs/ess/PAS2136/SAtrEes/Imagery/NEON/HARV/RGB_256px_crops_img_folder/

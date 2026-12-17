#!/bin/bash
#SBATCH --job-name=test
#SBATCH --time=7-00:00:00
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G

nvidia-smi

# 1. Conda 초기화 스크립트 로드
source "$(conda info --base)/etc/profile.d/conda.sh"

# 2. 가상환경 활성화
conda activate inference-test

module unload cuda
VLLM_USE_FLASHINFER_SAMPLER=0 
python vllm_test.py
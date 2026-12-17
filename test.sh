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

# 3. 테스트 실행 (vllm_test.py는 실험 프로젝트에 둔 테스트 스크립트로, 이 저장소에는 없음)
#    FlashInfer 커널을 설치하지 않은 환경이라 FlashInfer sampler를 끄고 실행
VLLM_USE_FLASHINFER_SAMPLER=0 python vllm_test.py

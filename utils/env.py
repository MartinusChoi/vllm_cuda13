import torch

def check_gpu() -> None:
    """
    torch가 CUDA를 쓸 수 없으면 vLLM 엔진 생성이 실패하므로 먼저 확인한다.
    is_available()과 device_count()는 CUDA context를 만들지 않으므로 vLLM worker 생성에 영향이 없다.
    """
    print(f"📍 torch {torch.__version__} (CUDA {torch.version.cuda}), "
          f"📍 cuda available={torch.cuda.is_available()}, devices={torch.cuda.device_count()}")
    if not torch.cuda.is_available():
        raise SystemExit(
            "⚠️ GPU를 쓸 수 없습니다. GPU가 할당된 노드인지(nvidia-smi), 드라이버가 580 이상(CUDA 13)인지 확인하세요."
        )
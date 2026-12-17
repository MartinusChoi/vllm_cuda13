from vllm import LLM

def build_backbone(
    model: str,
    max_model_len: int,
    gpu_memory_utilization: float = 0.90,
    tensor_parallel_size: int = 1,
    enable_prefix_caching: bool = True,
    seed: int = 42,
) -> LLM:
    """
    모델 가중치를 GPU에 올리고 KV cache 공간을 미리 잡는다 (프로세스당 한 번).
    처음 실행하면 허깅페이스에서 모델을 내려받는다 (~/.cache/huggingface/hub).
    """
    return LLM(
        model=model,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,    # GPU VRAM 중 vLLM이 선점할 비율 (가중치 + KV cache)
        tensor_parallel_size=tensor_parallel_size,        # 모델을 나눠 올릴 GPU 수
        enable_prefix_caching=enable_prefix_caching,      # 같은 system prompt 등 공통 prefix의 KV cache 재사용
        seed=seed,
    )
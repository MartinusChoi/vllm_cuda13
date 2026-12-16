from typing import Dict, Optional, Any

MODEL_DOWNLOAD_DIR = None  # 모델 캐시 경로 (None이면 ~/.cache/huggingface/hub)

DEFAULT_TEMPERATURE = 0.0
DEFAULT_TOP_P = 1.0
DEFAULT_MAX_TOKENS = 2048
DEFAULT_ENABLE_THINKING = False  # True/False: on/off, None: Chat Template에 넘기지 않음

SAMPLING_PRESETS: Dict[Optional[bool], Dict[str, Any]] = {
    None: {"temperature": 0.0, "top_p": 1.0, "max_tokens": 1024},
    True: {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "max_tokens": 16384},
    False: {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "max_tokens": 1024},
}
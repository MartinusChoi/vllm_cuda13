from dataclasses import dataclass, field
from typing import Dict, Any, Optional

@dataclass(frozen=True)
class InferenceOutput:
    """단일 프롬프트/대화에 대한 추론 결과와 토큰 메타데이터."""

    content: str
    finish_reason: Optional[str]

    input_tokens: int
    output_tokens: int

    raw_content: str = field(default="")
    sampling_params: Dict[str, Any] = field(default_factory=dict)
    enable_thinking: Optional[bool] = None

    @property
    def truncated(self) -> bool:
        """max_tokens(또는 max_model_len)에 도달해 생성이 중간에 잘렸는지 여부"""
        return self.finish_reason == "length"
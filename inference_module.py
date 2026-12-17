"""
CUDA 13.0 환경 vLLM Inference Module (CUDA 13+ 노드, vllm==0.35.0)

    0. GPU 확인       : torch가 CUDA를 쓸 수 있는지 먼저 확인한다
    1. Backbone 생성  : vllm.LLM으로 모델을 GPU에 올린다
    2. 입력 형식 맞추기 : 대화를 {"role", "content"} 메시지 리스트로 만든다
    3. 답변 생성       : SamplingParams를 정하고 llm.chat으로 여러 대화를 한 번에 생성한다
    4. 답변 파싱       : RequestOutput에서 텍스트·토큰 수·종료 이유를 꺼내고 <think> 블록을 분리한다
"""

from typing import Dict, List, Any

from vllm import SamplingParams

from .utils.build import build_backbone
from .utils.env import check_gpu
from .utils.parse import output_parse
from .utils.settings import MODEL, MAX_MODEL_LEN, SAMPLING

Message = Dict[str, str]

class VLLMInferenceModule:
    """
    CUDA 13+ 환경에서 vLLM을 이용한 추론 모듈.
    """
    def __init__(
        self,
        model: str = MODEL,
        max_model_len: int = MAX_MODEL_LEN,
    ):
        # torch가 CUDA를 쓸 수 없으면 vLLM 엔진 생성이 실패하므로 먼저 확인
        check_gpu()

        # vLLM LLM 객체 생성 (모델 가중치 + KV cache를 GPU에 올림)
        self.llm = build_backbone(
            model=model,
            max_model_len=max_model_len,
        )

    def chat(
        self,
        conversation: List[Message],
        enable_thinking: bool = False,
    ) -> Dict[str, Any]:
        """
        단일 대화를 llm.chat 한 번으로 생성한다. vLLM이 Chat Template 적용·토큰화·배칭을 모두 처리하고,
        결과는 입력과 같은 순서로 돌아온다. chat_template_kwargs는 호출 단위라서 thinking 모드별로 따로 호출한다.
        """
        return self.chat_batch([conversation], enable_thinking=enable_thinking)[0]

    def chat_batch(
        self,
        conversations: List[List[Message]],
        enable_thinking: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        여러 대화를 llm.chat 한 번으로 생성한다. vLLM이 Chat Template 적용·토큰화·배칭을 모두 처리하고,
        결과는 입력과 같은 순서로 돌아온다. chat_template_kwargs는 호출 단위라서 thinking 모드별로 따로 호출한다.
        """
        sampling_params = SamplingParams(**SAMPLING[enable_thinking])
        outputs = self.llm.chat(
            conversations,
            sampling_params=sampling_params,
            use_tqdm=False,
            chat_template_kwargs={"enable_thinking": enable_thinking}
        )
        results = [output_parse(output) for output in outputs]
        return results
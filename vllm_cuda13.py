
from typing import Optional, Dict, Any, Sequence, List

from vllm import LLM, SamplingParams

from utils.settings import (
    MODEL_DOWNLOAD_DIR,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    DEFAULT_MAX_TOKENS,
    DEFAULT_ENABLE_THINKING,
    SAMPLING_PRESETS,
)
from utils.normalize import normalize_messages
from utils.output import InferenceOutput

# chat_batch에서 enable_thinking을 생략했는지 구분하기 위한 표식.
# None은 "Chat Template에 넘기지 않음"이라는 별도 의미가 있으므로 기본값으로 쓸 수 없다.
_UNSET = object()

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"


class VLLMInference:
    """
    vLLM 엔진을 래핑하여 추론을 수행하는 클래스.
    모델 가중치는 생성 시 한 번만 GPU VRAM에 로드되므로, 프로세스당 하나만 만들어 공유한다.

    효율을 위한 원칙
    - Chat Template 적용·토큰화·스케줄링은 모두 vLLM(`LLM.chat` / `LLM.generate`)에 맡기고, 이 클래스에서는 토큰화하지 않는다.
    - vLLM은 한 번의 호출로 받은 요청을 continuous batching으로 함께 처리하므로,
      프롬프트를 하나씩 chat()으로 부르지 말고 가능한 한 모아서 chat_batch / complete_batch로 한 번에 넘긴다.
    - 프롬프트가 max_model_len을 넘는 경우 따로 검사하지 않는다. vLLM이 그 배치 전체를 거절하고 예외를 그대로 올린다.
    """

    def __init__(
        self,
        # 모델 및 GPU 자원
        model: str = "Qwen/Qwen3-8B",               # 허깅페이스 모델 ID 또는 로컬 경로
        tensor_parallel_size: int = 1,              # 모델을 나눠 올릴 GPU 수
        gpu_memory_utilization: float = 0.90,       # 전체 GPU VRAM 중 vLLM이 선점할 비율
        max_model_len: Optional[int] = 32768,       # 최대 컨텍스트 길이 (입력 + 출력). None이면 모델 설정값
        dtype: str = "auto",                        # 가중치 dtype ("auto", "bfloat16", "float16")

        # 연산 속도 및 캐싱
        enable_prefix_caching: bool = True,         # 공통 prefix(system prompt, few-shot 등)의 KV cache 재사용

        # 다운로드 및 재현성
        trust_remote_code: bool = False,                          # 허깅페이스 모델의 커스텀 코드 실행 허용 여부
        download_dir: Optional[str] = MODEL_DOWNLOAD_DIR,         # 모델 캐시 경로 (None이면 ~/.cache/huggingface/hub)
        seed: int = 42,                                           # 엔진 랜덤 시드

        # 기본 Sampling Params (호출 시 override 가능)
        # None이면 추론 모드별 SAMPLING_PRESETS 값을 쓰고, 값을 주면 모드와 관계없이 그 값으로 고정
        default_temperature: Optional[float] = DEFAULT_TEMPERATURE,
        default_top_p: Optional[float] = DEFAULT_TOP_P,
        default_max_tokens: Optional[int] = DEFAULT_MAX_TOKENS,

        # 추론 모드 (호출 시 'enable_thinking='으로 override 가능)
        default_enable_thinking: Optional[bool] = DEFAULT_ENABLE_THINKING,  # True/False: on/off, None: Chat Template에 넘기지 않음

        # 그 밖의 엔진 인자를 vllm.LLM에 그대로 넘긴다 (예: enforce_eager, max_num_seqs, kv_cache_dtype, quantization).
        # 위에서 이름으로 받는 인자와 겹치면 이 값이 우선한다.
        engine_kwargs: Optional[Dict[str, Any]] = None,
    ):
        self.model_name = model
        self.engine_kwargs = dict(engine_kwargs or {})

        print(f"📍 Initializing vLLM engine ({model})...")
        llm_kwargs: Dict[str, Any] = dict(
            model=model,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            dtype=dtype,
            enable_prefix_caching=enable_prefix_caching,
            trust_remote_code=trust_remote_code,
            download_dir=download_dir,
            seed=seed,
        )
        if max_model_len is not None:
            llm_kwargs["max_model_len"] = max_model_len
        llm_kwargs.update(self.engine_kwargs)

        self.llm = LLM(**llm_kwargs)
        self.tokenizer = self.llm.get_tokenizer()
        # 엔진이 실제로 확정한 값을 쓴다 (None을 넘긴 경우 모델 설정값)
        self.max_model_len: int = self.llm.model_config.max_model_len
        print(f"✅ vLLM engine initialized ({model}, max_model_len={self.max_model_len})")

        self.default_enable_thinking = default_enable_thinking
        self.default_sampling_kwargs = {
            k: v
            for k, v in {
                "temperature": default_temperature,
                "top_p": default_top_p,
                "max_tokens": default_max_tokens,
            }.items()
            if v is not None
        }

    # ------------------------------------------------------------------
    # inference interface 1 (Chat)
    # ------------------------------------------------------------------

    def chat(
        self,
        trajectory: Sequence[Any],
        **sampling_kwargs
    ) -> InferenceOutput:
        """
        [대화 단건] 대화 전체를 입력받아 InferenceOutput 1개를 반환.
        sampling_kwargs(temperature, top_p, max_tokens, stop 등 SamplingParams 인자)는 이번 호출에만 기본값을 덮어쓴다.
        enable_thinking=, chat_template_kwargs=도 함께 받는다 (chat_batch 참고).
        여러 대화를 처리할 때는 반복 호출하지 말고 chat_batch로 한 번에 넘긴다.
        """
        return self.chat_batch([trajectory], **sampling_kwargs)[0]

    def chat_batch(
        self,
        trajectories: Sequence[Sequence[Any]],
        enable_thinking: Any = _UNSET,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
        **sampling_kwargs,
    ) -> List[InferenceOutput]:
        """
        [대화 배치] 여러 대화를 `LLM.chat` 한 번으로 추론하고 입력 순서대로 InferenceOutput 리스트를 반환.
        - enable_thinking: 생략하면 생성자 기본값, True/False/None이면 이번 호출만 그 값
        - chat_template_kwargs: Chat Template에 추가로 넘길 인자 (예: gpt-oss의 reasoning_effort)
        """
        if not trajectories:
            return []
        thinking = self.default_enable_thinking if enable_thinking is _UNSET else enable_thinking
        template_kwargs = dict(chat_template_kwargs or {})
        if thinking is not None:
            template_kwargs["enable_thinking"] = thinking

        resolved_sampling_kwargs = self._resolve_sampling_kwargs(thinking, sampling_kwargs)
        outputs = self._engine().chat(
            [normalize_messages(t) for t in trajectories],
            sampling_params=SamplingParams(**resolved_sampling_kwargs),
            use_tqdm=len(trajectories) >= 10,  # 배치가 클 때만 진행바 표시
            chat_template_kwargs=template_kwargs or None,
        )
        return [self._to_output(out, resolved_sampling_kwargs, thinking, use_chat_template=True) for out in outputs]

    # ------------------------------------------------------------------
    # inference interface 2 (Text Completion)
    # ------------------------------------------------------------------

    def complete_batch(
        self,
        prompts: Sequence[str],
        **sampling_kwargs
    ) -> List[InferenceOutput]:
        """
        [텍스트 이어쓰기 배치] Chat Template 없이 프롬프트 문자열을 `LLM.generate` 한 번으로 이어쓰고
        InferenceOutput 리스트를 반환. 추론 모드는 적용되지 않는다 (enable_thinking을 넘겨도 무시).
        BOS 등 special token은 tokenizer 기본 설정대로 붙는다.
        """
        if not prompts:
            return []
        sampling_kwargs.pop("enable_thinking", None)
        resolved_sampling_kwargs = self._resolve_sampling_kwargs(None, sampling_kwargs)
        outputs = self._engine().generate(
            list(prompts),
            sampling_params=SamplingParams(**resolved_sampling_kwargs),
            use_tqdm=len(prompts) >= 10,
        )
        return [self._to_output(out, resolved_sampling_kwargs, None, use_chat_template=False) for out in outputs]

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def close(self) -> None:
        """엔진을 내려 GPU 메모리를 반환한다 (한 프로세스에서 다른 모델로 바꿀 때 사용)."""
        import gc

        if getattr(self, "llm", None) is None:
            return
        del self.llm
        self.llm = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def __enter__(self) -> "VLLMInference":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Inner methods (Sampling 설정 및 결과 변환)
    # ------------------------------------------------------------------

    def _engine(self) -> LLM:
        if self.llm is None:
            raise RuntimeError("엔진이 이미 close()되었습니다")
        return self.llm

    def _resolve_sampling_kwargs(
        self, 
        thinking: Optional[bool], 
        overrides: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        모드별 preset → 생성자에서 명시한 기본값 → 호출 시점의 override 순으로 덮어쓴 값
        (InferenceOutput.sampling_params에 그대로 기록)
        """
        params = {
            **SAMPLING_PRESETS[thinking],
            **self.default_sampling_kwargs,
            **overrides
        }
        if params.get("temperature") == 0.0:  # greedy decoding에서는 top_p가 의미 없다
            params["top_p"] = 1.0
        return params

    @staticmethod
    def _to_output(
        out: Any,
        resolved: Dict[str, Any],
        thinking: Optional[bool],
        use_chat_template: bool,
    ) -> InferenceOutput:
        """
        vLLM RequestOutput → InferenceOutput.
        후보가 여러 개(n>1)여도 첫 번째만 사용하고, chat 경로에서만 <think> 블록을 content에서 뺀다
        (추론 과정은 raw_content에 그대로 남는다).
        """
        gen = out.outputs[0]
        raw = gen.text
        content = _strip_reasoning(raw, thinking, gen.finish_reason == "length") if use_chat_template else raw
        return InferenceOutput(
            content=content,
            raw_content=raw,
            finish_reason=gen.finish_reason,
            input_tokens=len(out.prompt_token_ids or []),
            output_tokens=len(gen.token_ids),
            sampling_params=dict(resolved),
            enable_thinking=thinking if use_chat_template else None,
        )


def _strip_reasoning(raw: str, thinking: Optional[bool], truncated: bool) -> str:
    """
    생성 원문에서 <think> 블록을 뺀 최종 답변.
    - `</think>`가 있으면 마지막 `</think>` 뒤를 답변으로 본다 (template이 `<think>`를 미리 붙여 `</think>`만 있는 경우 포함).
    - `</think>` 없이 잘린 경우(think 도중 max_tokens 소진): thinking 모드이거나 `<think>`로 시작했으면 답변은 빈 문자열.
    """
    if THINK_CLOSE in raw:
        return raw.rpartition(THINK_CLOSE)[2].strip()
    if truncated and (thinking or raw.lstrip().startswith(THINK_OPEN)):
        return ""
    return raw

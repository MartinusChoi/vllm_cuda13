# vLLM Inference Module (CUDA Driver 13.0+)

CUDA 13 드라이버가 설치된 GPU 노드에서 여러 실험이 함께 쓰는 vLLM 오프라인 추론 모듈입니다.
모델을 한 번 GPU에 올려 두고, 대화나 프롬프트를 배치로 넘기면 입력 순서대로 결과를 돌려줍니다.
CUDA 12.x 드라이버 노드에서는 이 모듈이 동작하지 않으므로 별도 모듈을 사용하세요.

## 요구 환경

| 항목 | 요구사항 |
|---|---|
| NVIDIA Driver | R580 이상 (`nvidia-smi`에 `CUDA Version: 13.x`) |
| GPU | compute capability 7.5 이상 (T4, A100, L40S, H100, B200 등. V100 이하는 지원하지 않음) |
| OS / Python | Linux, Python 3.11–3.14 |
| 패키지 | `vllm==0.35.0` (CUDA 13.0용 torch 2.14.0이 함께 설치됨) |

서버의 CUDA Toolkit(`nvcc`) 버전은 상관없습니다. CUDA 런타임은 pip 패키지에 들어 있습니다.

## 구성

| 파일 | 내용 |
|---|---|
| `vllm_cuda13.py` | 추론 클래스 `VLLMInference` |
| `utils/settings.py` | 기본값: 모델 캐시 경로, sampling 기본값, thinking 모드 기본값, 모드별 preset |
| `utils/normalize.py` | 메시지 객체를 vLLM 입력 형식(`{"role", "content"}` dict)으로 변환 |
| `utils/output.py` | 결과 타입 `InferenceOutput` |

## 설치

```bash
conda create -n vllm-cu13 python=3.12 -y
conda activate vllm-cu13
pip install -r requirements.txt

# 노드 확인: driver_version 580 이상, compute_cap 7.5 이상
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
# 설치 확인: 2.14.0 13.0 0.35.0
python -c "import torch, vllm; print(torch.__version__, torch.version.cuda, vllm.__version__)"
```

## 실험 프로젝트에서 가져다 쓰기

`vllm_cuda13.py`가 `utils` 패키지를 import하므로, 이 폴더를 통째로 `sys.path`에 추가해서 씁니다.

```python
import sys
sys.path.insert(0, "/path/to/vllm-for-cuda-13+")

from vllm_cuda13 import VLLMInference
from utils.output import InferenceOutput   # 타입 힌트가 필요할 때
```

실험 프로젝트에도 `utils` 패키지가 있으면 이름이 겹쳐 둘 중 하나를 불러오지 못합니다(아래 "알려진 제약" 참고).

## 사용법

```python
from dataclasses import dataclass

@dataclass
class Message:          # role, content 속성만 있으면 어떤 객체든 됩니다
    role: str
    content: str

if __name__ == "__main__":   # vLLM은 엔진을 별도 프로세스로 띄우므로 main 가드 안에서 생성
    llm = VLLMInference(model="Qwen/Qwen3-8B", max_model_len=32768)

    # 대화 단건
    out = llm.chat([
        Message("system", "You are a helpful assistant."),
        Message("user", "1+1은?"),
    ])
    print(out.content, out.finish_reason, out.output_tokens)

    # 대화 배치: 한 번의 호출로 추론하고 입력 순서대로 반환. sampling 인자는 이번 호출에만 적용
    outs = llm.chat_batch(trajectories, enable_thinking=True, temperature=0.6, max_tokens=8192)

    # Chat Template 없는 텍스트 이어쓰기
    outs = llm.complete_batch(["The capital of France is"], max_tokens=16)

    llm.close()   # 또는 with VLLMInference(...) as llm: 로 사용
```

### 메서드

| 메서드 | 입력 | 설명 |
|---|---|---|
| `chat(trajectory, **kwargs)` | 메시지 리스트 1개 | `chat_batch`에 1개짜리 배치로 넘깁니다 |
| `chat_batch(trajectories, enable_thinking=, chat_template_kwargs=, **kwargs)` | 메시지 리스트의 리스트 | 모델의 Chat Template을 적용해 `LLM.chat`을 한 번 호출합니다 |
| `complete_batch(prompts, **kwargs)` | 문자열 리스트 | Chat Template 없이 `LLM.generate`를 한 번 호출합니다 |
| `close()` | | 엔진을 내리고 GPU 메모리를 반환합니다 |

`**kwargs`에는 `temperature`, `top_p`, `top_k`, `max_tokens`, `stop`, `seed` 등 vLLM `SamplingParams` 인자를 넘깁니다.

### 결과 `InferenceOutput`

| 필드 | 내용 |
|---|---|
| `content` | 최종 답변. chat 경로에서는 `<think>...</think>` 블록을 뺀 부분 |
| `raw_content` | 모델이 생성한 원문 (추론 과정 포함) |
| `finish_reason` | `"stop"`, `"length"` 등. `truncated` 속성은 `"length"`일 때 True |
| `input_tokens` / `output_tokens` | 입력 토큰 수 / 생성 토큰 수 (think 토큰 포함) |
| `sampling_params` | 이번 요청에 실제로 쓴 sampling 값 |
| `enable_thinking` | 이번 요청에 적용한 thinking 모드 (`complete_batch`는 None) |

think 블록 분리는 출력 내용을 보고 판단합니다. 출력에 `</think>`가 없으면 `content`와 `raw_content`가 같습니다.
`</think>` 없이 `max_tokens`에 걸려 잘린 thinking 출력은 `content`가 빈 문자열입니다.

### 설정

- **Sampling 값 결정 순서**: thinking 모드별 preset(`SAMPLING_PRESETS`) → 생성자의 `default_temperature`, `default_top_p`, `default_max_tokens` → 호출 시 인자 순서로 덮어씁니다.
  - 생성자 기본값은 `utils/settings.py`에서 가져옵니다. 현재는 `temperature=0.0`, `top_p=1.0`, `max_tokens=2048`이므로 모드와 관계없이 greedy decoding입니다.
  - 모드별 preset(예: thinking 모드의 `temperature=0.6`, `max_tokens=16384`)을 쓰려면 생성자에 `default_temperature=None`처럼 None을 넘기세요.
- **Thinking 모드**: `enable_thinking=True/False`를 Chat Template에 넘깁니다(Qwen3 등).
  - 생략하면 생성자의 `default_enable_thinking`을 씁니다. 현재 기본값은 False입니다.
  - None을 주면 템플릿에 넘기지 않습니다.
  - 그 밖의 템플릿 인자는 `chat_template_kwargs=`로 넘깁니다(예: gpt-oss의 `reasoning_effort`).
- **추가 엔진 인자**: `engine_kwargs={"enforce_eager": True, "max_num_seqs": 64, "quantization": "fp8"}`처럼 `vllm.LLM`에 그대로 전달합니다.
- **여러 GPU**: `tensor_parallel_size`로 모델을 여러 GPU에 나눠 올립니다.

### 효율적으로 쓰기

- 대화를 하나씩 `chat()`으로 반복 호출하지 말고, 모아서 `chat_batch()`로 한 번에 넘기세요. vLLM이 받은 요청을 continuous batching으로 함께 처리합니다.
- 엔진은 프로세스당 하나만 만들어 공유하세요. 생성할 때 모델 가중치를 GPU에 올리고, `gpu_memory_utilization` 비율만큼 VRAM을 미리 잡습니다.
- system prompt나 few-shot처럼 앞부분이 같은 입력은 prefix caching(기본으로 켜짐)으로 계산을 재사용합니다.

## 알려진 제약

- **배치 단위 실패**: 프롬프트 길이를 미리 검사하지 않습니다. 배치 안에 `max_model_len`을 넘는 프롬프트가 하나라도 있으면 vLLM이 배치 전체를 거절하고 예외를 그대로 올립니다.
- **후보 1개만 반환**: `n > 1`로 여러 후보를 생성해도 첫 번째만 반환합니다.
- **메시지 형식**: 메시지는 `role`, `content` 속성을 가진 객체여야 합니다. 현재 `normalize_messages`는 dict 메시지를 처리하지 않습니다.
- **`utils` 이름 충돌**: 이 모듈의 `utils`에는 `__init__.py`가 없습니다. 그래서 실험 프로젝트에 `__init__.py`가 있는 `utils` 패키지가 있으면 `sys.path` 순서와 관계없이 그쪽이 먼저 잡히고, `from utils.settings import ...`가 실패합니다.

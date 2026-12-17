# vllm_cuda13: vLLM Inference Module (CUDA Driver 13.0+)

CUDA 13 드라이버가 설치된 GPU 노드에서 여러 실험이 함께 쓰는 vLLM 오프라인 추론 모듈입니다.
모델을 한 번 GPU에 올려 두고 대화를 배치로 넘기면, 입력 순서대로 답변과 추론 과정, 토큰 수를 정리해 돌려줍니다.
CUDA 12.x 드라이버 노드에서는 동작하지 않으므로 별도 모듈을 사용하세요.

## 요구 환경

| 항목 | 요구사항 |
|---|---|
| NVIDIA Driver | R580 이상 (`nvidia-smi`에 `CUDA Version: 13.x`) |
| GPU | compute capability 7.5 이상 (T4, A100, L40S, H100, B200 등. V100 이하는 지원하지 않음) |
| OS / Python | Linux, Python 3.11–3.14 |
| 패키지 | `vllm==0.35.0` (CUDA 13.0용 torch 2.14.0이 함께 설치됨) |

CUDA 런타임은 pip 패키지에 들어 있습니다. 그래서 서버의 CUDA Toolkit(`nvcc`)은 필요 없고, 버전도 상관없습니다.

## 구성

| 파일 | 내용 |
|---|---|
| `inference_module.py` | 추론 클래스 `VLLMInferenceModule` |
| `utils/settings.py` | 기본 모델, 최대 길이, thinking 모드별 sampling 값 |
| `utils/build.py` | vLLM 엔진(`vllm.LLM`) 생성 |
| `utils/env.py` | GPU 사용 가능 여부 확인 |
| `utils/parse.py` | 생성 결과를 dict로 정리하고 `<think>` 블록 분리 |

## 설치

```bash
conda create -n vllm-cu13 python=3.12 -y
conda activate vllm-cu13
pip install -r requirements.txt

# 노드 확인: driver_version 580 이상, compute_cap 7.5 이상
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
```

### FlashInfer 커널 준비 (권장)

vLLM은 top-k/top-p sampling에 FlashInfer 커널을 씁니다. 미리 컴파일된 커널이 없으면 실행할 때 서버의 `nvcc`로 직접 컴파일하는데, 서버의 `nvcc`가 오래된 버전이면 `nvcc fatal : Unknown option '--compress-mode=size'` 오류로 엔진 생성이 실패합니다. 둘 중 하나를 해 두세요.

```bash
# (1) 미리 컴파일된 커널 설치: 로그인 노드에서 한 번만 실행 (GPU 불필요)
FLASHINFER_DISABLE_VERSION_CHECK=1 python -m flashinfer download-kernels
python -m pip list | grep -i flashinfer     # flashinfer-jit-cache가 vllm과 같은 버전(0.7.6.post1)인지 확인

# (2) 또는 실행할 때 FlashInfer sampler를 끄기 (Triton 커널로 대체되며, 결과 분포는 같음)
VLLM_USE_FLASHINFER_SAMPLER=0 python your_script.py
```

`vllm download-kernels` 명령은 GPU가 없는 노드에서는 실패합니다. 그래서 (1)에서는 같은 일을 하는 `python -m flashinfer download-kernels`를 직접 실행합니다.

## 실험 프로젝트에 추가

이 저장소를 실험 프로젝트 안에 `vllm_cuda13`라는 이름으로 넣고 패키지로 import합니다.

```bash
cd /path/to/your-experiment
git submodule add https://github.com/MartinusChoi/vllm_cuda13.git vllm_cuda13
# 또는: git clone https://github.com/MartinusChoi/vllm_cuda13.git vllm_cuda13

git submodule update --remote vllm_cuda13      # 모듈 최신 버전 받기 (submodule로 추가한 경우)
```

```python
from vllm_cuda13.inference_module import VLLMInferenceModule
```

## 사용법

```python
from vllm_cuda13.inference_module import VLLMInferenceModule

if __name__ == "__main__":   # vLLM은 엔진을 별도 프로세스로 띄우므로 main 가드 안에서 생성
    module = VLLMInferenceModule(model="Qwen/Qwen3-8B", max_model_len=8192)

    system = {"role": "system", "content": "You are a helpful assistant. Answer concisely."}

    # 대화 단건
    result = module.chat([system, {"role": "user", "content": "대한민국의 수도는 어디야?"}])
    print(result["answer"], result["finish_reason"], result["output_tokens"])

    # 대화 배치: llm.chat 한 번으로 생성하고 입력 순서대로 반환
    conversations = [
        [system, {"role": "user", "content": "17 * 23을 계산해줘."}],
        [
            system,
            {"role": "user", "content": "사과가 3개 있어."},
            {"role": "assistant", "content": "네, 사과가 3개 있군요."},
            {"role": "user", "content": "2개를 먹으면 몇 개 남아?"},
        ],
    ]
    for result in module.chat_batch(conversations, enable_thinking=True):
        print(result["reasoning"], result["answer"], result["truncated"])
```

### 메서드

| 메서드 | 입력 | 반환 |
|---|---|---|
| `VLLMInferenceModule(model, max_model_len)` | 모델 ID 또는 로컬 경로, 최대 길이(입력 + 출력 토큰) | GPU 확인 후 모델을 GPU에 올림 |
| `chat(conversation, enable_thinking=False)` | 메시지 dict 리스트 1개 | 결과 dict 1개 |
| `chat_batch(conversations, enable_thinking=False)` | 메시지 dict 리스트의 리스트 | 결과 dict 리스트 (입력 순서) |

메시지는 `{"role": "system" | "user" | "assistant", "content": str}` 형식입니다.

### 결과 dict

| 키 | 내용 |
|---|---|
| `answer` | 최종 답변. `<think>...</think>` 블록을 뺀 부분 |
| `reasoning` | `<think>` 안의 추론 과정. think 블록이 없으면 `None` |
| `finish_reason` | `"stop"`(정상 종료) 또는 `"length"`(`max_tokens` 도달) |
| `truncated` | `finish_reason == "length"`인지 여부 |
| `input_tokens` / `output_tokens` | 입력 토큰 수 / 생성 토큰 수 (think 토큰 포함) |
| `raw` | 모델이 생성한 원문 |

`</think>` 없이 `max_tokens`에 걸려 잘린 출력은 생각하다 끊긴 것으로 보고 `answer`를 빈 문자열로 둡니다.

### 설정 바꾸기

- **모델, 최대 길이**: 생성자 인자로 넘기거나 `utils/settings.py`의 `MODEL`, `MAX_MODEL_LEN` 기본값을 바꿉니다.
- **Sampling 값**: `utils/settings.py`의 `SAMPLING`에 정의되어 있고, `enable_thinking`에 따라 골라집니다. 호출할 때 바꾸는 인자는 없습니다.

  | `enable_thinking` | temperature | top_p | max_tokens |
  |---|---|---|---|
  | `True` | 0.6 | 0.95 | 4096 |
  | `False` | 0.0 (greedy) | 1.0 | 512 |

- **GPU 메모리 비율, GPU 수, prefix caching, seed**: `utils/build.py`의 `build_backbone` 기본값을 바꿉니다. 기본값은 `gpu_memory_utilization=0.90`, `tensor_parallel_size=1`, `enable_prefix_caching=True`, `seed=42`입니다.

## Slurm에서 실행

```bash
#!/bin/bash
#SBATCH --job-name=vllm-test
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G

nvidia-smi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate {your-env}

python your_script.py
# FlashInfer 커널을 설치하지 않았다면: VLLM_USE_FLASHINFER_SAMPLER=0 python your_script.py
```

- 메모리를 보장받으려면 GPU가 비어 있는 노드에서 실행하세요. vLLM은 시작할 때 GPU VRAM의 `gpu_memory_utilization` 비율(기본 90%)을 미리 잡습니다.
- 엔진 생성 실패 메시지(`Engine core initialization failed`)에는 원인이 나오지 않습니다. 실제 원인은 그 위에 찍힌 `(EngineCore pid=...)` 로그의 첫 `ERROR`/`Traceback` 부분에 있습니다.

## 효율적으로 쓰기

- 대화를 하나씩 `chat()`으로 반복 호출하지 말고, 모아서 `chat_batch()`로 한 번에 넘기세요. vLLM이 받은 요청을 continuous batching으로 함께 처리합니다.
- 엔진은 프로세스당 하나만 만들어 공유하세요. 모델 로드와 torch.compile에 수십 초가 걸립니다.
- system prompt나 few-shot처럼 앞부분이 같은 입력은 prefix caching으로 계산을 재사용합니다.

## 알려진 제약

- **배치 단위 실패**: 배치 안에 `max_model_len`을 넘는 프롬프트가 하나라도 있으면 vLLM이 배치 전체를 거절합니다.

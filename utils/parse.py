from typing import Tuple, Optional, Dict, Any
from vllm import RequestOutput

def split_think(
    raw: str, 
    truncated: bool
) -> Tuple[Optional[str], str]:
    """
    생성 원문을 (reasoning, answer)로 나눈다.
    - `</think>`가 있으면 그 앞은 추론 과정, 뒤는 최종 답변
    - `</think>` 없이 max_tokens에 걸려 잘렸고 `<think>`로 시작했으면 생각하다 끊긴 것이므로 답변은 빈 문자열
    - 그 밖에는 think 블록이 없는 일반 답변
    """
    if "</think>" in raw:
        head, _, tail = raw.rpartition("</think>")
        return head.replace("<think>", "", 1).strip(), tail.strip()
    if truncated and raw.lstrip().startswith("<think>"):
        return raw.replace("<think>", "", 1).strip(), ""
    return None, raw.strip()

def output_parse(output: RequestOutput) -> Dict[str, Any]:
    """
    RequestOutput 1개 = 요청 1개의 결과.
    - output.prompt_token_ids : Chat Template을 적용한 입력 토큰
    - output.outputs          : 생성 후보 리스트 (SamplingParams.n개, 기본 1개)
        - .text          : 생성 텍스트 (special token 제외. Qwen3의 <think>는 일반 토큰이라 남아 있다)
        - .token_ids     : 생성 토큰
        - .finish_reason : "stop"(EOS·stop 문자열) | "length"(max_tokens 도달)
    """
    gen = output.outputs[0]
    truncated = gen.finish_reason == "length"
    reasoning, answer = split_think(gen.text, truncated)
    return {
        "answer": answer,
        "reasoning": reasoning,
        "finish_reason": gen.finish_reason,
        "truncated": truncated,
        "input_tokens": len(output.prompt_token_ids or []),
        "output_tokens": len(gen.token_ids),
        "raw": gen.text,
    }
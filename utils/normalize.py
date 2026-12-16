
from typing import Any, List, Mapping, Sequence

def normalize_messages(messages: Sequence[Any]) -> List[Any]:
    """dict 또는 role/content 속성을 가진 객체를 vLLM chat 입력 형식(dict 리스트)으로 변환"""
    return [
        {"role": m.role, "content": m.content}
        for m in messages
    ]
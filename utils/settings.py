MODEL = "Qwen/Qwen3-8B"     # 허깅페이스 모델 ID 또는 로컬 경로
MAX_MODEL_LEN = 8192        # 입력 + 출력 최대 토큰 수 (테스트용으로 작게)

# Qwen3 모델 카드의 권장 sampling 값. thinking 모드에서 greedy(temperature=0)는 반복 생성을 일으킬 수 있다.
SAMPLING = {
    True:  dict(temperature=0.6, top_p=0.95, min_p=0.0, max_tokens=4096),  # thinking on
    False: dict(temperature=0.0, top_p=1.0, min_p=0.0, max_tokens=4096),  # thinking off
}
"""
소형 오픈소스 LLM 기반 터미널 챗봇.

Hugging Face `transformers`로 작은 Instruct 모델(기본: Qwen2.5-0.5B-Instruct)을
로컬에서 로드하고, 대화 기록을 유지하면서 터미널에서 주고받는 간단한 챗봇입니다.

사용법:
    python chatbot.py                      # 기본 모델 사용
    MODEL_ID=TinyLlama/TinyLlama-1.1B-Chat-v1.0 python chatbot.py

대화 중 명령어:
    /reset  -> 대화 기록 초기화
    /exit   -> 종료 (Ctrl+C, Ctrl+D 로도 종료)
"""

import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

# 1) 사용할 모델. 환경변수 MODEL_ID 로 바꿀 수 있음.
MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")

# 2) 시스템 프롬프트 (챗봇의 성격/역할 지정)
SYSTEM_PROMPT = os.environ.get(
    "SYSTEM_PROMPT",
    "당신은 친절하고 간결하게 한국어로 답하는 AI 비서입니다.",
)


def pick_device() -> str:
    """사용 가능한 최적 연산 장치를 고른다 (GPU > Apple Silicon > CPU)."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():  # Apple Silicon(M1/M2 등)
        return "mps"
    return "cpu"


def load_model(model_id: str):
    """토크나이저와 모델을 로드한다. 최초 실행 시 자동으로 다운로드된다."""
    print(f"[모델 로딩 중] {model_id} ... (최초 실행 시 다운로드에 시간이 걸립니다)")
    device = pick_device()

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype="auto",   # 장치에 맞는 자료형 자동 선택
    )
    model.to(device)
    model.eval()  # 추론 모드
    print(f"[준비 완료] device = {device}\n")
    return tokenizer, model, device


def build_inputs(tokenizer, messages, device):
    """대화 기록(messages)을 모델이 이해하는 토큰으로 변환한다.

    각 모델마다 대화 형식이 다른데, `apply_chat_template` 이 모델별
    올바른 포맷(예: <|user|> ... <|assistant|>)으로 자동 변환해 준다.
    """
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,  # 모델이 다음에 답할 차례임을 표시
    )
    return tokenizer(prompt, return_tensors="pt").to(device)


def main():
    tokenizer, model, device = load_model(MODEL_ID)

    # 대화 기록. 첫 항목은 시스템 프롬프트.
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    print("소형 LLM 챗봇입니다. (/reset 초기화, /exit 종료)\n")

    while True:
        try:
            user_input = input("나 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n종료합니다.")
            break

        if not user_input:
            continue
        if user_input == "/exit":
            print("종료합니다.")
            break
        if user_input == "/reset":
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("[대화 기록을 초기화했습니다]\n")
            continue

        # 사용자 발화를 기록에 추가
        messages.append({"role": "user", "content": user_input})

        inputs = build_inputs(tokenizer, messages, device)

        # 생성되는 토큰을 실시간으로 화면에 출력 (프롬프트 부분은 건너뜀)
        streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

        print("봇 > ", end="", flush=True)
        with torch.no_grad():  # 추론이므로 기울기 계산 불필요 -> 메모리/속도 이득
            output_ids = model.generate(
                **inputs,
                max_new_tokens=256,      # 답변 최대 길이
                do_sample=True,          # 확률적 샘플링(다양성)
                temperature=0.7,         # 낮을수록 안정적, 높을수록 창의적
                top_p=0.9,               # 누적확률 상위 토큰만 후보로
                streamer=streamer,
                pad_token_id=tokenizer.eos_token_id,
            )

        # 새로 생성된 부분만 잘라내어 대화 기록에 저장
        generated = output_ids[0][inputs["input_ids"].shape[-1]:]
        reply = tokenizer.decode(generated, skip_special_tokens=True).strip()
        messages.append({"role": "assistant", "content": reply})
        print()  # 줄바꿈


if __name__ == "__main__":
    sys.exit(main())

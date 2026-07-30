# 소형 오픈소스 LLM 터미널 챗봇

Hugging Face `transformers`로 작은 Instruct 모델을 로컬에 로드해서
터미널에서 대화하는 간단한 챗봇입니다. 프론트엔드 없이 순수 Python + CLI.

## 요구 사항

- Python 3.9+
- 인터넷 연결 (최초 1회 모델 다운로드용)
- 메모리: 기본 모델(0.5B) 기준 약 2~3GB RAM. GPU 없어도 CPU에서 동작.

## 설치

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 실행

```bash
python chatbot.py
```

다른 모델로 바꾸려면:

```bash
MODEL_ID=TinyLlama/TinyLlama-1.1B-Chat-v1.0 python chatbot.py
```

## 대화 중 명령어

- `/reset` : 대화 기록 초기화
- `/exit`  : 종료 (Ctrl+C / Ctrl+D 로도 종료)

## 기본 모델

`Qwen/Qwen2.5-0.5B-Instruct` — 약 0.5B 파라미터의 초경량 Instruct 모델.
CPU에서도 돌아가며 한국어도 어느 정도 지원합니다.

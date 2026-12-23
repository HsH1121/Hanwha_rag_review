# rag_review — IT 헬프데스크 FAQ 챗봇

에이랩 IT 헬프데스크 FAQ(`data/helpdesk_faq.md`)로 답하는 RAG 챗봇을 단계별로 만드는 복습 프로젝트다.

## 작업 방식 (꼭 지킬 것)

- **요청한 단계만 구현한다.** 다음 단계의 파일이나 기능을 미리 만들지 않는다.
- 파일을 만들거나 고치기 전에 무엇을 어디에 만들지 먼저 짧게 설명한다.
- 구현이 끝나면 실행 명령을 알려 주고, 내가 직접 실행해 확인할 수 있게 한다.
- 모르는 라이브러리 API는 추측하지 말고 설치된 버전의 코드나 문서를 확인한다.

## 진행 단계

| 단계 | 내용 | 만드는 파일 |
| --- | --- | --- |
| 0 | 세팅과 첫 호출 | `rag/config.py`, `rag/llm.py`, `practice/s0_first_call.py` |
| 1 | 불러오기와 쪼개기 | `rag/loader.py`, `rag/splitter.py`, `practice/s1_split.py` |
| 2 | 임베딩과 Qdrant | `rag/store.py`, `practice/s2_qdrant.py` |
| 3 | 직접 만드는 RAG (체인 없이) | `practice/s3_rag_by_hand.py` |
| 4 | LCEL로 옮기기 | `rag/chain.py`, `practice/s4_lcel.py` |
| 5 | FAQ 챗봇 (FastAPI + Streamlit) | `api/`, `app_ui.py` |
| 6 | 검색 점수 재기 (Hit@k, MRR, k 바꾸기) | `evals/dataset.jsonl`, `evals/retrieval.py` |
| 7 | 하이브리드 검색 (BM25 + 벡터, RRF) | `rag/hybrid.py`, `practice/s7_hybrid.py` |
| 8 | 질문 다시 쓰기 | `rag/rewrite.py`, `practice/s8_rewrite.py` |
| 9 | 리랭커 | `rag/rerank.py`, `practice/s9_rerank.py` |
| 10 | 점수가 오른 방법만 챗봇에 적용 | 새 파일 없음 (`rag/chain.py`, `api/`, `app_ui.py`를 고친다) |

- 6~10단계는 노션 한화 STEP 04(RAG 최적화)를 이 FAQ 챗봇에 맞춰 옮긴 것이다. `step04-rag-optimization` 브랜치에서 작업한다.
- 이 표는 단계의 **범위**만 정한다. 단계별 세부 요건은 그때그때 내가 지시한다.
- 지금 단계의 파일만 만들고 고친다. 앞 단계 파일을 고쳐야 하면 먼저 이유를 말하고 확인을 받는다.

## 기술 스택 (바꾸지 않는다)

- Windows, Python 3.13, 패키지 관리는 **uv** (`uv add`, `uv run`). pip, conda를 쓰지 않는다.
- LLM: `langchain_openai.ChatOpenAI(model=MODEL_NAME, use_responses_api=True, reasoning={"effort": "none"})`
- 구조화 출력: Pydantic 모델 + `with_structured_output()`
- 임베딩: `OpenAIEmbeddings(model="text-embedding-3-small", check_embedding_ctx_length=False)`
- 벡터 DB: **Qdrant 로컬 모드** (`langchain-qdrant`, `path="data/qdrant"`). Chroma, FAISS를 쓰지 않는다.
- 체인: LangChain LCEL
- API: FastAPI / 화면: Streamlit
- 설정값(모델 이름, 경로, k 등)은 코드에 박지 않고 `.env` → `rag/config.py`에서 읽는다.
- API 키는 `.env`에만 둔다. 코드나 출력에 키를 쓰지 않는다.

## 폴더 구조

```txt
rag_review/
├── data/helpdesk_faq.md    ← 실습 문서 (수정하지 않는다)
├── data/qdrant/            ← 벡터 DB (실행하면 생긴다)
├── rag/                    ← RAG 부품 (config, llm, loader, splitter, store, chain)
├── practice/               ← 단계별 확인 스크립트 (s0_..., s1_... )
├── api/                    ← FastAPI 서버
└── app_ui.py               ← Streamlit 화면
```

- 확인 스크립트는 `uv run python -m practice.파일이름`으로 실행한다.

## 코드 스타일 (내가 정한다)

- 기본적인 K&R 스타일, 주석은 한국어로, 함수/메서드마다 docstring 한 줄씩.
같은 단위인 변수/필드 등 작은 단위끼리는 빈 줄 없이 붙여 씀
같은 단위인 함수/메서드 등 끼리는 서로 한 칸씩 줄바꿈으로 띄움
다른 단위인 변수와 함수/필드와 메서드/함수와 클래스 등 끼리는 서로 두 칸씩 줄바꿈으로 띄움
특정 모듈 단위의 영역을 표시하는 주석은 # ====== 영역 ====== 사용
자료 결합도와 기능적 응집도가 되도록 할 것

## 확인 방식 (내가 정한다)

- 스크립트는 중간 결과를 print로 보여 준다, 검색 결과는 FAQ 번호와 점수를 함께 출력한다.
